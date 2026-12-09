"""Locked, one-time P4 internal-development evaluation. Never trains or selects checkpoints.

All 11 models, both protocol approvals, B2 sources and Stage C checkpoints must
verify BEFORE opening development representations. Evaluation is single-use.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from p4.evaluation_statistics import (ALL_MODELS, align_predictions, evaluate_aggregate,
                                      validate_population)
from p4.evaluation_lock import (create_draft, approve_draft, assert_approved_eval_lock,
                                load_eval_lock, write_new_lock, eval_code_hash)
from p4.protocol_lock import (load_protocol_manifest, require_approved_protocol_manifest)
from p4.factorial_pipeline import (_imports, _upstream, _new_model,
                                  verify_variant, FeatureDataset, _move)
from p4.reference_pipeline import (REFERENCE_RECIPES, ReferenceData,
                                   load_reference_model, verify_reference)
from p4.context_pipeline import file_sha256
from p3.checkpointing import atomic_json


def preflight_all(args: argparse.Namespace) -> tuple[Any, dict[str,Any], dict[str,Any], dict[str,Any], dict[str,Any]]:
    """Fail closed before opening development representation arrays or outcomes."""
    stage_c=load_protocol_manifest(args.protocol_manifest)
    require_approved_protocol_manifest(stage_c)
    evallock=load_eval_lock(args.evaluation_lock)
    assert_approved_eval_lock(evallock,stage_c)
    api=_imports()
    context=api['require_v2_prepared_context'](args.context_root,source_artifact_root=args.artifact_root)
    if int(context.protocol.settings['outer_fold'])==0 or int(context.protocol.settings['outer_fold']) not in stage_c['experiment']['selected_outer_folds']:
        raise ValueError('unapproved or examined outer fold')
    upstream=_upstream(context,api)
    if stage_c.get('upstream_hashes')!=upstream or stage_c['context']['split_fingerprint']!=context.protocol.fingerprint:
        raise ValueError('evaluation inputs are not bound to approved protocol')
    for name in ('null','a','c','q','ac','aq','cq','acq'):
        verify_variant(context,name,protocol_manifest=stage_c,api=api,upstream=upstream)
    for name in REFERENCE_RECIPES:
        verify_reference(context,name,stage_c_lock=stage_c,evaluation_lock=evallock,api=api,upstream=upstream)
    # No development NPZ has been deserialized by the P4 evaluator at this point.
    return context,stage_c,evallock,upstream,api


def _infer_probabilities(model:nn.Module, dataset:Any, device:torch.device, batch_size:int)->np.ndarray:
    model.to(device).eval()
    probabilities=[]
    with torch.inference_mode():
        for x,_y in DataLoader(dataset,batch_size=batch_size,shuffle=False,num_workers=0):
            logits=model(_move(x,device))['logits'].float().reshape(-1)
            if not torch.isfinite(logits).all():
                raise RuntimeError('non-finite development logits')
            probabilities.extend(torch.sigmoid(logits).cpu().numpy().tolist())
    return np.asarray(probabilities,dtype=np.float64)


def _ehr_baseline(context:Any, arrays:Mapping[str,np.ndarray], device:torch.device, api:Mapping[str,Any])->np.ndarray:
    checkpoint=api['read_completed_checkpoint'](context,component='ehr_encoder',supervised=True)
    head=nn.Linear(128,1)
    head.load_state_dict({'weight':checkpoint['model']['head.weight'],
                          'bias':checkpoint['model']['head.bias']},strict=True)
    head.to(device).eval()
    with torch.inference_mode():
        pieces=[]
        for chunk in np.array_split(np.asarray(arrays['ehr_at_48'],dtype=np.float32),
                                    max(1,(len(arrays['label'])+255)//256)):
            p=torch.sigmoid(head(torch.from_numpy(chunk).to(device)).float()).reshape(-1)
            pieces.append(p.cpu().numpy())
    return np.concatenate(pieces).astype(np.float64)


def inference_all(context:Any, stage_c_lock:Mapping[str,Any], eval_lock:Mapping[str,Any],
                  api:Mapping[str,Any], arrays:Mapping[str,np.ndarray], *, device:torch.device,
                  batch_size:int=128)->dict[str,np.ndarray]:
    """Infer all approved models against the SAME validated development array ordering."""
    stays,subjects,labels=validate_population(arrays['stay_id'],arrays['subject_id'],arrays['label'])
    predictions:dict[str,np.ndarray]={}
    raw=_ehr_baseline(context,arrays,device,api)
    predictions['ehr_only_v2']=align_predictions(stays,subjects,labels,stays,subjects,labels,raw)
    reference_dataset=ReferenceData(arrays)
    for name in REFERENCE_RECIPES:
        from p4.reference_pipeline import verify_reference
        ckpt=verify_reference(context,name,stage_c_lock=stage_c_lock,evaluation_lock=eval_lock,api=api)
        model=load_reference_model(context,name,api)
        model.load_state_dict(ckpt['model'],strict=True)
        raw=_infer_probabilities(model,reference_dataset,device,batch_size)
        predictions[name]=align_predictions(stays,subjects,labels,stays,subjects,labels,raw)
    dataset=FeatureDataset(arrays)
    dimensions=(len(context.clinical_variable_names),len(context.quality_proxy_names))
    for variant in ('null','a','c','q','ac','aq','cq','acq'):
        # Marker, hashes, selected epoch and approval already checked in preflight.
        verify_variant(context,variant,protocol_manifest=stage_c_lock,api=api)
        model=_new_model(context,variant,dimensions,api)
        best=Path(context.root)/'stage_c'/'factorial'/variant/'best.pt'
        ckpt=torch.load(best,map_location='cpu',weights_only=True)
        model.load_state_dict(ckpt['model'],strict=True)
        raw=_infer_probabilities(model,dataset,device,batch_size)
        predictions['p4_'+variant]=align_predictions(stays,subjects,labels,stays,subjects,labels,raw)
    if set(predictions)!=set(ALL_MODELS):
        raise RuntimeError('one or more prespecified P4 models are missing')
    return predictions


def evaluation_paths(context:Any)->dict[str,Path]:
    root=Path(context.root)/'stage_c'/'evaluation'
    if not root.resolve().is_relative_to(Path(context.root).resolve()):
        raise ValueError('evaluation output escaped generated root')
    return {'root':root,'started':root/'evaluation_started.json',
            'summary':root/'aggregate_report.json','complete':root/'evaluation_complete.json'}


def run_evaluate(args:argparse.Namespace)->None:
    if args.batch_size<1 or args.bootstrap_replicates != 2000 or args.bootstrap_seed != 4242:
        raise ValueError('bootstrap or batch settings are not the predeclared evaluation settings')
    context,stage_c_lock,eval_lock,upstream,api=preflight_all(args)
    paths=evaluation_paths(context)
    if paths['root'].exists():
        raise FileExistsError('one-time evaluation has already started or output path exists; do not rerun')
    if paths['started'].exists() or paths['summary'].exists() or paths['complete'].exists():
        raise FileExistsError('one-time evaluation already attempted')
    # Predeclare immutable, patient-free selection and code bindings; do not read development first.
    paths['root'].mkdir(parents=True,exist_ok=False)
    atomic_json({'status':'started','classification':'internal_development_one_time',
                 'stage_c_lock_sha256':stage_c_lock['manifest_sha256'],
                 'evaluation_lock_sha256':eval_lock['seal_sha256'],
                 'evaluation_source_sha256':eval_code_hash(),
                 'split_fingerprint':context.protocol.fingerprint,
                 'development_evaluation_started':True,
                 'publication_safe':False},paths['started'])
    # A crash after this point leaves a permanent attempt marker for scientific review.
    arrays=api['load_representation_cache'](context,role='development')
    device=torch.device(args.device)
    predictions=inference_all(context,stage_c_lock,eval_lock,api,arrays,
                              device=device,batch_size=args.batch_size)
    scaler_path=Path(context.root)/'transforms'/'clinical_change_scaler.json'
    scaler=json.loads(scaler_path.read_text('utf-8'))
    cutoffs=scaler['change_magnitude_tertiles']
    aggregate=evaluate_aggregate(arrays['stay_id'],arrays['subject_id'],arrays['label'],
                                 predictions,arrays,cutoffs,
                                 bootstrap_replicates=args.bootstrap_replicates,
                                 bootstrap_seed=args.bootstrap_seed)
    aggregate.update({'stage_c_lock_sha256':stage_c_lock['manifest_sha256'],
                      'evaluation_lock_sha256':eval_lock['seal_sha256'],
                      'evaluation_source_sha256':eval_code_hash(),
                      'split_fingerprint':context.protocol.fingerprint,
                      'comparators_are_distinct_training_recipes':True,
                      'acquisition_quality_is_proxy_not_validated_quality':True,
                      'development_driven_selection':False,
                      'patient_level_predictions_published':False})
    atomic_json(aggregate,paths['summary'])
    atomic_json({'status':'complete','aggregate_sha256':file_sha256(paths['summary']),
                 'stage_c_lock_sha256':stage_c_lock['manifest_sha256'],
                 'evaluation_lock_sha256':eval_lock['seal_sha256'],
                 'development_evaluation_completed_once':True,
                 'publication_safe':False},paths['complete'])
    print(json.dumps({'status':'complete','aggregate_report':str(paths['summary']),
                      'overall_counts':{k:aggregate['groups']['overall'][k]
                        for k in ('stays','subjects','deaths')},
                      'evaluation_repeated':False},indent=2),flush=True)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    sub=parser.add_subparsers(dest='command',required=True)
    draft=sub.add_parser('draft-evaluation-lock');draft.add_argument('--protocol-manifest',required=True);draft.add_argument('--output',required=True)
    approve=sub.add_parser('approve-evaluation-lock')
    approve.add_argument('--draft',required=True);approve.add_argument('--output',required=True)
    approve.add_argument('--approved-by',required=True)
    approve.add_argument('--approval-reference',required=True)
    approve.add_argument('--approved-at',required=True)
    for cmd in ('preflight','evaluate-once'):
        p=sub.add_parser(cmd)
        p.add_argument('--context-root',required=True);p.add_argument('--artifact-root',required=True)
        p.add_argument('--protocol-manifest',required=True);p.add_argument('--evaluation-lock',required=True)
        if cmd=='evaluate-once':
            p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
            p.add_argument('--batch-size',type=int,default=128)
            p.add_argument('--bootstrap-replicates',type=int,default=2000)
            p.add_argument('--bootstrap-seed',type=int,default=4242)
    args=parser.parse_args(argv)
    if args.command=='draft-evaluation-lock':
        locked=load_protocol_manifest(args.protocol_manifest)
        draft=write_new_lock(create_draft(locked),args.output)
        print(json.dumps({'status':'PENDING','path':str(draft),'evaluation_authorized':False},indent=2))
    elif args.command=='approve-evaluation-lock':
        doc=load_eval_lock(args.draft)
        approved=approve_draft(doc,approved_by=args.approved_by,
            approval_reference=args.approval_reference,approved_at=args.approved_at)
        path=write_new_lock(approved,args.output)
        print(json.dumps({'status':'APPROVED','path':str(path),'approval_supplied_externally':True},indent=2))
    elif args.command=='preflight':
        context,stage,elock,upstream,api=preflight_all(args)
        print(json.dumps({'status':'ready_without_development_access',
                          'stage_c_lock_sha256':stage['manifest_sha256'],
                          'evaluation_lock_sha256':elock['seal_sha256'],
                          'verified_required_model_count':len(ALL_MODELS)},indent=2))
    else:run_evaluate(args)

if __name__=='__main__':main()
