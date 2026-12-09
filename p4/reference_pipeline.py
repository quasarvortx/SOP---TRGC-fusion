"""V2 frozen-MLP and SafeTRCG reference training. Fit/monitor only; no development access.

References are architecture-specific recipes and do NOT have the identical-topology
control afforded by the eight primary P4 factorial models.
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torch.nn import functional as F

from p4.evaluation_lock import (REFERENCE_RECIPES, assert_approved_eval_lock, load_eval_lock,
                                eval_code_hash)
from p4.protocol_lock import (load_protocol_manifest, require_approved_protocol_manifest)
from p4.factorial_pipeline import (SeededEpochSampler, binary_pos_weight, is_better,
                                   _imports, _upstream)
from p4.v2_artifacts import (StagePaths, guard_resumable_stage, restore_resume_checkpoint,
                             save_resume_checkpoint, save_best_checkpoint, write_history)
from p4.context_pipeline import file_sha256
from p4.v2_protocol import (PROTOCOL_VERSION, checkpoint_provenance,
                             assert_v2_checkpoint_provenance, canonical_hash)
from p3.checkpointing import atomic_json

REFERENCE_VERSION = 'p4-reference-models-v1'


def reference_paths(context: Any, name: str) -> StagePaths:
    if name not in REFERENCE_RECIPES:
        raise ValueError('unrecognized V2 comparator')
    root = Path(context.root) / 'stage_c' / 'comparators' / name
    if not root.resolve().is_relative_to(Path(context.root).resolve()):
        raise ValueError('comparator checkpoint escaped private generated root')
    return StagePaths(root,root/'last.pt',root/'last.provenance.json',root/'best.pt',
                      root/'complete.json',root/'history.json',root/'warnings.log')


def load_reference_model(context: Any, name: str, api: Mapping[str, Any]) -> nn.Module:
    from p3.models import FrozenMLPFusionModel, CorrectedSafeTRCG
    if name == 'frozen_mlp_v2':
        r = REFERENCE_RECIPES[name]
        return FrozenMLPFusionModel(hidden_dim=r['hidden_dim'],fusion_dim=r['fusion_dim'],dropout=r['dropout'])
    if name == 'safe_trcg_v2':
        e = api['read_completed_checkpoint'](context,component='ehr_encoder',supervised=True)
        c = api['read_completed_checkpoint'](context,component='cxr_encoder',supervised=True)
        a = api['read_completed_checkpoint'](context,component='temporal_alignment',supervised=False)
        return CorrectedSafeTRCG({'weight':e['model']['head.weight'],'bias':e['model']['head.bias']},
                                 {'weight':c['model']['head.weight'],'bias':c['model']['head.bias']},
                                 a['model'])
    raise ValueError('unknown V2 comparator')


class ReferenceData(Dataset):
    """Copies required inference fields; maps entropy ONLY for historical SafeTRCG comparator."""
    def __init__(self, arrays: Mapping[str,np.ndarray]) -> None:
        fields=('ehr_at_48','ehr_at_cxr','cxr','cxr_age','anchor_valid','ehr_quality',
                'cxr_prediction_entropy')
        self.features={f:torch.as_tensor(np.asarray(arrays[f]),dtype=torch.float32) for f in fields}
        self.features['cxr_entropy']=self.features.pop('cxr_prediction_entropy')
        self.labels=torch.as_tensor(np.asarray(arrays['label']),dtype=torch.float32).reshape(-1)
        if len(self.labels)<1 or any(len(v)!=len(self.labels) for v in self.features.values()):
            raise ValueError('comparator representation feature lengths disagree')
        if not torch.isin(self.labels,torch.tensor([0.,1.])).all() or any(not torch.isfinite(v).all() for v in self.features.values()):
            raise ValueError('invalid comparator features or labels')
    def __len__(self): return len(self.labels)
    def __getitem__(self,i): return ({k:v[i] for k,v in self.features.items()},self.labels[i])


def _move(batch:Mapping[str,torch.Tensor],device:torch.device)->dict[str,torch.Tensor]:
    return {k:v.to(device) for k,v in batch.items()}


def _loss(name: str, output: Mapping[str,torch.Tensor], features: Mapping[str,torch.Tensor],
          y: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    if name == 'safe_trcg_v2':
        from p3.models import safe_trcg_loss
        return safe_trcg_loss(output,features,y,weight)
    return F.binary_cross_entropy_with_logits(output['logits'].float(),y.float(),pos_weight=weight)


def _run_epoch(name: str, model:nn.Module, loader:DataLoader, optimizer:torch.optim.Optimizer,
               weight:torch.Tensor,device:torch.device)->float:
    model.train(); losses=[]; total=0
    for feats,labels in loader:
        x=_move(feats,device); y=labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        out=model(x)
        loss=_loss(name,out,x,y,weight)
        if not torch.isfinite(loss) or float(loss.detach()) < 0:
            raise ValueError('nonfinite/negative comparator loss')
        loss.backward()
        nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.0)
        optimizer.step()
        losses.append(float(loss.detach())*len(y));total+=len(y)
    return float(sum(losses)/total)


@torch.inference_mode()
def _monitor(name:str,model:nn.Module,loader:DataLoader,device:torch.device)->dict[str,float]:
    from p3.metrics import binary_metrics
    model.eval();ys=[];ps=[]
    for feats,labels in loader:
        out=model(_move(feats,device)); ps.extend(torch.sigmoid(out['logits'].float()).cpu().numpy().tolist())
        ys.extend(labels.numpy().tolist())
    return binary_metrics(np.asarray(ys),np.asarray(ps))


def verify_reference(context:Any,name:str,*,stage_c_lock:Mapping[str,Any],
                     evaluation_lock:Mapping[str,Any],api:Mapping[str,Any]|None=None,
                     upstream:Mapping[str,Any]|None=None)->dict[str,Any]:
    api = api or _imports()
    seal=assert_approved_eval_lock(evaluation_lock,stage_c_lock)
    context_upstream=dict(upstream) if upstream is not None else _upstream(context,api)
    paths=reference_paths(context,name)
    if not paths.complete.is_file() or not paths.best.is_file():
        raise FileNotFoundError('comparator is incomplete')
    marker=json.loads(paths.complete.read_text('utf-8'))
    required={'status':'complete','reference_version':REFERENCE_VERSION,
              'name':name,'stage_c_lock_sha256':stage_c_lock['manifest_sha256'],
              'evaluation_lock_sha256':seal,'upstream':context_upstream,
              'split_fingerprint':context.protocol.fingerprint,
              'best_sha256':file_sha256(paths.best),'reference_code_sha256':eval_code_hash()}
    for k,v in required.items():
        if marker.get(k)!=v:raise ValueError('V2 comparator completion mismatch: '+k)
    ckpt=torch.load(paths.best,map_location='cpu',weights_only=True)
    settings=ckpt.get('settings');prov=ckpt.get('provenance')
    if not isinstance(settings,Mapping) or not isinstance(prov,Mapping):raise ValueError('comparator checkpoint metadata absent')
    if marker.get('settings_hash')!=canonical_hash(dict(settings)) or marker.get('provenance_hash')!=canonical_hash(dict(prov)):
        raise ValueError('comparator settings/provenance tampered')
    if settings.get('recipe')!=REFERENCE_RECIPES[name] or settings.get('upstream')!=context_upstream or settings.get('evaluation_lock_sha256')!=seal:
        raise ValueError('comparator recipe/lock mismatch')
    if settings.get('code_sha256')!=eval_code_hash() or settings.get('seed') != stage_c_lock['initialization']['seed']:
        raise ValueError('comparator code/seed mismatch')
    assert_v2_checkpoint_provenance(prov,context.protocol,component='p4_comparator_'+name,supervised=True)
    if marker.get('best_epoch')!=ckpt.get('epoch') or marker.get('monitor_metrics')!=ckpt.get('monitor'):
        raise ValueError('comparator monitor checkpoint disagrees with marker')
    return ckpt


def run_train(args:argparse.Namespace)->None:
    stage_c_lock=load_protocol_manifest(args.protocol_manifest)
    require_approved_protocol_manifest(stage_c_lock)
    eval_lock=load_eval_lock(args.evaluation_lock)
    seal=assert_approved_eval_lock(eval_lock,stage_c_lock)
    api=_imports()
    context=api['require_v2_prepared_context'](args.context_root,source_artifact_root=args.artifact_root)
    if int(context.protocol.settings['outer_fold'])==0 or int(context.protocol.settings['outer_fold']) not in stage_c_lock['experiment']['selected_outer_folds']:
        raise ValueError('comparator fold not predeclared')
    if int(args.seed)!=int(stage_c_lock['initialization']['seed']):raise ValueError('comparator seed differs from locked seed')
    upstream=_upstream(context,api)
    if stage_c_lock['upstream_hashes']!=upstream or stage_c_lock['context']['split_fingerprint']!=context.protocol.fingerprint:
        raise ValueError('comparator upstream not covered by approved Stage C lock')
    fit=api['load_representation_cache'](context,role='fit')
    monitor=api['load_representation_cache'](context,role='monitor')
    fit_data,monitor_data=ReferenceData(fit),ReferenceData(monitor)
    device=torch.device(args.device)
    api['configure_reproducibility'](args.seed,device=device)
    model=load_reference_model(context,args.name,api).to(device)
    recipe=REFERENCE_RECIPES[args.name]
    settings={'reference_version':REFERENCE_VERSION,'name':args.name,'recipe':recipe,
              'seed':args.seed,'upstream':upstream,'code_sha256':eval_code_hash(),
              'stage_c_lock_sha256':stage_c_lock['manifest_sha256'],'evaluation_lock_sha256':seal,
              'split_fingerprint':context.protocol.fingerprint,'context_transform_hash':context.transform_hash}
    provenance=checkpoint_provenance(context.protocol,component='p4_comparator_'+args.name,
                fitted_subject_ids=context.protocol.subjects('fit'),label_trained_subject_ids=context.protocol.subjects('fit'),
                selection_subject_ids=context.protocol.subjects('monitor'),
                initialization={'kind':'p3_clean_v2_alignment','uses_development_labels':False,'patient_overlap':'none',
                                'stage_c_lock_sha256':stage_c_lock['manifest_sha256'],'evaluation_lock_sha256':seal})
    assert_v2_checkpoint_provenance(provenance,context.protocol,component='p4_comparator_'+args.name,supervised=True)
    paths=reference_paths(context,args.name)
    guard_resumable_stage(paths,resume=args.resume)
    train_sampler=SeededEpochSampler(len(fit_data),args.seed)
    train=DataLoader(fit_data,batch_size=recipe['batch_size'],sampler=train_sampler,num_workers=0)
    monitoring=DataLoader(monitor_data,batch_size=recipe['batch_size'],shuffle=False,num_workers=0)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=recipe['lr'],weight_decay=recipe['weight_decay'])
    state={'epoch_next':1,'best_ap':-1.,'best_auc':-1.,'best_epoch':0,'bad':0,'history':[]}
    if args.resume:
        restored=restore_resume_checkpoint(paths,model=model,optimizer=optimizer,scaler=None,
                       expected_settings=settings,expected_provenance=provenance,protocol=context.protocol,
                       component='p4_comparator_'+args.name,supervised=True,device=device)
        state=dict(restored)
    pos_weight=torch.tensor(binary_pos_weight(fit_data.labels),dtype=torch.float32,device=device)
    for epoch in range(int(state['epoch_next']),recipe['epochs']+1):
        if state['bad']>=recipe['patience']:break
        train_sampler.set_epoch(epoch)
        loss=_run_epoch(args.name,model,train,optimizer,pos_weight,device)
        result=_monitor(args.name,model,monitoring,device)
        if is_better(result,state['best_ap'],state['best_auc']):
            state.update(best_ap=float(result['auprc']),best_auc=float(result['auroc']),best_epoch=epoch,bad=0)
            save_best_checkpoint(paths,model=model,epoch=epoch,monitor=result,settings=settings,provenance=provenance)
        else:state['bad']+=1
        state['epoch_next']=epoch+1
        state['history'].append({'epoch':epoch,'fit_loss':loss,'monitor_auprc':result['auprc'],
                                 'monitor_auroc':result['auroc'],'best_epoch':state['best_epoch']})
        write_history(paths,state['history'])
        save_resume_checkpoint(paths,model=model,optimizer=optimizer,scaler=None,settings=settings,
                               provenance=provenance,training_state=state,include_cuda=device.type=='cuda')
        print(f'{args.name} epoch {epoch}: monitor AUPRC={result["auprc"]:.5f}',flush=True)
    if not paths.best.is_file():raise RuntimeError('no comparator best checkpoint')
    selected=torch.load(paths.best,map_location='cpu',weights_only=True)
    atomic_json({'status':'complete','reference_version':REFERENCE_VERSION,
                 'name':args.name,'stage_c_lock_sha256':stage_c_lock['manifest_sha256'],
                 'evaluation_lock_sha256':seal,'upstream':upstream,
                 'split_fingerprint':context.protocol.fingerprint,
                 'best_epoch':state['best_epoch'],'monitor_metrics':selected['monitor'],
                 'best_sha256':file_sha256(paths.best),
                 'settings_hash':canonical_hash(settings),'provenance_hash':canonical_hash(provenance),
                 'reference_code_sha256':eval_code_hash(),
                 'development_evaluated':False,'publication_safe':False},paths.complete)
    verify_reference(context,args.name,stage_c_lock=stage_c_lock,evaluation_lock=eval_lock,api=api,upstream=upstream)
    print(f'REFERENCE {args.name}: COMPLETE; development untouched',flush=True)


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--context-root',required=True);p.add_argument('--artifact-root',required=True)
    p.add_argument('--protocol-manifest',required=True);p.add_argument('--evaluation-lock',required=True)
    p.add_argument('--name',choices=tuple(REFERENCE_RECIPES),required=True)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--resume',action='store_true')
    return p.parse_args(argv)

if __name__=='__main__':run_train(parse_args())
