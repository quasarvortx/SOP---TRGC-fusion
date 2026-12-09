#!/usr/bin/env python3
"""Corrected P5 model-context preflight. No clinical model forward, fit or writes.
Synthetic independent-view encoder test; full corrected EHR quality verification;
read-only authentication of candidate original CXR artifacts. No reuse authorization.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, io, json, os, sys, traceback
from collections import Counter
from contextlib import closing
from fractions import Fraction
from pathlib import Path
import numpy as np
import pandas as pd
import torch

TENSOR_RESULT='2a369f5a8899fd05fc2a488a00c41bcec69a629082afa89f81d69c4bb609f8ff'
TENSOR_SOURCE='b3de1d9a847b7120834bbef03b127710c2fd7df86f032651f625c472a1ff62bb'
STAT='9d8e7d86620ca982e91662a9929e045e38fd9b121198223dc0e9156bf38fee5f'
PRIOR='1baadf838e58fe9a5ac586c384b11a94486f748240397f7641b6e715729e5c54'
POLICY='d509c1e4068c246520fd173f925b135afa70717ed93f0625c50f70a68e38a604'
ROLES=('fit','monitor','calibration','outer_evaluation')
STAGE='setup'

def need(ok,reason):
    if not ok: raise RuntimeError(reason)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()

def verify(path,digest):
    p=Path(path);need(p.is_file() and not p.is_symlink() and sha(p)==digest,'pin_mismatch')

def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def one_batch(event,collate):
    # Original B1 collate, independent of patient identifiers or labels.
    need(len(event['times'])>0,'empty_tensor')
    sample={k:torch.as_tensor(event[k],dtype=torch.long if k=='categories' else torch.float32) for k in ('times','values','categories','mask','delta')}
    return collate([(sample,torch.tensor(0.),'synthetic-or-local')])[0]

@torch.inference_mode()
def encode_independent(encoder,final_event,anchor_event,collate,device):
    """New representation adapter, exercised here only on synthetic inputs.
    Never slice the final event for the anchor; NULL bypasses encoder completely.
    Caller must supply an eval-mode frozen encoder and authenticated tensors.
    """
    need(not encoder.training,'encoder_not_eval')
    def encode(e):
        b={k:v.to(device) for k,v in one_batch(e,collate).items()}
        with torch.amp.autocast('cuda',enabled=device.type=='cuda'):
            z=encoder(b)
        z=z.float().cpu().numpy();need(z.shape==(1,128) and np.isfinite(z).all(),'embedding_contract');return z[0]
    final=encode(final_event)
    valid=anchor_event is not None
    anchor=encode(anchor_event) if valid else np.zeros(128,np.float32)
    return final,anchor,np.float32(valid)

def synthetic(collate,quality,placeholder,features,encoder_class):
    torch.manual_seed(42);device=torch.device('cpu')
    enc=encoder_class({}).eval();calls=[]
    hook=enc.register_forward_pre_hook(lambda m,a:calls.append(int(a[0]['lengths'][0])))
    def event(values):
        n=len(values);e={'times':np.arange(1,n+1,dtype=np.float32),'values':np.zeros((n,17),np.float32),'mask':np.zeros((n,17),np.float32),'delta':np.zeros((n,17),np.float32),'categories':np.zeros((n,17),np.int64)}
        e['values'][:,8]=values;e['mask'][:,8]=1;return e
    final=event([3.,7.]);anchor=event([1.])
    a,b,v=encode_independent(enc,final,anchor,collate,device)
    need(calls==[2,1] and v==1,'independent_encoding');calls.clear()
    a2,b2,v2=encode_independent(enc,final,None,collate,device)
    need(calls==[2] and np.array_equal(a,a2) and v2==0 and not b2.any(),'invalid_anchor_bypass');calls.clear()
    _,different,_=encode_independent(enc,final,event([3.]),collate,device)
    need(not np.array_equal(b,different),'different_anchor_value_ignored');hook.remove()
    q=quality(one_batch(final,collate),0);need(q.shape==(5,) and np.isfinite(q).all() and np.all((q>=0)&(q<=1)),'synthetic_quality')
    arrays={'label':np.array([0,1]),'ehr_at_48':np.stack([a,a2]),'ehr_at_cxr':np.stack([b,b2]),'anchor_valid':np.array([1,0],np.float32),'ehr_quality':np.stack([q,q]),'cxr':np.zeros((2,512),np.float32),'cxr_age':np.array([47,47],np.float32),'cxr_prediction_entropy':np.zeros(2,np.float32)}
    x=placeholder(arrays)
    need(all(not x[k].any() for k in set(x)-set(arrays)),'nonzero_placeholders')
    for name in ('frozen_mlp','safe_trcg','p4_null_w','p4_a_w','p5_null_u'):
        f=features(x,name);need(not any(k.startswith(('clinical_','quality_proxy_')) for k in f),'placeholder_consumed');need(('ehr_quality' in f)==(name!='frozen_mlp'),'quality_route')
    print('P4E4B3_SYNTHETIC_INDEPENDENT_VIEW: PASS',file=sys.stderr,flush=True)

def identity(arr,frame):
    for k in ('stay_id','subject_id','label'):
        need(np.array_equal(np.asarray(arr[k]).astype(str),frame[k].to_numpy().astype(str)),'ordered_identity_mismatch')

def main():
    global STAGE
    p=argparse.ArgumentParser(allow_abbrev=False);p.add_argument('--repo',required=True)
    for a in ('tensor-source','tensor-result','task4-source','replay-preflight-source'):p.add_argument('--'+a,required=True)
    p.add_argument('--self-test',action='store_true');p.add_argument('--approve-readonly-context-audit',action='store_true');a=p.parse_args()
    repo=Path(a.repo).resolve(strict=True);sys.path.insert(0,str(repo));sys.dont_write_bytecode=True;os.chdir(repo)
    paths={Path(a.tensor_source):TENSOR_SOURCE,Path(a.tensor_result):TENSOR_RESULT,Path(a.task4_source):STAT,Path(a.replay_preflight_source):PRIOR}
    for f,h in paths.items():verify(f,h)
    prior=load('_p4e4b3_prior',Path(a.replay_preflight_source));pins={repo/k:v for k,v in prior.SOURCE_PINS.items()};pins.update(paths)
    for f,h in pins.items():verify(f,h)
    g=load('_p4e4b3_tensor',Path(a.tensor_source));old=load('_p4e4b3_stat',Path(a.task4_source))
    from p4.v2_pipeline import b1_ehr_collate,_ehr_observation_quality,_representation_paths
    from p5.production_execution import _with_nonconsumed_reliability_fields,_fusion_features,_compat_context,_verify_upstream_wrapper,_completion_contract
    from src.models.trcg_encoders import TimeAwareEHR
    synthetic(b1_ehr_collate,_ehr_observation_quality,_with_nonconsumed_reliability_fields,_fusion_features,TimeAwareEHR)
    if a.self_test:return
    need(a.approve_readonly_context_audit,'explicit_readonly_approval_required')
    from p5.production_runtime import build_authorized_runtime,require_context
    from p5.production_artifacts import verify_stage_completion
    from p4.v2_artifacts import stage_paths
    from p4.v2_protocol import canonical_hash
    old.verify_protected(repo)
    result=read(a.tensor_result);need(result['status']=='TENSORS_COMPLETE' and result['policy_sha256']==POLICY and result['source_sha256']==TENSOR_SOURCE and len(result['runs'])==9,'tensor_result_gate')
    root=repo/'p4e1/generated/corrected-availability-v1/ehr-tensors-v1';need(root.resolve().is_relative_to(repo) and not root.is_symlink(),'unsafe_cache_root')
    need(read(root/'completion.json')==result,'completion_binding')
    manifest,ledger,ledger_sha,pf,sealed=old.official_preflight(repo,repo/'p1r/artifacts')
    source=pd.read_csv(pf.source_manifest_path,dtype={'stay_id':str,'subject_id':str});source=source.loc[source.split.eq('train')].reset_index(drop=True);need(len(source)==4908,'source_count')
    runmap={(r['fold'],r['seed']):r for r in result['runs']};need(set(runmap)=={(f,s) for f in old.FOLDS for s in old.SEEDS},'run_grid')
    fold_q={};fold_id={};db_pins={};runs=[];contexts=[];candidate_pins={};quality_totals={}
    for fold in old.FOLDS:
        STAGE=f'fold{fold}_corrected_quality';db=root/f'fold{fold}'/'tensors.sqlite3';db_pins[db]=result['fold_caches'][str(fold)]['database_sha256'];verify(db,db_pins[db]);need(not any(Path(str(db)+s).exists() for s in ('-wal','-shm','-journal')),'database_sidecar')
        with closing(g.open_db(db)) as c:
            need(c.execute('PRAGMA integrity_check').fetchone()==('ok',),'database_integrity')
            rows=[];qby={};counts=Counter();obs=0
            for i,rec in enumerate(c.execute('SELECT ordinal,stay_id,subject_id,role,label,cxr_elapsed_num,cxr_elapsed_den,anchor_valid,ehr48,ehr48_sha FROM tensors ORDER BY ordinal')):
                j,sid,sub,r,y,num,den,valid,blob,h=rec;need(j==i and r in ROLES and valid in (0,1) and 0<=Fraction(int(num),int(den))<=172800,'cache_identity');need(hashlib.sha256(blob).hexdigest()==h,'payload_hash')
                with np.load(io.BytesIO(blob),allow_pickle=False) as z: n=int(z['mask'].sum())
                e=g.unpack_tensor(blob,n);q=_ehr_observation_quality(one_batch(e,b1_ehr_collate),0);need(q.shape==(5,) and np.isfinite(q).all() and np.all(q>=0) and np.all(q[1:]<=1.000001),'quality_contract')
                qby[sid]=q;obs+=n;counts[r]+=1;rows.append((sid,sub,r,y,Fraction(int(num),int(den)),valid))
            need(len(rows)==len(qby)==4908 and obs==1960074 and sum(1-r[5] for r in rows)==71,'quality_counts')
        chain=hashlib.sha256()
        for sid in sorted(qby):chain.update(np.asarray(qby[sid],dtype='<f4').tobytes())
        fold_q[fold]=chain.hexdigest();fold_id[fold]=pd.DataFrame(rows,columns=['stay_id','subject_id','role','label','elapsed','anchor_valid']);quality_totals[str(fold)]={'rows':len(rows),'observed_cells':obs,'quality_sha256':fold_q[fold],'role_counts':dict(counts)}
        print(f'P4E4B3_QUALITY fold={fold} stays=4908',file=sys.stderr,flush=True)
    need(len(set(fold_q.values()))==1,'quality_depends_on_normalization')
    for fold in old.FOLDS:
        for seed in old.SEEDS:
            STAGE=f'fold{fold}_seed{seed}_cxr_candidate';r=runmap[fold,seed];folder=root/f'fold{fold}'/f'seed{seed}';need(read(folder/'binding.json')==r,'run_binding');verify(folder/'ehr_preprocessor.json',r['preprocessor_file_sha256'])
            rt=build_authorized_runtime(manifest,ledger,ledger_sha,preflight=pf,outer_fold=fold,seed=seed);ctx=require_context(rt);compat=_compat_context(ctx);frame=pd.read_csv(ctx.role_manifest_path,dtype={'stay_id':str,'subject_id':str});identity(frame,source);need(np.array_equal(frame.cxr_path.astype(str),source.cxr_path.astype(str)),'source_image_path');need(ctx.split_fingerprint==r['original_split_fingerprint'] and sha(ctx.role_manifest_path)==r['original_role_manifest_sha256'],'original_context_binding')
            dbframe=fold_id[fold];identity(dbframe,frame);need(np.array_equal(dbframe.role,frame.role),'corrected_role');need(canonical_hash(frame[['stay_id','subject_id','label','role','cxr_path']].astype(str).to_dict('records'))==r['ordered_role_identity_sha256'],'ordered_role_hash')
            _verify_upstream_wrapper(rt,ctx,compat,'cxr_encoder');cp=stage_paths(compat,'cxr_encoder');cm=read(cp.complete);ch=sha(cp.best)
            need(cm['status']=='complete' and cm['component']=='cxr_encoder' and cm['split_fingerprint']==compat.protocol.fingerprint and cm['context_transform_hash']==compat.transform_hash and cm['best_checkpoint_sha256']==ch and Path(cm['best_checkpoint']).resolve()==cp.best.resolve(),'cxr_checkpoint_marker')
            for f in (cp.best,cp.complete,cp.root/'p5.complete.json'):candidate_pins[f]=sha(f)
            roles={}
            for role in ROLES:
                fr=frame.loc[frame.role.eq(role)].reset_index(drop=True);dr=dbframe.loc[dbframe.role.eq(role)].reset_index(drop=True);identity(dr,fr);n=len(fr)
                # Only identities, image path and image age are read from original B1 context.
                with np.load(ctx.cache_paths[role],allow_pickle=False) as z:
                    identity(z,fr);need(np.array_equal(z['cxr_path'].astype(str),fr.cxr_path.astype(str)),'b1_image_path')
                    old_age=z['cxr_age'].copy()
                path=rt.run_root/'representations'/f'{role}.npz';marker=path.with_suffix('.complete.json');m=verify_stage_completion(marker,payload_paths={'cache':path},expected_contract=_completion_contract(rt,ctx,stage='representations',role=role));need(m['details']['reliability_placeholders_not_consumed'] is True,'original_feature_scope')
                candidate_pins[path]=sha(path);candidate_pins[marker]=sha(marker)
                with np.load(path,allow_pickle=False) as z:
                    identity(z,fr);visual=z['cxr'];entropy=z['cxr_prediction_entropy'];age=z['cxr_age'];need(visual.shape==(n,512) and entropy.shape==(n,) and np.isfinite(visual).all() and np.isfinite(entropy).all() and np.all((entropy>=0)&(entropy<=1.000001)),'cxr_fields');need(np.array_equal(age,old_age),'original_age_binding')
                    exact_age=np.asarray([48-float(x/3600) for x in dr.elapsed],np.float64);need(np.max(np.abs(exact_age-age.astype(float)))*3600<=1.02,'corrected_age_binding')
                    explicit=False
                    if role!='outer_evaluation':
                        pr='development' if role=='calibration' else role;pp,pm=_representation_paths(compat,pr);side=read(pm);need(side['status']=='complete' and side['role']==pr and side['split_fingerprint']==compat.protocol.fingerprint and side['context_transform_hash']==compat.transform_hash and side['cxr_checkpoint_sha256']==ch and side['cache_sha256']==sha(pp) and side['b1_context_sha256']==sha(compat.cache_paths[pr]),'p4_cxr_checkpoint_binding')
                        with np.load(pp,allow_pickle=False) as zz:
                            identity(zz,fr);need(np.array_equal(zz['cxr'],visual) and np.array_equal(zz['cxr_prediction_entropy'],entropy),'p4_p5_cxr_field_parity')
                        candidate_pins[pp]=sha(pp);candidate_pins[pm]=sha(pm);explicit=True
                roles[role]={'stays':n,'invalid_anchors':int((dr.anchor_valid==0).sum()),'cxr_representation_sha256':candidate_pins[path],'cxr_completion_sha256':candidate_pins[marker],'explicit_p4_checkpoint_binding':explicit}
            contexts.append((rt,ctx.metadata));runs.append({'fold':fold,'seed':seed,'cxr_checkpoint_sha256':ch,'cxr_checkpoint_completion_sha256':candidate_pins[cp.complete],'cxr_checkpoint_wrapper_sha256':candidate_pins[cp.root/'p5.complete.json'],'roles':roles})
            print(f'P4E4B3_CXR fold={fold} seed={seed} roles=4',file=sys.stderr,flush=True)
    STAGE='final_integrity'
    for f,h in {**pins,**db_pins,**candidate_pins}.items():verify(f,h)
    for rt,metadata in contexts:need(require_context(rt).metadata==metadata,'original_context_changed')
    old.verify_protected(repo)
    print(json.dumps({'status':'PASS','artifact_type':'TRCG_P4E4B3_MODEL_CONTEXT_PREFLIGHT_V1','aggregate_only':True,'source_sha256':sha(Path(__file__).resolve()),'tensor_result_sha256':TENSOR_RESULT,'policy_sha256':POLICY,'quality_by_fold':quality_totals,'quality_identical_across_folds':True,'physical_quality_rows':14724,'cxr_candidate_checkpoints':len(runs),'cxr_candidate_role_caches':sum(len(r['roles']) for r in runs),'explicit_p4_checkpoint_bound_roles':sum(x['explicit_p4_checkpoint_binding'] for r in runs for x in r['roles'].values()),'runs':runs,'no_clinical_model_execution_or_cache_writes_or_cxr_reuse':True,'historical_holdout_episodes_not_read':True,'original_p5_protected_pins_verified':True,'limitations':['Synthetic independent-view encoder test only; real corrected model not executed.','Original image path and source manifest identity checked; historical image bytes not authenticated.','Outer P5 representation marker binds role/context and payload but does not explicitly name the CXR checkpoint hash; no unconditional cross-experiment reuse authorized.','Original clinical-change and quality-proxy fields are nonconsumed compatibility placeholders in P5, not new clinical features.']},indent=2,sort_keys=True,allow_nan=False))

if __name__=='__main__':
    try:main()
    except Exception as e:
        print(json.dumps({'status':'STOPPED','stage':STAGE,'exception':type(e).__name__,'frames':[{'file':Path(f.filename).name,'function':f.name,'line':f.lineno} for f in traceback.extract_tb(e.__traceback__)[-5:]]}),file=sys.stderr);sys.exit(1)
