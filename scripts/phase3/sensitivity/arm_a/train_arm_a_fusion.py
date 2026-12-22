#!/usr/bin/env python3
"""Arm A: seven original fusion heads x nine contexts. Fit/monitor only.
Reuses pinned completed EHR/alignment and representation artifacts; never rebuilds them.
"""
from __future__ import annotations
import argparse, copy, hashlib, importlib.util, json, os, shutil, sys, time, traceback, tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
ALIGNMENT='cb6ac705635c44e8bdfb740cf5ddb6d18c9966e08a67a45b89bbbf0eb26065c8'
ALIGNMENT_RUNNER='df83522d62755f2270c2555f381aaefeb7e727020ba7ae54286baaf5a6d7d95a'
FUSION_SOURCE='82b499525db97ae3bfc7cfdc4b30ee5ebe230e8a312b5abf2d9923429322d8b3'
GRID={(f,s) for f in (2,3,4) for s in (42,43,44)}
ROLES=('fit','monitor')
MODELS=('frozen_mlp','safe_trcg','p4_null_w','p4_a_w','p5_null_u','attention','medfuse_style')
STAGE='setup'
def need(v,tag):
    if not v: raise RuntimeError(tag)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()
def pin(p,h):
    p=Path(p);need(p.is_file() and not p.is_symlink() and p.resolve()==p.absolute() and sha(p)==h,'PIN_MISMATCH');return p
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def canon(x): return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def load(n,p,h):
    pin(p,h);s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);sys.modules[n]=m;s.loader.exec_module(m);return m
def index(rows):
    d={(r['fold'],r['seed']):r for r in rows};need(len(rows)==9 and set(d)==GRID,'RUN_GRID');return d

def retry_replace(src,dst,replace=os.replace,sleep=time.sleep):
    # Retry publication only; never regenerate an epoch, skip a hash or replace
    # a completed checkpoint. Windows sharing/access conflicts can be transient.
    for i in range(9):
        try: return replace(src,dst)
        except PermissionError as exc:
            if i==8 or getattr(exc,'winerror',None) not in (5,32,33): raise
            sleep(min(.25*2**i,4.0))
class JournalOS:
    def __getattr__(self,n): return getattr(os,n)
    def replace(self,src,dst): return retry_replace(src,dst)

def alignment_base(a):
    keys=('runner_sha256','ehr_aggregate_sha256','materialization_sha256','schedule_sha256','source_inventory_sha256','cxr_proof_sha256','recipe','environment','scope')
    return {k:a[k] for k in keys}
def alignment_contract(a,r,counts):
    return {**alignment_base(a),'stage':'alignment','fold':r['fold'],'seed':r['seed'],'roles':list(ROLES),'ehr_best_sha256':r['ehr_best_sha256'],'cxr_checkpoint_sha256':r['cxr_checkpoint_sha256'],'representation_sha256':r['representation_sha256'],'role_counts':counts}
def verify_aggregate(a,ea):
    need(a['status']=='COMPLETE' and a['aggregate_only'] is True and a['completed_contexts']==9 and a['runner_sha256']==ALIGNMENT_RUNNER,'ALIGNMENT_GATE')
    for k in ('same_subject_masking','raw_scan','ehr_retraining','cxr_training','fusion_training','calibration','outer_evaluation','historical_holdout_access'):need(a[k] is False,'ALIGNMENT_SCOPE')
    need(a['materialization_sha256']==ea['arm_a_aggregate_sha256'] and a['schedule_sha256']==ea['schedule_sha256'] and a['source_inventory_sha256']==ea['source_inventory_sha256'],'UPSTREAM_LINEAGE')
    ar,er=index(a['runs']),index(ea['runs'])
    for key,r in ar.items():
        need(r['ehr_best_sha256']==er[key]['best_sha256'] and r['roles']==er[key]['roles'],'EHR_LINEAGE')
        need(canon(alignment_contract(a,r,r['roles']))==r['contract_sha256'],'ALIGNMENT_CONTRACT')
        need(1<=r['best_epoch']<=r['epochs_completed']<=a['recipe']['epoch_limit'] and (r['epochs_completed']==a['recipe']['epoch_limit'] or r['epochs_completed']-r['best_epoch']==a['recipe']['patience']),'ALIGNMENT_EPOCHS')
        need(r['valid_anchors']=={k:r['roles'][k]['stays']-r['roles'][k]['invalid_anchors'] for k in ROLES},'ANCHOR_COUNTS')
    return ar,er

def read_cache(al,cache,role,binding,row,ds,vis):
    p=cache/(role+'.npz');m=cache/(role+'.json');need(not (cache/(role+'.npz.partial')).exists() and not (cache/(role+'.json.partial')).exists(),'CACHE_PARTIAL')
    marker=read(m);need(marker['binding']==binding and marker['sha256']==row['representation_sha256'][role] and marker['stays']==len(ds.rows),'CACHE_BINDING')
    pin(p,marker['sha256']);mh=sha(m)
    with np.load(p,allow_pickle=False) as z:a={k:z[k] for k in z.files}
    need(al.check_rep(a,ds,vis)==marker['valid_anchors']==row['valid_anchors'][role],'CACHE_ANCHORS');pin(p,marker['sha256']);pin(m,mh)
    return a,{p:marker['sha256'],m:mh}

def completed_alignment(s1,api,device,path,contract,row):
    need(canon(contract)==row['contract_sha256'],'ALIGNMENT_CONTRACT');pin(path/'best.pt',row['best_sha256'])
    model=api.AlignmentProjectors().to(device);m=s1.finished(path,contract,model)
    need(m is not None and all(m[k]==row[k] for k in ('best_epoch','epochs_completed','best_sha256','contract_sha256','history_sha256')),'ALIGNMENT_COMPLETION');return model

def main():
    global STAGE
    p=argparse.ArgumentParser(allow_abbrev=False);p.add_argument('--repo',type=Path,required=True);p.add_argument('--downloads',type=Path,required=True);p.add_argument('--mode',choices=('preflight','run'),required=True);p.add_argument('--approve-arm-a-fusion-only',action='store_true');a=p.parse_args()
    need(a.approve_arm_a_fusion_only==(a.mode=='run'),'EXECUTION_SCOPE');need(torch.cuda.is_available(),'CUDA_REQUIRED');device=torch.device('cuda:0');repo=a.repo.resolve(strict=True);dl=a.downloads.resolve(strict=True);results=dl/'TRCG_Phase3_Results';package=dl/'TRCG_P11E_ARM_A_EHR_TRAINING_V11';source=package/'source'
    STAGE='source_and_upstream_pins';al=load('_arm_a_alignment',dl/'TRCG_P11E_ARM_A_ALIGNMENT_V1.py',ALIGNMENT_RUNNER);fu=load('_original_fusion',HERE/'TRCG_P4E6_FUSION_RUNNER_V1.py',FUSION_SOURCE);need(tuple(fu.MODELS)==MODELS,'FUSION_MODEL_GRID');e=al.load(package/'train_arm_a_ehr.py')
    ap=pin(results/'p11e_arm_a_alignment_aggregate_v1.json',ALIGNMENT);aa=read(ap);ep=pin(results/'p11e_arm_a_ehr_training_aggregate_v1.json',aa['ehr_aggregate_sha256']);ea=read(ep);ar,er=verify_aggregate(aa,ea);need(aa['ehr_aggregate_sha256']==al.EHR_AGG and ea['status']=='COMPLETE','EHR_GATE')
    state=e.inputs(SimpleNamespace(repo=repo,source=source,results=results));repo,results,pins,_,s1,core,j,g,api,material,runs,orig,root,ref=state
    need(canon({str(k.relative_to(repo)).replace('\\','/'):v for k,v in pins.items() if k.is_relative_to(repo)})==aa['source_inventory_sha256'],'SOURCE_INVENTORY')
    pins.update({ap:ALIGNMENT,ep:aa['ehr_aggregate_sha256'],package/'train_arm_a_ehr.py':al.EHR_RUNNER,dl/'TRCG_P11E_ARM_A_ALIGNMENT_V1.py':ALIGNMENT_RUNNER,HERE/'TRCG_P4E6_FUSION_RUNNER_V1.py':FUSION_SOURCE,results/'p11e_arm_a_ehr_preflight_v1.json':ea['preflight_sha256']})
    e.seal(pins);need(s1.environment(device)==aa['environment']==ea['environment'],'UPSTREAM_ENVIRONMENT')
    schedule=read(source/'TRCG_P4E5_TRAINING_SCHEDULE_PENDING_V3.json');recipes=schedule['original_recipes_scalar_subset'];need(aa['recipe']==recipes['temporal_alignment'],'ALIGNMENT_RECIPE');fapi=fu.import_fusion_api()
    cr,rr=[al.proof(n,dl,repo) for n in al.PROOFS];need(aa['cxr_proof_sha256']==al.PROOFS and cr['status']==rr['status']=='PASS' and rr['controls_pass'] is True and rr['control_joint_exact_rows']==81 and rr['outer_joint_exact_rows']==8832,'CXR_PROOF');cm,rm=index(cr['runs']),index(rr['runs'])
    from p5.production_context import production_run_root
    from src.models.trcg_encoders import CXRMortality
    work=repo/'phase3_p11e_arm_a_v1';out=s1.ensure_dir(work/'private_fusion_v1');need(shutil.disk_usage(out).free>=4*(1<<30),'DISK_SPACE')
    j.os=JournalOS() # local module proxy: bounded retry only at CURRENT publication
    base={'runner_sha256':sha(__file__),'original_fusion_source_sha256':FUSION_SOURCE,'alignment_aggregate_sha256':ALIGNMENT,'ehr_aggregate_sha256':aa['ehr_aggregate_sha256'],'materialization_sha256':aa['materialization_sha256'],'source_inventory_sha256':aa['source_inventory_sha256'],'schedule_sha256':aa['schedule_sha256'],'environment':s1.environment(device),'scope':'arm_a_fusion_fit_monitor_only','models':list(MODELS),'recipes':{n:recipes[n] for n in MODELS}}
    pre=results/'p11e_arm_a_fusion_preflight_v1.json';output=results/'p11e_arm_a_fusion_aggregate_v1.json'
    with s1.writer_lock(out):
        if a.mode=='preflight':
            STAGE='synthetic_fusion_resume';threads=torch.get_num_threads()
            try: checks=fu.synthetic(s1,j,fapi,api,device)
            finally: torch.set_num_threads(threads)
            need(checks==dict.fromkeys(MODELS,True),'SYNTHETIC_CHECKS')
        else:
            pr=read(pre);need(all(pr.get(k)==v for k,v in base.items()) and pr['status']=='PASS' and pr['checks']==dict.fromkeys(MODELS,True) and pr['checked_contexts']==9,'PREFLIGHT_GATE');pins[pre]=sha(pre)
        completed=[];checked=0
        for f in e.FOLDS:
            STAGE=f'fold_{f}_data';data,vocab,counts=e.fold_data(f,state,True)
            for s in e.SEEDS:
                STAGE=f'upstream_f{f}_s{s}';e.seal(pins);r=ar[f,s];q=er[f,s];need(r['roles']==counts,'ROLE_BINDING')
                eroot=work/'private_ehr_training_v1'/f'fold{f}'/f'seed{s}'/'ehr';alroot=work/'private_alignment_v1'/f'fold{f}'/f'seed{s}'
                ehr=al.ehr_best(e,s1,api,vocab,device,eroot,q,ea,runs[f],orig,counts);alignment=completed_alignment(s1,api,device,alroot/'alignment',alignment_contract(aa,r,counts),r)
                original=production_run_root(outer_fold=f,seed=s);need(original.is_relative_to(repo/'p5/generated'),'CXR_ROOT');need(cm[f,s]['cxr_checkpoint_sha256']==r['cxr_checkpoint_sha256'],'CXR_LINEAGE')
                reps={};localpins={eroot/'best.pt':q['best_sha256'],alroot/'alignment'/'best.pt':r['best_sha256']}
                for role in ROLES:
                    vis,pp=al.cxr_inputs(original,cm[f,s],rm[f,s],data[role],role,j);localpins.update(pp)
                    b=canon({**alignment_base(aa),'fold':f,'seed':s,'role':role,'ehr_best_sha256':q['best_sha256'],'tensor_sha256':runs[f]['database_sha256'],'cxr_sha256':cm[f,s]['roles'][role]['cxr_representation_sha256']})
                    reps[role],pp=read_cache(al,alroot/'representations',role,b,r,data[role],vis);localpins.update(pp);fu.verify_arrays(reps[role]);del vis
                # The two original completion markers and exact checkpoint bytes
                # were independently pinned by the CXR replay proof, not by a new local manifest.
                cp=original/'context/b2/cxr_encoder'/'best.pt';pin(cp,r['cxr_checkpoint_sha256']);cxr=CXRMortality(None);payload=torch.load(cp,map_location='cpu',weights_only=True);cxr.load_state_dict(payload['model'],strict=True);del payload
                dep={'ehr_head_state':s1.state_cpu(ehr.head),'cxr_head_state':s1.state_cpu(cxr.head),'alignment_state':s1.state_cpu(alignment),'ehr_head':copy.deepcopy(ehr.head).cpu(),'alignment':copy.deepcopy(alignment).cpu(),'clinical_dim':10,'quality_dim':10};del ehr,alignment,cxr;torch.cuda.empty_cache()
                e.seal(localpins);checked+=1;print(f'P11E_ARM_A_FUSION_BIND_PASS fold={f} seed={s} contexts={checked}/9',flush=True)
                if a.mode=='run':
                    models={}
                    for name in MODELS:
                        STAGE=f'fusion_{name}_f{f}_s{s}';dev=torch.device('cpu') if name in ('attention','medfuse_style') else device;recipe=recipes[name]
                        contract={**base,'fold':f,'seed':s,'model':name,'recipe':recipe,'model_environment':s1.environment(dev),'roles':list(ROLES),'role_counts':counts,'ehr_best_sha256':q['best_sha256'],'alignment_best_sha256':r['best_sha256'],'cxr_checkpoint_sha256':r['cxr_checkpoint_sha256'],'representation_sha256':r['representation_sha256'],'representation_hashes':fu.representation_hashes(reps['fit'],reps['monitor'])}
                        dest=s1.ensure_dir(out/f'fold{f}'/f'seed{s}'/name);model,mark=fu.train_fusion(s1,j,fapi,name,dep,reps['fit'],reps['monitor'],dev,s,recipe,dest,contract)
                        models[name]={k:mark[k] for k in ('best_epoch','epochs_completed','best_sha256','contract_sha256','history_sha256')};del model;print(f'P11E_ARM_A_FUSION_HEAD_COMPLETE fold={f} seed={s} model={name} completed={7*len(completed)+len(models)}/63',flush=True)
                    completed.append({'fold':f,'seed':s,'roles':counts,'ehr_best_sha256':q['best_sha256'],'alignment_best_sha256':r['best_sha256'],'cxr_checkpoint_sha256':r['cxr_checkpoint_sha256'],'representation_sha256':r['representation_sha256'],'models':models})
                e.seal(localpins);del reps,dep;torch.cuda.empty_cache()
            del data
        e.seal(pins);need(checked==9,'CONTEXT_GRID')
        if a.mode=='preflight':e.write_once(pre,{**base,'status':'PASS','aggregate_only':True,'checked_contexts':9,'checks':checks,'clinical_training':False});print('P11E_ARM_A_FUSION_PREFLIGHT_PASS',flush=True)
        else:
            need(len(completed)==9 and sum(len(r['models']) for r in completed)==63,'FUSION_GRID');e.write_once(output,{**base,'status':'COMPLETE','aggregate_only':True,'completed_contexts':9,'completed_training_stages':63,'runs':completed,'ehr_retraining':False,'cxr_training':False,'alignment_training':False,'same_subject_masking':False,'raw_scan':False,'calibration':False,'outer_evaluation':False,'historical_holdout_access':False,'limitations':['Arm A selected-cell repairs only; original contrastive loss retained.','Fit/monitor only; no final performance evidence.','Original CXR checkpoint and cache provenance reused.']});print('UPLOAD: '+str(output),flush=True)
if __name__=='__main__':
    try:main()
    except Exception as exc:
        tag=str(exc);print(json.dumps({'status':'STOPPED','stage':STAGE,'exception':type(exc).__name__,'category':tag if isinstance(exc,RuntimeError) and tag.replace('_','').isalnum() and tag.isupper() else 'LOCAL_CHECK_FAILED','frames':[{'file':Path(f.filename).name,'function':f.name,'line':f.lineno} for f in traceback.extract_tb(exc.__traceback__)[-5:]]}),file=sys.stderr,flush=True);sys.exit(1)
