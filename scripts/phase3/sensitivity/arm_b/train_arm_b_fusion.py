#!/usr/bin/env python3
"""Arm B: fit/monitor only; four alignment-dependent heads, original tensors and encoders."""
from __future__ import annotations
import argparse,copy,hashlib,importlib.util,json,os,shutil,sys,traceback
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
"""Pure aggregate gates, shared by the runner and tests."""
import hashlib,json
GRID={(f,s) for f in (2,3,4) for s in (42,43,44)}
ALIGNMENT='f0c85e3d7874d5a10869ee543e216990b5ac33b99065c2681a982cfc3c2a98aa'
RUNNER='834b4ac4e5e4a5cb633dd7345d484569541cc5ae921a9f3ab4381afb81bb5e7b'
MASKED='2901a9645da45439108a01a8073c50365c569e4469f839c7c730c7a80d896011'
PILOT='0d307d2a4a49890e11b9ce0e5e30dfdb7cd1c0e978a95bcb0ca934d7cc2f42c5'
REMAINING='c9c8a4702a20cf6b3753e16edcc9ac321764144b887106d544dc36a1bd5152ba'
SCHEDULE='95be5423dc63e2472ae3fe36c3c2795574688844dad230a4628428ecda70f9be'
INVENTORY='d3bb598531f8d674ef1ae91e8c8b2148298832697f6b3f6c96b656ea04c3251c'
ROLES=('fit','monitor')
MODELS=('safe_trcg','p4_null_w','p4_a_w','p5_null_u')
UNCHANGED=('frozen_mlp','attention','medfuse_style')
BASE_KEYS=('runner_sha256','masked_training_sha256','original_stage1_aggregate_sha256s','schedule_sha256','source_inventory_sha256','cxr_proof_sha256','recipe','environment','scope')
def need(x,tag):
    if not x:raise RuntimeError(tag)
def canon(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def index(rows):
    d={(r['fold'],r['seed']):r for r in rows}
    need(len(rows)==9 and set(d)==GRID,'RUN_GRID')
    return d
def digest(x):
    return isinstance(x,str) and len(x)==64 and all(c in '0123456789abcdef' for c in x)
def verify_aggregate(a,prior):
    need(a['status']=='COMPLETE' and a['aggregate_only'] is True and a['completed_contexts']==9 and a['same_subject_masking'] is True,'ALIGNMENT_GATE')
    need(a['runner_sha256']==RUNNER and a['masked_training_sha256']==MASKED and a['schedule_sha256']==SCHEDULE and a['source_inventory_sha256']==INVENTORY and a['original_stage1_aggregate_sha256s']==[PILOT,REMAINING],'ALIGNMENT_SOURCE')
    need(a['scope']=='arm_b_reference_inputs_masked_alignment_fit_monitor_only','ALIGNMENT_SCOPE')
    for k in ('unit_repairs','ehr_retraining','cxr_training','fusion_training','calibration','outer_evaluation','historical_holdout_access','raw_scan'):
        need(a[k] is False,'ALIGNMENT_SCOPE')
    need(a['recipe']=={'epoch_limit':50,'learning_rate':.001,'optimizer':'adamw','patience':8,'requested_batch_size':128,'weight_decay':.0001},'ALIGNMENT_RECIPE')
    rows=index(a['runs'])
    for key,r in rows.items():
        q=prior[key]
        need(r['ehr_best_sha256']==q['ehr']['best_sha256'] and r['reference_alignment_best_sha256']==q['alignment']['best_sha256'] and r['reference_alignment_contract_sha256']==q['alignment']['contract_sha256'],'ORIGINAL_STAGE1_LINEAGE')
        need(1<=r['best_epoch']<=r['epochs_completed']<=50 and (r['epochs_completed']==50 or r['epochs_completed']-r['best_epoch']==8),'ALIGNMENT_EPOCHS')
        need(all(digest(r[k]) for k in ('best_sha256','history_sha256','contract_sha256','cxr_checkpoint_sha256')) and set(r['representation_sha256'])==set(ROLES) and all(digest(v) for v in r['representation_sha256'].values()),'ALIGNMENT_HASHES')
        for role in ROLES:
            n=r['roles'][role];p=q['roles'][role]
            need(all(n[k]==p[k] for k in ('stays','subjects','deaths')) and n['stays']-n['invalid_anchors']==p['valid_anchors'],'ORIGINAL_ROLE_COUNTS')
        gate=r['membership_gate']
        need(gate['checked_epochs']==50 and gate['checked_fit_batches']==50*((r['roles']['fit']['stays']-r['roles']['fit']['invalid_anchors'])//128) and gate['potential_blocked_directed_entries']>0 and gate['potential_blocked_directed_entries']%2==0 and gate['monitor_blocked_directed_entries']>0 and gate['monitor_blocked_directed_entries']%2==0,'MEMBERSHIP_GATE')
    return rows
def alignment_contract(a,r,rh):
    return {**{k:a[k] for k in BASE_KEYS},'stage':'alignment','fold':r['fold'],'seed':r['seed'],'roles':list(ROLES),'role_counts':r['roles'],'ehr_best_sha256':r['ehr_best_sha256'],'reference_alignment_best_sha256':r['reference_alignment_best_sha256'],'reference_alignment_contract_sha256':r['reference_alignment_contract_sha256'],'cxr_checkpoint_sha256':r['cxr_checkpoint_sha256'],'representation_hashes':rh,'representation_sha256':r['representation_sha256'],'same_subject_masking':True,'membership_gate':r['membership_gate']}

HERE=Path(__file__).resolve().parent
AL='df83522d62755f2270c2555f381aaefeb7e727020ba7ae54286baaf5a6d7d95a'
FU='82b499525db97ae3bfc7cfdc4b30ee5ebe230e8a312b5abf2d9923429322d8b3'
STAGE='setup'
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()
def pin(p,h):
    p=Path(p);need(p.is_file() and not p.is_symlink() and p.resolve()==p.absolute() and sha(p)==h,'PIN_MISMATCH');return p
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def load(n,p,h):
    pin(p,h);sp=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(sp);sys.modules[n]=m;sp.loader.exec_module(m);return m
def cache(al,root,role,r,ac,ds,vis):
    path=root/(role+'.npz');mark=root/(role+'.json')
    need(not (root/(role+'.npz.partial')).exists() and not (root/(role+'.json.partial')).exists(),'CACHE_PARTIAL')
    h=r['representation_sha256'][role];pin(path,h);mh=sha(mark);pin(mark,mh);m=read(mark)
    binding=canon({'reference_contract':r['reference_alignment_contract_sha256'],'role':role,'original_hashes':ac['representation_hashes'][role]})
    need(m['binding']==binding and m['sha256']==h and m['stays']==len(ds.rows),'CACHE_BINDING')
    with np.load(path,allow_pickle=False) as z:a={k:z[k] for k in z.files}
    need(al.check_rep(a,ds,vis)==m['valid_anchors']==r['roles'][role]['stays']-r['roles'][role]['invalid_anchors'],'CACHE_ANCHORS')
    pin(path,h);pin(mark,mh)
    return a,{path:h,mark:mh}
def completed(s1,path,contract,row,model):
    need(canon(contract)==row['contract_sha256'],'MASKED_CONTRACT')
    pin(path/'best.pt',row['best_sha256']);m=s1.finished(path,contract,model)
    need(m is not None and all(m[k]==row[k] for k in ('best_epoch','epochs_completed','best_sha256','history_sha256','contract_sha256')),'MASKED_COMPLETION')
    return model
def dependency_probe(fu,s1,api,dev,seed,dep,refdep):
    # Actual initialized model-state equality under replacement of the alignment only.
    # Baselines must be bit-identical; affected heads must load different states.
    checks={}
    for name in fu.MODELS:
        device=torch.device('cpu') if name in ('attention','medfuse_style') else dev
        x=fu.build_model(api,name,seed,dep,device);y=fu.build_model(api,name,seed,refdep,device)
        same=s1.same_state(s1.state_cpu(x),s1.state_cpu(y))
        need(same==(name in UNCHANGED),'MODEL_DEPENDENCY_CHANGED')
        need({k:v.requires_grad for k,v in x.named_parameters()}=={k:v.requires_grad for k,v in y.named_parameters()},'TRAINABILITY_CHANGED')
        checks[name]=not same
        del x,y
    return checks
def main():
    global STAGE
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--repo',type=Path,required=True);p.add_argument('--downloads',type=Path,required=True)
    p.add_argument('--mode',choices=('preflight','run'),required=True);p.add_argument('--approve-arm-b-fusion-only',action='store_true')
    a=p.parse_args();need(a.approve_arm_b_fusion_only==(a.mode=='run'),'EXECUTION_SCOPE')
    need(torch.cuda.is_available(),'CUDA_REQUIRED');dev=torch.device('cuda:0');dl=a.downloads.resolve(strict=True);repo=a.repo.resolve(strict=True);results=dl/'TRCG_Phase3_Results'
    STAGE='source_and_upstream_pins'
    bp=dl/'TRCG_P11E_ARM_B_ALIGNMENT_V1';b=load('_arm_b_alignment',bp/'train_arm_b.py',RUNNER)
    al=load('_arm_a_alignment',dl/'TRCG_P11E_ARM_A_ALIGNMENT_V1.py',AL)
    fu=load('_original_fusion',dl/'TRCG_P11E_ARM_A_FUSION_V1'/'TRCG_P4E6_FUSION_RUNNER_V1.py',FU)
    need(set(fu.MODELS)==set(MODELS+UNCHANGED),'MODEL_GRID')
    pkg=dl/'TRCG_P11E_ARM_A_EHR_TRAINING_V11';source=pkg/'source';e=al.load(pkg/'train_arm_a_ehr.py')
    state=e.inputs(SimpleNamespace(repo=repo,source=source,results=results));repo,results,pins,_,s1,core,j,g,api,_,_,orig,_,ref=state
    ap=pin(results/'p11e_arm_b_alignment_aggregate_v1.json',ALIGNMENT);agg=read(ap)
    pp=pin(bp/'task1_p4e5d_stage1_pilot_f2_s42_v1.json',PILOT);rp=pin(bp/'task1_p4e5d_stage1_remaining_v1.json',REMAINING)
    pa,ra=read(pp),read(rp)
    for d,n in ((pa,1),(ra,8)):
        need(d['artifact_type']=='TRCG_P4E5D_STAGE1_TRAINING_V1' and d['status']=='AUTHORIZED_SUBSET_COMPLETE' and d['completed_contexts']==n and d['completed_training_stages']==2*n and d['aggregate_only'] is True and d['historical_holdout_episodes_not_read'] is True and d['source_sha256']==sha(source/'TRCG_P4E5D_STAGE1_RUNNER_V1.py') and d['scientific_schedule_sha256']==SCHEDULE,'ORIGINAL_STAGE1_AGGREGATE')
    prior=index(pa['runs']+ra['runs']);rows=verify_aggregate(agg,prior)
    env=s1.environment(dev);need(env==agg['environment']==pa['environment']==ra['environment'],'UPSTREAM_ENVIRONMENT')
    need(canon({str(k.relative_to(repo)).replace('\\','/'):v for k,v in pins.items() if k.is_relative_to(repo)})==agg['source_inventory_sha256'],'SOURCE_INVENTORY')
    pins.update({ap:ALIGNMENT,pp:PILOT,rp:REMAINING,bp/'train_arm_b.py':RUNNER,bp/'masked_training.py':MASKED,Path(al.__file__):AL,Path(fu.__file__):FU,pkg/'train_arm_a_ehr.py':al.EHR_RUNNER})
    e.seal(pins)
    schedule=read(source/'TRCG_P4E5_TRAINING_SCHEDULE_PENDING_V3.json');recipes=schedule['original_recipes_scalar_subset']
    need(agg['recipe']==recipes['temporal_alignment'] and agg['schedule_sha256']==s1.SCHEDULE,'RECIPE_BINDING')
    cr,rr=[al.proof(n,dl,repo) for n in al.PROOFS]
    need(agg['cxr_proof_sha256']==al.PROOFS and cr['status']==rr['status']=='PASS' and rr['controls_pass'] is True and rr['control_joint_exact_rows']==81 and rr['outer_joint_exact_rows']==8832,'CXR_PROOF')
    cm,rm=index(cr['runs']),index(rr['runs']);fapi=fu.import_fusion_api()
    from p5.production_context import production_run_root
    from src.models.trcg_encoders import CXRMortality
    work=repo/'phase3_p11e_arm_b_v1';alignment_root=work/'private_alignment_v1';out=s1.ensure_dir(work/'private_fusion_v1')
    oldroot=repo/'p4e1/generated/corrected-availability-v1/stage1-training-v1'
    need(shutil.disk_usage(out).free>=4*(1<<30),'DISK_SPACE');j.os=b.JournalOS()
    base={'runner_sha256':sha(__file__),'gate_sha256':sha(__file__),'original_fusion_source_sha256':FU,'alignment_aggregate_sha256':ALIGNMENT,'original_stage1_aggregate_sha256s':[PILOT,REMAINING],'source_inventory_sha256':agg['source_inventory_sha256'],'schedule_sha256':agg['schedule_sha256'],'environment':env,'scope':'arm_b_reference_inputs_masked_alignment_fusion_fit_monitor_only','models':list(MODELS),'unchanged_fusion_models':list(UNCHANGED),'recipes':{n:recipes[n] for n in MODELS},'same_subject_masking':True,'unit_repairs':False}
    pre=results/'p11e_arm_b_fusion_preflight_v1.json';output=results/'p11e_arm_b_fusion_aggregate_v1.json'
    completed=[];checks=[]
    with s1.writer_lock(out):
        STAGE='synthetic_fusion_resume'
        if a.mode=='preflight':
            threads=torch.get_num_threads()
            try:syn=fu.synthetic(s1,j,fapi,api,dev,models=MODELS)
            finally:torch.set_num_threads(threads)
            need(syn==dict.fromkeys(MODELS,True),'SYNTHETIC_CHECKS')
        else:
            pr=read(pre);need(pr['status']=='PASS' and all(pr.get(k)==v for k,v in base.items()) and pr['synthetic_checks']==dict.fromkeys(MODELS,True) and len(pr['checks'])==9,'PREFLIGHT_GATE')
            pins[pre]=sha(pre)
        for f in (2,3,4):
            STAGE=f'fold_{f}_reference';data,counts=b.old_dataset(f,ref,orig,core,g)
            for s in (42,43,44):
                STAGE=f'upstream_f{f}_s{s}';e.seal(pins);r=rows[f,s];q=prior[f,s];t=orig[f,s];old=oldroot/f'fold{f}'/f'seed{s}';ar=alignment_root/f'fold{f}'/f'seed{s}'
                need(counts==r['roles'],'ROLE_BINDING');vocab=read(ref/f'fold{f}'/f'seed{s}'/'ehr_preprocessor.json')['categorical_vocab']
                api.configure_reproducibility(s,device=dev)
                ehr,ec=b.completed_original(s1,old/'ehr',q['ehr'],api.EHRMortality(vocab).to(dev))
                refalignment,ac=b.completed_original(s1,old/'alignment',q['alignment'],api.AlignmentProjectors().to(dev))
                need(ec['fold']==ac['fold']==f and ec['seed']==ac['seed']==s and ec['tensor_database_sha256']==ac['tensor_database_sha256']==t['fold_tensor_database_sha256'] and ac['ehr_best_sha256']==r['ehr_best_sha256'] and ac['recipe']==agg['recipe'] and ec['environment']==ac['environment']==env,'ORIGINAL_CONTRACT_LINEAGE')
                original=production_run_root(outer_fold=f,seed=s);need(original.is_relative_to(repo/'p5/generated') and cm[f,s]['cxr_checkpoint_sha256']==r['cxr_checkpoint_sha256'],'CXR_LINEAGE')
                localpins={old/'ehr'/'best.pt':r['ehr_best_sha256'],old/'alignment'/'best.pt':r['reference_alignment_best_sha256'],ar/'alignment'/'best.pt':r['best_sha256']}
                reps={}
                for role in ROLES:
                    vis,ppins=al.cxr_inputs(original,cm[f,s],rm[f,s],data[role],role,j);localpins.update(ppins)
                    need(ac['fit_monitor_cxr_sha256'][role]==cm[f,s]['roles'][role]['cxr_representation_sha256'],'ORIGINAL_CXR_BINDING')
                    reps[role],ppins=cache(al,ar/'representations',role,r,ac,data[role],vis);localpins.update(ppins);fu.verify_arrays(reps[role]);del vis
                rh=fu.representation_hashes(reps['fit'],reps['monitor']);need(rh==ac['representation_hashes'],'ORIGINAL_REPRESENTATION_HASHES')
                ct=alignment_contract(agg,r,rh);alignment=completed(s1,ar/'alignment',ct,r,api.AlignmentProjectors().to(dev))
                cp=original/'context/b2/cxr_encoder'/'best.pt';pin(cp,r['cxr_checkpoint_sha256']);cxr=CXRMortality(None);payload=torch.load(cp,map_location='cpu',weights_only=True);cxr.load_state_dict(payload['model'],strict=True);del payload
                dep={'ehr_head_state':s1.state_cpu(ehr.head),'cxr_head_state':s1.state_cpu(cxr.head),'alignment_state':s1.state_cpu(alignment),'ehr_head':copy.deepcopy(ehr.head).cpu(),'alignment':copy.deepcopy(alignment).cpu(),'clinical_dim':10,'quality_dim':10}
                refdep={**dep,'alignment_state':s1.state_cpu(refalignment),'alignment':copy.deepcopy(refalignment).cpu()}
                check={'fold':f,'seed':s,'representation_exact':True,'model_initialization_changed':dependency_probe(fu,s1,fapi,dev,s,dep,refdep)}
                del refdep,ehr,cxr,alignment,refalignment;torch.cuda.empty_cache();e.seal(localpins)
                checks.append(check);print(f'P11E_ARM_B_FUSION_BIND_PASS fold={f} seed={s} contexts={len(checks)}/9',flush=True)
                if a.mode=='run':
                    need(check in pr['checks'],'PREFLIGHT_CONTEXT_CHANGED');models={}
                    for name in MODELS:
                        STAGE=f'fusion_{name}_f{f}_s{s}';recipe=recipes[name]
                        contract={**base,'fold':f,'seed':s,'model':name,'recipe':recipe,'model_environment':s1.environment(dev),'roles':list(ROLES),'role_counts':counts,'ehr_best_sha256':r['ehr_best_sha256'],'alignment_best_sha256':r['best_sha256'],'reference_alignment_best_sha256':r['reference_alignment_best_sha256'],'cxr_checkpoint_sha256':r['cxr_checkpoint_sha256'],'representation_sha256':r['representation_sha256'],'representation_hashes':rh}
                        dest=s1.ensure_dir(out/f'fold{f}'/f'seed{s}'/name)
                        model,mark=fu.train_fusion(s1,j,fapi,name,dep,reps['fit'],reps['monitor'],dev,s,recipe,dest,contract)
                        models[name]={k:mark[k] for k in ('best_epoch','epochs_completed','best_sha256','contract_sha256','history_sha256')};del model
                        print(f'P11E_ARM_B_FUSION_HEAD_COMPLETE fold={f} seed={s} model={name} completed={4*len(completed)+len(models)}/36',flush=True)
                    completed.append({'fold':f,'seed':s,'roles':counts,'ehr_best_sha256':r['ehr_best_sha256'],'alignment_best_sha256':r['best_sha256'],'reference_alignment_best_sha256':r['reference_alignment_best_sha256'],'cxr_checkpoint_sha256':r['cxr_checkpoint_sha256'],'representation_sha256':r['representation_sha256'],'models':models})
                e.seal(localpins);del reps,dep;torch.cuda.empty_cache()
            del data
        e.seal(pins);need(len(checks)==9,'CONTEXT_GRID')
        if a.mode=='preflight':
            e.write_once(pre,{**base,'status':'PASS','aggregate_only':True,'synthetic_checks':syn,'checks':checks,'clinical_training':False});print('P11E_ARM_B_FUSION_PREFLIGHT_PASS',flush=True)
        else:
            need(len(completed)==9 and sum(len(r['models']) for r in completed)==36,'FUSION_GRID')
            e.write_once(output,{**base,'status':'COMPLETE','aggregate_only':True,'completed_contexts':9,'completed_training_stages':36,'runs':completed,'dependency_checks':checks,'ehr_retraining':False,'cxr_training':False,'alignment_training':False,'raw_scan':False,'calibration':False,'outer_evaluation':False,'historical_holdout_access':False,'limitations':['Mask-only intervention; original recording-aware input and encoder representations retained.','Three unaffected fusion families are not trained; reference checkpoint/calibration authentication is deferred to downstream evaluation.','Fit/monitor only; no predictive performance conclusions.']})
            print('UPLOAD: '+str(output),flush=True)
if __name__=='__main__':
    try:main()
    except Exception as exc:
        tag=str(exc);print(json.dumps({'status':'STOPPED','stage':STAGE,'exception':type(exc).__name__,'category':tag if tag.replace('_','').isalnum() and tag.isupper() else 'LOCAL_CHECK_FAILED','frames':[{'file':Path(f.filename).name,'function':f.name,'line':f.lineno} for f in traceback.extract_tb(exc.__traceback__)[-5:]]}),file=sys.stderr,flush=True);sys.exit(1)
