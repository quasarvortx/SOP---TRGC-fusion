#!/usr/bin/env python3
"""Arm A calibration only. Original inference and Platt fit; no outer tensor decoding, training or raw scans."""
from __future__ import annotations
import argparse, copy, hashlib, importlib.util, json, sys, traceback, shutil
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
FUSION_AGG='d86442a0b045208e491e507b5a4fba959c0e1ad44cf57178f4446f9e236dfb36'
FUSION_WRAPPER='904af600749bb8850ac3b466be805d0ff9198cef6efb4a308031ebc6ccf5e2b1'
CAL_SOURCE='9c34f80020a99363eeab85db0d487ae7a6c1edbacb8f0fc226bcf3d6eb5a38ef'
STAGE='setup'
def need(x,tag):
    if not x: raise RuntimeError(tag)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def pin(p,h):
    p=Path(p);need(p.is_file() and not p.is_symlink() and p.resolve()==p.absolute() and sha(p)==h,'PIN_MISMATCH');return p
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def load(name,p,h):
    pin(p,h);s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
def verify_grid(fw,fa,aa,ea):
    ar,er=fw.verify_aggregate(aa,ea);fr=fw.index(fa['runs'])
    need(fa['status']=='COMPLETE' and fa['aggregate_only'] is True and fa['completed_contexts']==9 and fa['completed_training_stages']==63 and fa['runner_sha256']==FUSION_WRAPPER,'FUSION_GATE')
    for k in ('same_subject_masking','raw_scan','ehr_retraining','cxr_training','alignment_training','calibration','outer_evaluation','historical_holdout_access'):need(fa[k] is False,'FUSION_SCOPE')
    for k in ('ehr_aggregate_sha256','materialization_sha256','schedule_sha256','source_inventory_sha256','environment'):need(fa[k]==aa[k],'FUSION_UPSTREAM')
    need(fa['alignment_aggregate_sha256']==fw.ALIGNMENT and fa['original_fusion_source_sha256']==fw.FUSION_SOURCE and tuple(fa['models'])==fw.MODELS,'FUSION_SOURCE')
    for key,r in fr.items():
        q=ar[key];need(r['alignment_best_sha256']==q['best_sha256'] and all(r[k]==q[k] for k in ('ehr_best_sha256','cxr_checkpoint_sha256','representation_sha256','roles')),'FUSION_LINEAGE')
        need(set(r['models'])==set(fw.MODELS),'FUSION_MODELS')
        for m in r['models'].values():need(1<=m['best_epoch']<=m['epochs_completed']<=30 and (m['epochs_completed']==30 or m['epochs_completed']-m['best_epoch']==6),'FUSION_EPOCHS')
    return fr,ar,er

def calibration_role(g,cal,f,state):
    _,_,_,_,_,_,_,_,_,_,runs,orig,root,ref=state
    role='calibration';sql='SELECT ordinal,stay_id,subject_id,label,cxr_elapsed_num,cxr_elapsed_den,anchor_valid,role FROM tensors ORDER BY ordinal'
    with closing(g.open_db(root/f'fold{f}'/'tensors.sqlite3')) as c,closing(g.open_db(ref/f'fold{f}'/'tensors.sqlite3')) as o:
        rows=o.execute(sql).fetchall();need(rows==c.execute(sql).fetchall() and len(rows)==4908,'FULL_ROLE_IDENTITY')
        need(set(r[7] for r in rows)=={'fit','monitor','calibration','outer_evaluation'} and len({r[1] for r in rows})==4908,'ROLE_GRID')
        sr={}
        for r in rows:sr.setdefault(r[2],set()).add(r[7])
        need(all(len(x)==1 for x in sr.values()),'PATIENT_ROLE_OVERLAP')
        select=[r for r in rows if r[7]==role];ids=[(r[1],r[2],r[3]) for r in select];forbidden={str(r[2]) for r in rows if r[7]!=role}
        ds=cal.CalibrationDataset(c,role,ids,g.unpack_tensor)
    counts=dict(stays=len(ds),subjects=len(ds.subjects),deaths=int(ds.labels.sum()),invalid_anchors=sum(x[-1] is None for x in ds.rows))
    need(counts['stays']==runs[f]['roles'][role]==785 and all(counts==orig[f,s]['roles'][role] for s in (42,43,44)),'CALIBRATION_COUNTS')
    return ds,forbidden,counts

def main():
    global STAGE
    p=argparse.ArgumentParser(allow_abbrev=False);p.add_argument('--repo',required=True,type=Path);p.add_argument('--downloads',required=True,type=Path);p.add_argument('--mode',required=True,choices=('preflight','run'));a=p.parse_args()
    repo=a.repo.resolve(strict=True);dl=a.downloads.resolve(strict=True);results=dl/'TRCG_Phase3_Results';pkg=dl/'TRCG_P11E_ARM_A_EHR_TRAINING_V11';fpkg=dl/'TRCG_P11E_ARM_A_FUSION_V1';device=torch.device('cuda:0');need(torch.cuda.is_available(),'CUDA_REQUIRED')
    STAGE='source_and_aggregate_pins';fw=load('_arm_a_fusion_wrapper',fpkg/'train_arm_a_fusion.py',FUSION_WRAPPER);al=load('_arm_a_alignment',dl/'TRCG_P11E_ARM_A_ALIGNMENT_V1.py',fw.ALIGNMENT_RUNNER);fu=load('_arm_a_original_fusion',fpkg/'TRCG_P4E6_FUSION_RUNNER_V1.py',fw.FUSION_SOURCE);cal=load('_arm_a_original_calibration',HERE/'TRCG_P4E7A_CALIBRATION_RUNNER_V1.py',CAL_SOURCE);e=al.load(pkg/'train_arm_a_ehr.py')
    fpath=pin(results/'p11e_arm_a_fusion_aggregate_v1.json',FUSION_AGG);fa=read(fpath);apath=pin(results/'p11e_arm_a_alignment_aggregate_v1.json',fw.ALIGNMENT);aa=read(apath);epath=pin(results/'p11e_arm_a_ehr_training_aggregate_v1.json',al.EHR_AGG);ea=read(epath);fr,ar,er=verify_grid(fw,fa,aa,ea)
    state=e.inputs(SimpleNamespace(repo=repo,source=pkg/'source',results=results));repo,results,pins,_,s1,core,j,g,api,material,runs,orig,root,ref=state
    need(fw.canon({str(k.relative_to(repo)).replace('\\','/'):v for k,v in pins.items() if k.is_relative_to(repo)})==fa['source_inventory_sha256'],'SOURCE_INVENTORY')
    pins.update({fpath:FUSION_AGG,apath:fw.ALIGNMENT,epath:al.EHR_AGG,fpkg/'train_arm_a_fusion.py':FUSION_WRAPPER,fpkg/'TRCG_P4E6_FUSION_RUNNER_V1.py':fw.FUSION_SOURCE,dl/'TRCG_P11E_ARM_A_ALIGNMENT_V1.py':fw.ALIGNMENT_RUNNER,pkg/'train_arm_a_ehr.py':al.EHR_RUNNER,HERE/'TRCG_P4E7A_CALIBRATION_RUNNER_V1.py':CAL_SOURCE,results/'p11e_arm_a_ehr_preflight_v1.json':ea['preflight_sha256']});e.seal(pins)
    need(s1.environment(device)==fa['environment'],'UPSTREAM_ENVIRONMENT');fapi=fu.import_fusion_api()
    from p5.calibration import fit_positive_slope_platt
    from p5.hashing import ordered_string_hash,seal_record,verify_record_seal
    from p5.production_context import production_run_root
    from src.models.trcg_encoders import CXRMortality
    cr,rr=[al.proof(n,dl,repo) for n in al.PROOFS];need(aa['cxr_proof_sha256']==al.PROOFS and cr['status']==rr['status']=='PASS' and rr['controls_pass'] is True and rr['control_joint_exact_rows']==81 and rr['outer_joint_exact_rows']==8832,'CXR_PROOF');cm,rm=fw.index(cr['runs']),fw.index(rr['runs'])
    work=repo/'phase3_p11e_arm_a_v1';out=s1.ensure_dir(work/'private_calibration_v1');need(shutil.disk_usage(out).free>=1<<30,'DISK_SPACE');j.os=fw.JournalOS()
    base={'scope':'arm_a_development_calibration_only','fusion_aggregate_sha256':FUSION_AGG,'alignment_aggregate_sha256':fw.ALIGNMENT,'ehr_aggregate_sha256':al.EHR_AGG,'materialization_sha256':fa['materialization_sha256'],'source_inventory_sha256':fa['source_inventory_sha256'],'schedule_sha256':fa['schedule_sha256'],'runner_sha256':sha(__file__),'original_calibration_source_sha256':CAL_SOURCE,'environment':fa['environment'],'models':list(cal.MODELS)}
    pre=results/'p11e_arm_a_calibration_preflight_v1.json';output=results/'p11e_arm_a_calibration_aggregate_v1.json';completed=[]
    with s1.writer_lock(out):
        if a.mode=='preflight':
            STAGE='synthetic_calibration';threads=torch.get_num_threads()
            try:checks=cal.synthetic(api,core,g,fu,fapi,fit_positive_slope_platt,ordered_string_hash,device)
            finally:torch.set_num_threads(threads)
            need(checks=={'calibration_role_guard':True,'invalid_anchor_bypass':True,'frozen_forward':True,'subject_overlap_rejected':True,'positive_platt_fits':9,'cxr_entropy_control':True},'SYNTHETIC_CHECKS')
        else:
            pr=read(pre);need(all(pr.get(k)==v for k,v in base.items()) and pr['status']=='PASS' and pr['checked_contexts']==9 and pr['checks']['positive_platt_fits']==9,'PREFLIGHT_GATE');pins[pre]=sha(pre)
        for f in e.FOLDS:
            STAGE=f'fold_{f}_role_binding';_,vocab,counts=e.fold_data(f,state,False);ds,forbidden,cc=calibration_role(g,cal,f,state);expected=ordered_string_hash([r[1] for r in ds.rows])
            for s in e.SEEDS:
                STAGE=f'calibration_f{f}_s{s}';r=ar[f,s];q=er[f,s];t=fr[f,s];tr=orig[f,s];need(r['roles']==counts,'FIT_MONITOR_BINDING');e.seal(pins)
                eroot=work/'private_ehr_training_v1'/f'fold{f}'/f'seed{s}'/'ehr';alroot=work/'private_alignment_v1'/f'fold{f}'/f'seed{s}'
                ehr=al.ehr_best(e,s1,api,vocab,device,eroot,q,ea,runs[f],orig,counts);alignment=fw.completed_alignment(s1,api,device,alroot/'alignment',fw.alignment_contract(aa,r,counts),r)
                original=production_run_root(outer_fold=f,seed=s);need(original.is_relative_to(repo/'p5/generated') and cm[f,s]['cxr_checkpoint_sha256']==r['cxr_checkpoint_sha256'],'CXR_LINEAGE')
                vis,localpins=al.cxr_inputs(original,cm[f,s],rm[f,s],ds,'calibration',j);localpins.update({eroot/'best.pt':q['best_sha256'],alroot/'alignment'/'best.pt':r['best_sha256']})
                cp=original/'context/b2/cxr_encoder'/'best.pt';pin(cp,r['cxr_checkpoint_sha256']);cxr=CXRMortality(None);payload=torch.load(cp,map_location='cpu',weights_only=True);cxr.load_state_dict(payload['model'],strict=True);del payload;cxr.requires_grad_(False).eval()
                dep={'ehr_head_state':s1.state_cpu(ehr.head),'cxr_head_state':s1.state_cpu(cxr.head),'alignment_state':s1.state_cpu(alignment),'ehr_head':copy.deepcopy(ehr.head).cpu(),'alignment':copy.deepcopy(alignment).cpu(),'clinical_dim':10,'quality_dim':10}
                checkpoint={'ehr':q['best_sha256'],'cxr':r['cxr_checkpoint_sha256'],**{n:t['models'][n]['best_sha256'] for n in fw.MODELS}}
                bind={**base,'fold':f,'seed':s,'role_counts':cc,'tensor_database_sha256':runs[f]['database_sha256'],'calibration_cxr_sha256':cm[f,s]['roles']['calibration']['cxr_representation_sha256'],'checkpoint_sha256':checkpoint,'alignment_best_sha256':r['best_sha256']}
                dest=s1.ensure_dir(out/f'fold{f}'/f'seed{s}')/'calibrators.json';records={};logits={};arr=None
                # Reuse only complete, sealed and exact-bound bundles. Still authenticate all best files.
                if a.mode=='run' and dest.exists():
                    b=read(dest);verify_record_seal(b,label='arm_a_calibration_bundle');need(b['binding']==bind,'BUNDLE_BINDING');records=b['calibrators'];need(set(records)==set(cal.MODELS),'BUNDLE_MODELS')
                    for n,v in records.items():
                        verify_record_seal(v,label='arm_a_calibrator');m=v['metadata'];need(m['raw_checkpoint_sha256']==checkpoint[n] and m['calibration_subject_hash']==expected and m['record_count']==785 and m['fit_role']=='calibration' and m['configuration_sha256']==FUSION_AGG and m['code_sha256']==base['runner_sha256'] and m['role_manifest_sha256']==tr['original_role_manifest_sha256'] and m['split_fingerprint']==tr['corrected_split_fingerprint'] and v['slope']>0 and np.isfinite([v['slope'],v['intercept']]).all() and v['optimization']['converged'],'BUNDLE_CALIBRATOR')
                elif a.mode=='run':
                    arr=al.build_rep(cal,api,ehr,ds,vis,device,f'fold={f} seed={s} role=calibration');al.check_rep(arr,ds,vis);fu.verify_arrays(arr);logits['ehr']=cal.ehr_logits(api,ehr,ds);logits['cxr'],err=cal.cxr_logits(cxr.head,arr)
                for n in fw.MODELS:
                    model=fu.build_model(fapi,n,s,dep,torch.device('cpu'));h=t['models'][n];req={'runner_sha256':FUSION_WRAPPER,'fold':f,'seed':s,'model':n,'recipe':fa['recipes'][n],'ehr_best_sha256':q['best_sha256'],'alignment_best_sha256':r['best_sha256'],'cxr_checkpoint_sha256':r['cxr_checkpoint_sha256'],'representation_sha256':r['representation_sha256'],'roles':['fit','monitor'],'role_counts':counts};cal.load_best(s1,work/'private_fusion_v1'/f'fold{f}'/f'seed{s}'/n,h,model,req,localpins)
                    if arr is not None:logits[n]=cal.fusion_logits(model,fu.features(fapi,n,arr))
                    del model
                if arr is not None:
                    for n in cal.MODELS:records[n]=cal.fit_one(fit_positive_slope_platt,arr,logits[n],expected,forbidden,checkpoint[n],tr['original_role_manifest_sha256'],tr['corrected_split_fingerprint'],FUSION_AGG,base['runner_sha256'])
                    e.seal(localpins);e.write_once(dest,seal_record({'binding':bind,'calibrators':records,'cxr_entropy_max_abs_error':err}))
                e.seal(localpins)
                if a.mode=='run':
                    b=read(dest);verify_record_seal(b,label='arm_a_calibration_bundle');completed.append({'fold':f,'seed':s,'role_counts':cc,'bundle_sha256':sha(dest),'models':{n:{'slope':v['slope'],'intercept':v['intercept'],'seal_sha256':v['seal_sha256'],'raw_checkpoint_sha256':checkpoint[n]} for n,v in records.items()},'cxr_entropy_max_abs_error':b['cxr_entropy_max_abs_error']})
                print(f'P11E_ARM_A_CALIBRATION_{"BIND_PASS" if a.mode=="preflight" else "COMPLETE"} fold={f} seed={s}',flush=True);del ehr,alignment,cxr,dep,vis,arr,logits;torch.cuda.empty_cache()
            del ds
        e.seal(pins)
        if a.mode=='preflight':e.write_once(pre,{**base,'status':'PASS','aggregate_only':True,'checked_contexts':9,'checks':checks,'calibration_fit':False});print('P11E_ARM_A_CALIBRATION_PREFLIGHT_PASS',flush=True)
        else:
            need(len(completed)==9 and sum(len(r['models']) for r in completed)==81,'CALIBRATOR_GRID');e.write_once(output,{**base,'status':'COMPLETE','aggregate_only':True,'completed_contexts':9,'completed_calibration_fits':81,'logical_calibration_stays':7065,'runs':completed,'training':False,'raw_scan':False,'outer_evaluation':False,'historical_holdout_access':False,'limitations':['Development calibration only; no outer metrics.','Role identity authenticated against pinned reference tensor databases; outer role metadata only, no outer tensor decoding.','Original CXR cache reused.','Late fusion has no independent calibrator.']});print('UPLOAD: '+str(output),flush=True)
if __name__=='__main__':
    try:main()
    except Exception as exc:
        tag=str(exc);print(json.dumps({'status':'STOPPED','stage':STAGE,'exception':type(exc).__name__,'category':tag if isinstance(exc,RuntimeError) and tag.replace('_','').isalnum() and tag.isupper() else 'LOCAL_CHECK_FAILED','frames':[{'file':Path(f.filename).name,'function':f.name,'line':f.lineno} for f in traceback.extract_tb(exc.__traceback__)[-6:]]}),file=sys.stderr,flush=True);sys.exit(1)
