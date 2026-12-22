#!/usr/bin/env python3
"""Arm A frozen outer evaluation; no fitting, historical data, or training."""
from __future__ import annotations
import argparse, copy, hashlib, importlib.util, json, sys, traceback, shutil, zipfile, os, math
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

CAL_AGG='5846b2ccd28367adf9b286809ad1e15fb858160b9a8e48a1c42fc2e9fd4d3499'
CAL_WRAPPER='4533ee5824034bf958e2a6208d7529af715f33c405f34e26761a63981390b577'
OUTER_SOURCE='91ba9f21ae6ce042647119d870008b695f8028784fc9549cc37009233a94ca0b'
METRIC_SOURCE='8f7192ed31a46a96c808db5c70c845de9aeaaa9189f9e5dbe4614867f4a452f3'

def calibration_grid(ca,fa,fr,ar,er):
    need(ca['status']=='COMPLETE' and ca['aggregate_only'] is True and ca['completed_contexts']==9 and ca['completed_calibration_fits']==81 and ca['logical_calibration_stays']==7065,'CALIBRATION_GATE')
    for k in ('training','raw_scan','outer_evaluation','historical_holdout_access'):need(ca[k] is False,'CALIBRATION_SCOPE')
    for k in ('alignment_aggregate_sha256','ehr_aggregate_sha256','materialization_sha256','schedule_sha256','source_inventory_sha256','environment'):need(ca[k]==fa[k],'CALIBRATION_UPSTREAM')
    need(ca['fusion_aggregate_sha256']==FUSION_AGG and ca['runner_sha256']==CAL_WRAPPER and ca['original_calibration_source_sha256']==CAL_SOURCE,'CALIBRATION_SOURCE')
    d={(r['fold'],r['seed']):r for r in ca['runs']};need(len(ca['runs'])==len(d)==9 and set(d)==set(fr)==set(ar)==set(er),'CALIBRATION_GRID')
    for key,r in d.items():
        t=fr[key];ck={'ehr':er[key]['best_sha256'],'cxr':ar[key]['cxr_checkpoint_sha256'],**{n:v['best_sha256'] for n,v in t['models'].items()}}
        need(set(ck)==set(r['models'])==set(ca['models']) and r['role_counts']['stays']==785,'CALIBRATION_MODELS')
        for n,v in r['models'].items():need(v['raw_checkpoint_sha256']==ck[n] and v['slope']>0 and math.isfinite(v['slope']) and math.isfinite(v['intercept']),'CALIBRATION_CHECKPOINT')
    return d

def role_metadata(g,root,ref,f):
    sql='SELECT ordinal,stay_id,subject_id,label,cxr_elapsed_num,cxr_elapsed_den,anchor_valid,role FROM tensors ORDER BY ordinal'
    with closing(g.open_db(root/f'fold{f}'/'tensors.sqlite3')) as c,closing(g.open_db(ref/f'fold{f}'/'tensors.sqlite3')) as o:
        rows=c.execute(sql).fetchall();need(rows==o.execute(sql).fetchall() and len(rows)==4908,'FULL_ROLE_IDENTITY')
    need(len({r[1] for r in rows})==4908 and set(r[7] for r in rows)=={'fit','monitor','calibration','outer_evaluation'},'ROLE_GRID')
    subjects={}
    for r in rows:subjects.setdefault(r[2],set()).add(r[7])
    need(all(len(v)==1 for v in subjects.values()),'PATIENT_ROLE_OVERLAP')
    return rows

def role_counts(rows):
    return dict(stays=len(rows),subjects=len({r[2] for r in rows}),deaths=sum(r[3] for r in rows),invalid_anchors=sum(1-r[6] for r in rows))

def check_bundle(b,row,bind,expected,orig,verify):
    verify(b,label='arm_a_calibration_bundle');need(b['binding']==bind and b['cxr_entropy_max_abs_error']==row['cxr_entropy_max_abs_error'],'BUNDLE_BINDING');records=b['calibrators'];need(set(records)==set(row['models']),'BUNDLE_MODELS')
    for n,v in records.items():
        verify(v,label='arm_a_calibrator');q=row['models'][n];m=v['metadata'];cc=row['role_counts']
        need(all(v[k]==q[k] for k in ('slope','intercept','seal_sha256')) and v['slope']>0 and np.isfinite([v['slope'],v['intercept']]).all() and v['optimization']['converged'],'CALIBRATOR_PARAMS')
        need(v['calibrator_version']=='p5-positive-affine-platt-v1' and v['method']=='positive_slope_affine_platt','CALIBRATOR_METHOD')
        want={'raw_checkpoint_sha256':q['raw_checkpoint_sha256'],'calibration_subject_hash':expected,'record_count':cc['stays'],'subject_count':cc['subjects'],'fit_role':'calibration','configuration_sha256':FUSION_AGG,'code_sha256':CAL_WRAPPER,'role_manifest_sha256':orig['original_role_manifest_sha256'],'split_fingerprint':orig['corrected_split_fingerprint'],'sample_weighting':'equal_total_weight_per_subject','outer_evaluation_accessed':False,'historical_validation_accessed':False,'historical_test_accessed':False}
        need(all(m.get(k)==val for k,val in want.items()),'CALIBRATOR_METADATA')
    return records

def replay_provenance_source(dl,repo,out):
    # Preserve the original replay provenance pin; it is not the statistics module.
    name='TRCG_PHASE2_TASK1_REPLAY_PREFLIGHT_V1.py';h='1baadf838e58fe9a5ac586c384b11a94486f748240397f7641b6e715729e5c54'
    for root in (dl,repo):
        for p in root.rglob(name):
            if p.is_file() and not p.is_symlink() and sha(p)==h:return p,h
    for pattern in ('TRCG_ULTRA_CONTEXT_TRANSFER_EVIDENCE_2026-12-07.zip','*P10*MASTER*.zip'):
        for p in dl.rglob(pattern):
            if p.is_symlink():continue
            with zipfile.ZipFile(p) as z:
                for i in z.infolist():
                    if i.filename.replace('\\','/').split('/')[-1]==name and i.file_size<2000000:
                        b=z.read(i)
                        if hashlib.sha256(b).hexdigest()==h:
                            dest=out/name
                            if not dest.exists():
                                with dest.open('xb') as f:f.write(b)
                            return pin(dest,h),h
    raise RuntimeError('MISSING_PINNED_REPLAY_PROVENANCE_SOURCE')

def metric_api(repo):
    # The original P4E5D verified_inputs loads TASK4 statistics, whose metric_values
    # delegates to this exact P4 function (int64 labels, float64 probabilities).
    path=pin(repo/'p4/evaluation_statistics.py',METRIC_SOURCE)
    module=load('_arm_a_original_metric',path,METRIC_SOURCE)
    need(callable(getattr(module,'metric_values',None)),'MISSING_METRIC_API')
    need(tuple(module.METRICS)==('auroc','auprc','brier','log_loss'),'METRIC_INVENTORY')
    def metric(y,p):
        m=module.metric_values(np.asarray(y,dtype=np.int64),np.asarray(p,dtype=np.float64))
        return {k:float(m[k]) for k in module.METRICS}
    return path,metric

def check_payload(payload,rows,models):
    keys={'stay_id','subject_id','label','anchor_valid'}|{f'{s}__{m}' for s in ('raw','calibrated') for m in models}
    need(set(payload)==keys,'PREDICTION_FIELDS')
    n=len(rows);need(all(v.shape==(n,) for v in payload.values()),'PREDICTION_SHAPE');need(np.isin(payload['label'],[0,1]).all() and np.isin(payload['anchor_valid'],[0,1]).all(),'PREDICTION_BINARY')
    need(list(zip(payload['stay_id'].astype(str),payload['subject_id'].astype(str),payload['label'].astype(int),payload['anchor_valid'].astype(int)))==[(str(r[1]),str(r[2]),r[3],r[6]) for r in rows],'PREDICTION_IDENTITY')
    for k in keys-{'stay_id','subject_id','label','anchor_valid'}:
        v=payload[k];need(np.isfinite(v).all() and ((v>=0)&(v<=1)).all(),'PROBABILITY_RANGE')
    for s in ('raw','calibrated'):need(np.array_equal(payload[f'{s}__late_fusion'],(payload[f'{s}__ehr']+payload[f'{s}__cxr'])/2),'LATE_FUSION')

def main():
    global STAGE
    p=argparse.ArgumentParser(allow_abbrev=False);p.add_argument('--repo',required=True,type=Path);p.add_argument('--downloads',required=True,type=Path);p.add_argument('--mode',required=True,choices=('preflight','run'));p.add_argument('--approve-arm-a-outer-only',action='store_true');a=p.parse_args();need(a.approve_arm_a_outer_only==(a.mode=='run'),'EXECUTION_SCOPE')
    repo=a.repo.resolve(strict=True);dl=a.downloads.resolve(strict=True);results=dl/'TRCG_Phase3_Results';pkg=dl/'TRCG_P11E_ARM_A_EHR_TRAINING_V11';fpkg=dl/'TRCG_P11E_ARM_A_FUSION_V1';cpkg=dl/'TRCG_P11E_ARM_A_CALIBRATION_V1';device=torch.device('cuda:0');need(torch.cuda.is_available(),'CUDA_REQUIRED')
    STAGE='source_and_aggregate_pins';fw=load('_arm_a_fusion_wrapper',fpkg/'train_arm_a_fusion.py',FUSION_WRAPPER);al=load('_arm_a_alignment',dl/'TRCG_P11E_ARM_A_ALIGNMENT_V1.py',fw.ALIGNMENT_RUNNER);fu=load('_arm_a_original_fusion',fpkg/'TRCG_P4E6_FUSION_RUNNER_V1.py',fw.FUSION_SOURCE);cal=load('_arm_a_original_calibration',cpkg/'TRCG_P4E7A_CALIBRATION_RUNNER_V1.py',CAL_SOURCE);e=al.load(pkg/'train_arm_a_ehr.py')
    fpath=pin(results/'p11e_arm_a_fusion_aggregate_v1.json',FUSION_AGG);fa=read(fpath);apath=pin(results/'p11e_arm_a_alignment_aggregate_v1.json',fw.ALIGNMENT);aa=read(apath);epath=pin(results/'p11e_arm_a_ehr_training_aggregate_v1.json',al.EHR_AGG);ea=read(epath);fr,ar,er=verify_grid(fw,fa,aa,ea)
    state=e.inputs(SimpleNamespace(repo=repo,source=pkg/'source',results=results));repo,results,pins,_,s1,core,j,g,api,material,runs,orig,root,ref=state
    need(fw.canon({str(k.relative_to(repo)).replace('\\','/'):v for k,v in pins.items() if k.is_relative_to(repo)})==fa['source_inventory_sha256'],'SOURCE_INVENTORY')
    pins.update({fpath:FUSION_AGG,apath:fw.ALIGNMENT,epath:al.EHR_AGG,fpkg/'train_arm_a_fusion.py':FUSION_WRAPPER,fpkg/'TRCG_P4E6_FUSION_RUNNER_V1.py':fw.FUSION_SOURCE,dl/'TRCG_P11E_ARM_A_ALIGNMENT_V1.py':fw.ALIGNMENT_RUNNER,pkg/'train_arm_a_ehr.py':al.EHR_RUNNER,cpkg/'TRCG_P4E7A_CALIBRATION_RUNNER_V1.py':CAL_SOURCE,results/'p11e_arm_a_ehr_preflight_v1.json':ea['preflight_sha256']});e.seal(pins)
    need(s1.environment(device)==fa['environment'],'UPSTREAM_ENVIRONMENT');fapi=fu.import_fusion_api()
    from p5.hashing import ordered_string_hash,seal_record,verify_record_seal
    from p5.production_context import production_run_root
    from src.models.trcg_encoders import CXRMortality
    cr,rr=[al.proof(n,dl,repo) for n in al.PROOFS];need(aa['cxr_proof_sha256']==al.PROOFS and cr['status']==rr['status']=='PASS' and rr['controls_pass'] is True and rr['control_joint_exact_rows']==81 and rr['outer_joint_exact_rows']==8832,'CXR_PROOF');cm,rm=fw.index(cr['runs']),fw.index(rr['runs'])
    work=repo/'phase3_p11e_arm_a_v1';out=s1.ensure_dir(work/'private_outer_evaluation_v1');need(shutil.disk_usage(out).free>=1<<30,'DISK_SPACE');j.os=fw.JournalOS()
    STAGE='calibration_aggregate_and_metric_source';outer=load('_arm_a_original_outer',HERE/'TRCG_P4E7B_OUTER_EVALUATION_V1.py',OUTER_SOURCE);cap=pin(results/'p11e_arm_a_calibration_aggregate_v1.json',CAL_AGG);ca=read(cap);caidx=calibration_grid(ca,fa,fr,ar,er)
    pins.update({cap:CAL_AGG,cpkg/'calibrate_arm_a.py':CAL_WRAPPER,HERE/'TRCG_P4E7B_OUTER_EVALUATION_V1.py':OUTER_SOURCE});e.seal(pins)
    base={k:ca[k] for k in ('scope','fusion_aggregate_sha256','alignment_aggregate_sha256','ehr_aggregate_sha256','materialization_sha256','source_inventory_sha256','schedule_sha256','runner_sha256','original_calibration_source_sha256','environment','models')}
    pre=results/'p11e_arm_a_outer_preflight_v1.json';output=results/'p11e_arm_a_outer_evaluation_aggregate_v1.json';completed=[];private=[];bundles={};metadata={}
    runbase={'scope':'arm_a_development_outer_evaluation_only','calibration_aggregate_sha256':CAL_AGG,'fusion_aggregate_sha256':FUSION_AGG,'materialization_sha256':ca['materialization_sha256'],'runner_sha256':sha(__file__),'original_outer_source_sha256':OUTER_SOURCE,'environment':fa['environment']}
    with s1.writer_lock(out):
        rp,rh=replay_provenance_source(dl,repo,out);pins[rp]=rh;runbase['replay_provenance_source_sha256']=rh
        mp,metric=metric_api(repo);pins[mp]=METRIC_SOURCE;runbase['metric_source_sha256']=METRIC_SOURCE
        print('P11E_ARM_A_METRIC_SOURCE_PASS',flush=True)
        # Check all sealed calibration bundles before decoding ANY authentic outer tensor.
        for f in e.FOLDS:
            rows=role_metadata(g,root,ref,f);metadata[f]=rows;crows=[r for r in rows if r[7]=='calibration'];orows=[r for r in rows if r[7]=='outer_evaluation'];cc=role_counts(crows)
            for s in e.SEEDS:
                q=caidx[f,s];tr=orig[f,s];r=ar[f,s];need(cc==q['role_counts']==tr['roles']['calibration'] and role_counts(orows)==tr['roles']['outer_evaluation'],'ROLE_COUNTS')
                ck={n:v['raw_checkpoint_sha256'] for n,v in q['models'].items()};bind={**base,'fold':f,'seed':s,'role_counts':cc,'tensor_database_sha256':runs[f]['database_sha256'],'calibration_cxr_sha256':cm[f,s]['roles']['calibration']['cxr_representation_sha256'],'checkpoint_sha256':ck,'alignment_best_sha256':r['best_sha256']}
                path=work/'private_calibration_v1'/f'fold{f}'/f'seed{s}'/'calibrators.json';pin(path,q['bundle_sha256']);pins[path]=q['bundle_sha256'];bundles[f,s]=check_bundle(read(path),q,bind,ordered_string_hash([r[2] for r in crows]),tr,verify_record_seal)
                # The original calibration fit seals the ordered subject hash.
        e.seal(pins)
        if a.mode=='preflight':
            STAGE='synthetic_outer';threads=torch.get_num_threads()
            try:checks=outer.synthetic(api,core,g,fu,fapi,device,metric)
            finally:torch.set_num_threads(threads)
            need(checks==outer.CHECKS,'SYNTHETIC_CHECKS')
        else:
            pr=read(pre);need(pr['status']=='PASS' and all(pr.get(k)==v for k,v in runbase.items()) and pr['checks']==outer.CHECKS,'PREFLIGHT_GATE');pins[pre]=sha(pre)
        for f in e.FOLDS:
            _,vocab,counts=e.fold_data(f,state,False);rows=[r for r in metadata[f] if r[7]=='outer_evaluation'];cc=role_counts(rows);ids=[(r[1],r[2],r[3]) for r in rows]
            ds=None
            if a.mode=='run':
                with closing(g.open_db(root/f'fold{f}'/'tensors.sqlite3')) as db:ds=outer.OuterDataset(db,'outer_evaluation',ids,g.unpack_tensor)
            for s in e.SEEDS:
                STAGE=f'outer_f{f}_s{s}';r=ar[f,s];q=er[f,s];t=fr[f,s];tr=orig[f,s];cr0=cm[f,s];rr0=rm[f,s];need(r['roles']==counts,'FIT_MONITOR_BINDING');e.seal(pins)
                eroot=work/'private_ehr_training_v1'/f'fold{f}'/f'seed{s}'/'ehr';alroot=work/'private_alignment_v1'/f'fold{f}'/f'seed{s}'
                ehr=al.ehr_best(e,s1,api,vocab,device,eroot,q,ea,runs[f],orig,counts);alignment=fw.completed_alignment(s1,api,device,alroot/'alignment',fw.alignment_contract(aa,r,counts),r)
                original=production_run_root(outer_fold=f,seed=s);need(original.is_relative_to(repo/'p5/generated') and cr0['cxr_checkpoint_sha256']==rr0['cxr_checkpoint_sha256']==r['cxr_checkpoint_sha256'],'CXR_LINEAGE')
                cq=cr0['roles']['outer_evaluation'];rq=rr0['roles']['outer_evaluation'];need(not cq['explicit_p4_checkpoint_binding'] and rq['mode']=='full' and rq['rows']==rq['joint_exact_rows']==cc['stays'] and rq['max_embedding_abs_error']==rq['max_entropy_abs_error']==0 and rq['reference_representation_sha256']==cq['cxr_representation_sha256'],'CXR_OUTER_REPLAY')
                cp=original/'context/b2/cxr_encoder';vp=original/'representations/outer_evaluation.npz';localpins={cp/'best.pt':cr0['cxr_checkpoint_sha256'],cp/'complete.json':cr0['cxr_checkpoint_completion_sha256'],cp/'p5.complete.json':cr0['cxr_checkpoint_wrapper_sha256'],vp:cq['cxr_representation_sha256'],vp.with_suffix('.complete.json'):cq['cxr_completion_sha256'],eroot/'best.pt':q['best_sha256'],alroot/'alignment'/'best.pt':r['best_sha256']};e.seal(localpins)
                cxr=CXRMortality(None);payload=torch.load(cp/'best.pt',map_location='cpu',weights_only=True);cxr.load_state_dict(payload['model'],strict=True);del payload;cxr.requires_grad_(False).eval()
                dep={'ehr_head_state':s1.state_cpu(ehr.head),'cxr_head_state':s1.state_cpu(cxr.head),'alignment_state':s1.state_cpu(alignment),'ehr_head':copy.deepcopy(ehr.head).cpu(),'alignment':copy.deepcopy(alignment).cpu(),'clinical_dim':10,'quality_dim':10}
                bind={**runbase,'fold':f,'seed':s,'role_counts':cc,'bundle_sha256':caidx[f,s]['bundle_sha256'],'tensor_database_sha256':runs[f]['database_sha256'],'cxr_representation_sha256':cq['cxr_representation_sha256']};dest=out/f'fold{f}_seed{s}.npz';marker=dest.with_suffix('.json');arr=None;logits={}
                if a.mode=='run' and not marker.exists():
                    need(not dest.exists() and not dest.with_name(dest.name+'.partial').exists(),'PRIVATE_OUTPUT_REVIEW')
                    with np.load(vp,allow_pickle=False) as z:vis=j.cxr_fields(z,ids)
                    arr=al.build_rep(outer,api,ehr,ds,vis,device,f'fold={f} seed={s} role=outer_evaluation');al.check_rep(arr,ds,vis);fu.verify_arrays(arr);logits['ehr']=outer.ehr_logits(api,ehr,ds);logits['cxr'],err=outer.cxr_logits(cxr.head,arr)
                for n in fw.MODELS:
                    model=fu.build_model(fapi,n,s,dep,torch.device('cpu'));h=t['models'][n];req={'runner_sha256':FUSION_WRAPPER,'fold':f,'seed':s,'model':n,'recipe':fa['recipes'][n],'ehr_best_sha256':q['best_sha256'],'alignment_best_sha256':r['best_sha256'],'cxr_checkpoint_sha256':r['cxr_checkpoint_sha256'],'representation_sha256':r['representation_sha256'],'roles':['fit','monitor'],'role_counts':counts};cal.load_best(s1,work/'private_fusion_v1'/f'fold{f}'/f'seed{s}'/n,h,model,req,localpins)
                    if arr is not None:logits[n]=outer.fusion_logits(model,fu.features(fapi,n,arr))
                    del model
                e.seal(localpins)
                if arr is not None:
                    raw,scaled=outer.probabilities(logits,bundles[f,s]);payload={k:arr[k] for k in ('stay_id','subject_id','label','anchor_valid')}
                    for scale,values in [('raw',raw),('calibrated',scaled)]:
                        for n,v in values.items():payload[f'{scale}__{n}']=v
                    check_payload(payload,rows,outer.ALL_MODELS);h=outer.save_private(dest,payload);e.write_once(marker,seal_record({'binding':bind,'payload_sha256':h,'cxr_entropy_max_abs_error':err}))
                if a.mode=='run':
                    b=read(marker);verify_record_seal(b,label='arm_a_outer_payload');need(b['binding']==bind and 0<=b['cxr_entropy_max_abs_error']<=5e-5,'PREDICTION_BINDING');pin(dest,b['payload_sha256']);pins[dest]=b['payload_sha256'];pins[marker]=sha(marker)
                    with np.load(dest,allow_pickle=False) as z:payload={k:z[k] for k in z.files}
                    check_payload(payload,rows,outer.ALL_MODELS);private.append((f,s,payload));completed.append({'fold':f,'seed':s,**cc,'prediction_payload_sha256':b['payload_sha256'],'bundle_sha256':caidx[f,s]['bundle_sha256'],'cxr_entropy_max_abs_error':b['cxr_entropy_max_abs_error']})
                print(f'P11E_ARM_A_OUTER_{"BIND_PASS" if a.mode=="preflight" else "COMPLETE"} fold={f} seed={s}',flush=True);del ehr,alignment,cxr,dep,arr,logits;torch.cuda.empty_cache()
            del ds
        e.seal(pins)
        if a.mode=='preflight':e.write_once(pre,{**runbase,'status':'PASS','aggregate_only':True,'checks':checks,'checked_contexts':9});print('P11E_ARM_A_OUTER_PREFLIGHT_PASS',flush=True)
        else:
            pooled,pop,metrics,perfold,perrun=outer.combine(private,metric,{'stays':2944,'subjects':2648,'deaths':442,'invalid_anchors':40});p=out/'pooled_seed_mean.npz'
            if p.exists():
                with np.load(p,allow_pickle=False) as z:need(set(z.files)==set(pooled) and all(np.array_equal(z[k],v) for k,v in pooled.items()),'POOLED_REUSE')
                h=sha(p)
            else:h=outer.save_private(p,pooled)
            e.seal(pins);e.write_once(output,{**runbase,'status':'COMPLETE','aggregate_only':True,'completed_contexts':9,'completed_model_contexts':90,'logical_outer_stays':8832,'population':pop,'runs':completed,'pooled':metrics,'per_fold':perfold,'per_run':perrun,'pooled_prediction_sha256':h,'training':False,'calibration_refit':False,'historical_holdout_access':False,'raw_scan':False,'limitations':['Retrospective development outer evaluation, not independent historical holdout.','No bootstrap or paired comparison in this stage.','Seed mean within fold then pooled disjoint folds; late fusion mean of separate probabilities.']});print('UPLOAD: '+str(output),flush=True)
if __name__=='__main__':
    try:main()
    except Exception as exc:
        tag=str(exc);print(json.dumps({'status':'STOPPED','stage':STAGE,'exception':type(exc).__name__,'attribute':exc.name if isinstance(exc,AttributeError) and exc.name in {'metric_values','synthetic','CHECKS','verify_arrays','features','build_model','cxr_fields','OuterDataset','representations','ehr_logits','fusion_logits','cxr_logits'} else None,'category':tag if isinstance(exc,RuntimeError) and tag.replace('_','').isalnum() and tag.isupper() else 'LOCAL_CHECK_FAILED','frames':[{'file':Path(f.filename).name,'function':f.name,'line':f.lineno} for f in traceback.extract_tb(exc.__traceback__)[-6:]]}),file=sys.stderr,flush=True);sys.exit(1)
