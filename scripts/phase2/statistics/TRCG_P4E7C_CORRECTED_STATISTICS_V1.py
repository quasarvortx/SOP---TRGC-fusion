#!/usr/bin/env python3
"""Read-only corrected P5 statistics, aggregate output only.
No predictive fitting, forward passes, raw scans or historical holdout access.
Reuse exact pinned prior Task4 statistic functions and two hypothesis families.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, math, sys, traceback
from pathlib import Path
import numpy as np

PINS={
 'task1_p4e7b_outer_evaluation_v1.json':'5025a979a6311e65dc03f1a8e734ab9ed979f5b542009135693cea26ed9ba1b9',
 'task1_p4e7b_windows_verification_v1.json':'d875a3328305a489974abbcbf15ea89e16cb4886d590b261254a78efe94ddf5a',
 'task1_p4e7a_windows_verification_v1.json':'f068c50f834edc9d9b6020abc90df4b6c1bd0caf993f8ecd4520e7ea7bfe4d60',
 'task1_p4e7a_calibration_v1.json':'503db619cb27b17b453c841c99588143ace6d037fb24c8b2291849f8003b3084',
 'TRCG_P4E7B_OUTER_EVALUATION_V1.py':'91ba9f21ae6ce042647119d870008b695f8028784fc9549cc37009233a94ca0b',
 'TRCG_P4E7A_CALIBRATION_RUNNER_V1.py':'9c34f80020a99363eeab85db0d487ae7a6c1edbacb8f0fc226bcf3d6eb5a38ef',
 'TRCG_P4E5_TRAINING_SCHEDULE_PENDING_V3.json':'95be5423dc63e2472ae3fe36c3c2795574688844dad230a4628428ecda70f9be',
 'TRCG_PHASE2_TASK4_STATISTICS_CALIBRATION_V1.py':'9d8e7d86620ca982e91662a9929e045e38fd9b121198223dc0e9156bf38fee5f',
}
METRIC_PIN='8f7192ed31a46a96c808db5c70c845de9aeaaa9189f9e5dbe4614867f4a452f3'
MODELS=('ehr','frozen_mlp','safe_trcg','p4_null_w','p4_a_w','p5_null_u','cxr','late_fusion','attention','medfuse_style')
SCALES=('raw','calibrated'); METRICS=('auroc','auprc','brier','log_loss'); GRID={(f,s) for f in (2,3,4) for s in (42,43,44)}
PAIRS1=(('safe_trcg','ehr'),('safe_trcg','frozen_mlp'),('safe_trcg','p4_a_w'),('safe_trcg','p4_null_w'),('p4_a_w','p4_null_w'),('p5_null_u','p4_null_w'))
PAIRS2=tuple(('safe_trcg',m) for m in ('cxr','late_fusion','attention','medfuse_style'))
POP={'stays':2944,'subjects':2648,'deaths':442,'invalid_anchors':40}
STAGE='setup'

def need(ok,tag):
    if not ok: raise ValueError(tag)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def pin(p,h):need(Path(p).is_file() and not Path(p).is_symlink() and sha(p)==h,'file_pin')
def canonical(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def load_module(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def protocol():return {'classification':'exploratory_internal_outer_replication_after_results_seen','model_pairs_original':[list(x) for x in PAIRS1],'model_pairs_extension':[list(x) for x in PAIRS2],'metrics':list(METRICS),'bootstrap_replicates':1999,'bootstrap_seed':20261204,'calibration_bootstrap_replicates':499,'calibration_bootstrap_seed':20261205,'primary_display':'calibrated','raw':'descriptive_only','multiplicity':'Holm separate original 24 and extension 16; joint 40 sensitivity also reported','calibration_diagnostic_clip':1e-6,'ece':'10 equal-width bins, stay-weighted, last bin includes 1','bootstrap':'paired within-fold subject clusters, percentile CI and centered approximate null test','no_model_or_predictive_calibrator_fit':True}

def load_npz(path,digest,pooled=False):
    pin(path,digest)
    keys={'stay_id','subject_id','label','anchor_valid'}|{f'{s}__{m}' for s in SCALES for m in MODELS}|({'fold'} if pooled else set())
    with np.load(path,allow_pickle=False) as z:
        need(len(z.files)==len(keys) and set(z.files)==keys,'payload_keys');a={k:z[k] for k in keys}
    pin(path,digest);validate(a,pooled);return a

def validate(a,pooled=False):
    n=len(a['label']);need(n>0 and all(v.ndim==1 and len(v)==n for v in a.values()),'payload_shape')
    for k in ('stay_id','subject_id'):need(a[k].dtype.kind in 'US' and all(str(x).strip() for x in a[k]),'identifier_dtype')
    need(len(set(a['stay_id']))==n and np.isin(a['label'],[0,1]).all() and len(np.unique(a['label']))==2 and np.isin(a['anchor_valid'],[0,1]).all(),'identity_label_anchor')
    if pooled:need(set(a['fold'])=={2,3,4},'fold_inventory')
    for s in SCALES:
        for m in MODELS:
            v=a[f'{s}__{m}'];need(v.dtype.kind=='f' and np.isfinite(v).all() and ((v>=0)&(v<=1)).all(),'probability_bounds')
        need(np.allclose(a[f'{s}__late_fusion'],(a[f'{s}__ehr']+a[f'{s}__cxr'])/2,rtol=0,atol=1e-7),'late_average')

def metrics(a,old):return {m:{s:old.metric_values(a['label'],a[f'{s}__{m}']) for s in SCALES} for m in MODELS}
def match_metrics(got,expected):
    need(set(got)==set(expected)==set(MODELS),'metric_models')
    for m in MODELS:
        need(set(got[m])==set(expected[m])==set(SCALES),'metric_scales')
        for s in SCALES:
            need(set(got[m][s])==set(expected[m][s])==set(METRICS),'metric_keys')
            for k in METRICS:need(math.isclose(got[m][s][k],expected[m][s][k],rel_tol=1e-7,abs_tol=3e-8),'metric_reproduction')

def pool(items,old):
    need(set(items)==GRID,'context_grid');parts=[];seen=set();stays=set();fold_metrics={};run_metrics={};seed_metrics={}
    for f in (2,3,4):
        rr=[items[f,s] for s in (42,43,44)];ref=rr[0]
        for s,a in zip((42,43,44),rr,strict=True):
            need(all(np.array_equal(a[k],ref[k]) for k in ('stay_id','subject_id','label','anchor_valid')),'seed_identity');run_metrics[f'{f}:{s}']=metrics(a,old)
        sub=set(ref['subject_id']);st=set(ref['stay_id']);need(not seen&sub and not stays&st,'cross_fold_overlap');seen|=sub;stays|=st
        q={k:ref[k] for k in ('stay_id','subject_id','label','anchor_valid')};q['fold']=np.full(len(ref['label']),f,dtype=np.int64)
        for s in SCALES:
            for m in MODELS:
                k=f'{s}__{m}';q[k]=np.mean(np.stack([a[k] for a in rr]),axis=0)
        parts.append(q);fold_metrics[str(f)]=metrics(q,old)
    pooled={k:np.concatenate([q[k] for q in parts]) for k in parts[0]};validate(pooled,True)
    for s in (42,43,44):seed_metrics[str(s)]=metrics({k:np.concatenate([items[f,s][k] for f in (2,3,4)]) for k in items[2,s]},old)
    return pooled,fold_metrics,run_metrics,seed_metrics

def reliability(y,p):
    b=np.minimum((p*10).astype(int),9);rows=[];ece=0.
    for i in range(10):
        q=b==i;n=int(q.sum());mp=float(p[q].mean()) if n else None;obs=float(y[q].mean()) if n else None
        if n:ece+=n/len(y)*abs(mp-obs)
        rows.append({'lower':i/10,'upper':(i+1)/10,'count':n,'mean_prediction':mp,'observed_fraction':obs})
    return {'ece_10_equal_width':float(ece),'bins':rows,'mean_prediction':float(p.mean()),'observed_fraction':float(y.mean())}

def analyze(a,old,fold_metrics,seed_metrics,B=1999,C=499,quiet=False):
    aligned={'labels':a['label'],'subjects':a['subject_id'],'folds':a['fold'],'pred':{s:{m:a[f'{s}__{m}'] for m in MODELS} for s in SCALES}}
    old.MODELS=MODELS;old.COMPARISONS=PAIRS1+PAIRS2
    # Reuse original paired bootstrap implementation; same draws across all comparisons.
    rows=old.centered_bootstrap_family(aligned,n=B,seed=20261204);need(len(rows)==40,'hypothesis_count')
    pkey='centered_bootstrap_p_two_sided_approximate';joint=old.holm_adjust([r[pkey] for r in rows])
    for name,start,end in [('original_24',0,24),('extension_16',24,40)]:
        adj=old.holm_adjust([r[pkey] for r in rows[start:end]])
        for i,r in enumerate(rows[start:end]):r.update(family=name,holm_adjusted_p=float(adj[i]),holm_significant_at_0_05=bool(adj[i]<=.05),joint_40_holm_sensitivity_p=float(joint[start+i]))
    if not quiet:print('P4E7C_PAIRED_BOOTSTRAP_COMPLETE',file=sys.stderr,flush=True)
    cal={s:{} for s in SCALES}
    for s in SCALES:
        for m in MODELS:
            p=aligned['pred'][s][m];d=old.calibration_diagnostic(a['label'],p);d.update(reliability(a['label'],p))
            if s=='calibrated':d.update(old.calibration_bootstrap(aligned,m,replicates=C,seed=20261205))
            cal[s][m]=d
        if not quiet:print(f'P4E7C_CALIBRATION_DIAGNOSTICS_COMPLETE {s}',file=sys.stderr,flush=True)
    var={}
    for name,group in [('fold',fold_metrics),('seed',seed_metrics)]:
        var[name]={m:{s:{k:old._summary([d[m][s][k] for d in group.values()]) for k in METRICS} for s in SCALES} for m in MODELS}
    return rows,cal,var

def synthetic(old):
    rng=np.random.default_rng(1234);items={}
    for f,s in sorted(GRID):
        n=48;y=np.tile([0,0,0,1],12);a={'label':y,'stay_id':np.array([f'{f}-{i}' for i in range(n)]),'subject_id':np.array([f'{f}-{i//2}' for i in range(n)]),'anchor_valid':np.ones(n,dtype=int)}
        a['anchor_valid'][0]=0
        for scale in SCALES:
            for m in MODELS:
                if m!='late_fusion':a[f'{scale}__{m}']=1/(1+np.exp(-(rng.normal(size=n)+.65*y-1)))
            a[f'{scale}__late_fusion']=(a[f'{scale}__ehr']+a[f'{scale}__cxr'])/2
        validate(a);items[f,s]=a
    a,f,r,s=pool(items,old);rows,cal,var=analyze(a,old,f,s,B=29,C=19,quiet=True)
    need(len(rows)==40 and len(cal['calibrated'])==10 and all(0<=r['holm_adjusted_p']<=1 and r['joint_40_holm_sensitivity_p']+1e-12>=r['holm_adjusted_p'] for r in rows),'bootstrap_checks')
    need(all(sum(x['count'] for x in v['bins'])==144 for d in cal.values() for v in d.values()),'ece_bins')
    bad=dict(items);bad[2,43]=dict(bad[2,43]);bad[2,43]['label']=1-bad[2,43]['label']
    try:pool(bad,old)
    except ValueError:pass
    else:raise AssertionError('seed_mismatch_accepted')
    bad=dict(items)
    for s in (42,43,44):bad[3,s]=dict(bad[3,s]);bad[3,s]['subject_id']=bad[2,s]['subject_id'].copy()
    try:pool(bad,old)
    except ValueError:pass
    else:raise AssertionError('cross_fold_overlap_accepted')
    return {'paired_family_40':True,'holm_two_families_and_joint':True,'calibration_diagnostics':True,'ece_bins':True,'seed_mismatch_rejected':True,'cross_fold_overlap_rejected':True}

CHECKS={'paired_family_40':True,'holm_two_families_and_joint':True,'calibration_diagnostics':True,'ece_bins':True,'seed_mismatch_rejected':True,'cross_fold_overlap_rejected':True}

def main():
    global STAGE
    p=argparse.ArgumentParser(allow_abbrev=False);g=p.add_mutually_exclusive_group(required=True);g.add_argument('--self-test',action='store_true');g.add_argument('--execute-statistics',action='store_true');p.add_argument('--repo',required=True);p.add_argument('--inputs',required=True);p.add_argument('--verification');p.add_argument('--authorization');p.add_argument('--approve-local-statistics',action='store_true');a=p.parse_args()
    repo=Path(a.repo).resolve(strict=True);inputs=Path(a.inputs).resolve(strict=True);pins={inputs/k:v for k,v in PINS.items()};pins[repo/'p4/evaluation_statistics.py']=METRIC_PIN
    for q,h in pins.items():pin(q,h)
    sys.path.insert(0,str(repo));old=load_module(inputs/'TRCG_PHASE2_TASK4_STATISTICS_CALIBRATION_V1.py','_p4e7c_old');old.verify_protected(repo)
    import p4.evaluation_statistics as ms
    need(Path(ms.__file__).resolve()==(repo/'p4/evaluation_statistics.py').resolve(),'metric_import')
    source=sha(__file__);protocol_hash=canonical(protocol());base={'source_sha256':source,'outer_evaluation_sha256':PINS['task1_p4e7b_outer_evaluation_v1.json'],'protocol_sha256':protocol_hash,'original_p5_protected_pins_verified':True}
    if a.self_test:
        need(not a.approve_local_statistics and not a.verification and not a.authorization,'synthetic_scope');STAGE='synthetic';checks=synthetic(old);need(checks==CHECKS,'synthetic_checks');result={**base,'artifact_type':'TRCG_P4E7C_WINDOWS_VERIFICATION_V1','status':'PASS','checks':checks,'no_clinical_payload_access':True}
    else:
        need(a.approve_local_statistics and a.verification and a.authorization,'authorization_gate');v=read(a.verification);auth=read(a.authorization);vh=sha(a.verification);ah=sha(a.authorization)
        need(v=={**base,'artifact_type':'TRCG_P4E7C_WINDOWS_VERIFICATION_V1','status':'PASS','checks':CHECKS,'no_clinical_payload_access':True},'verification_gate')
        need(auth=={'artifact_type':'TRCG_P4E7C_STATISTICS_AUTHORIZATION_V1','runner_sha256':source,'verification_sha256':vh,'outer_evaluation_sha256':base['outer_evaluation_sha256'],'protocol_sha256':protocol_hash,'statistics':True,'training':False,'predictive_calibration_refit':False,'historical_holdout_access':False,'raw_scan':False},'authorization_contract');pins[Path(a.verification)]=vh;pins[Path(a.authorization)]=ah
        STAGE='payload_binding';e=read(inputs/'task1_p4e7b_outer_evaluation_v1.json');c=read(inputs/'task1_p4e7a_calibration_v1.json');need(e['status']=='OUTER_EVALUATION_COMPLETE' and e['population']==POP and e['completed_contexts']==9 and e['completed_model_contexts']==90 and e['logical_outer_stays']==8832 and e['calibration_sha256']==PINS['task1_p4e7a_calibration_v1.json'] and e['verification_sha256']==PINS['task1_p4e7b_windows_verification_v1.json'] and e['no_training_calibration_refit_or_raw_scan'] and e['historical_holdout_episodes_not_read'] and e['original_p5_protected_pins_verified'],'outer_complete')
        root=repo/'p4e1/generated/corrected-availability-v1/stage4-outer-evaluation-v1';need(root.is_dir() and root.resolve()==root,'outer_root')
        completion=root/'evaluation.complete.json';need(read(completion)==e,'local_completion');pins[completion]=sha(completion)
        cr={(r['fold'],r['seed']):r for r in c['runs']};er={(r['fold'],r['seed']):r for r in e['runs']};need(set(cr)==set(er)==GRID and len(e['runs'])==len(c['runs'])==9,'aggregate_grid');items={}
        for (f,s),q in sorted(er.items()):
            need(q['calibrator_bundle_sha256']==cr[f,s]['calibrator_bundle_sha256'],'calibrator_binding');path=root/f'fold{f}_seed{s}.npz';h=q['prediction_payload_sha256'];d=load_npz(path,h);pins[path]=h
            need((len(d['label']),len(set(d['subject_id'])),int(d['label'].sum()),int(d['anchor_valid'].sum()))==(q['stays'],q['subjects'],q['deaths'],q['valid_anchors']),'context_population');items[f,s]=d
        pp=root/'pooled_seed_mean.npz';h=e['pooled_prediction_sha256'];saved=load_npz(pp,h,True);pins[pp]=h
        pooled,fm,rm,sm=pool(items,old);need(set(saved)==set(pooled) and all(np.array_equal(saved[k],pooled[k]) for k in pooled),'pooled_exact_reconstruction')
        need({'stays':len(pooled['label']),'subjects':len(set(pooled['subject_id'])),'deaths':int(pooled['label'].sum()),'invalid_anchors':int((pooled['anchor_valid']==0).sum())}==POP,'population')
        match_metrics(metrics(pooled,old),e['pooled'])
        for k,d in fm.items():match_metrics(d,e['per_fold'][k])
        for k,d in rm.items():match_metrics(d,e['per_run'][k])
        print('P4E7C_ALL_FROZEN_METRICS_REPRODUCED',file=sys.stderr,flush=True)
        STAGE='statistics';rows,cal,var=analyze(pooled,old,fm,sm)
        result={**base,'artifact_type':'TRCG_P4E7C_CORRECTED_STATISTICS_V1','status':'STATISTICS_COMPLETE','aggregate_only':True,'population':POP,'protocol':protocol(),'verification_sha256':vh,'authorization_sha256':ah,'pooled_prediction_sha256':h,'reproduced_all_130_model_context_metric_tables':True,'paired_comparisons':rows,'calibration_diagnostics':cal,'per_seed_pooled':sm,'variability':var,'no_training_predictive_calibration_refit_or_new_inference':True,'historical_holdout_episodes_not_read':True,'limitations':['Previously examined internal outer cohort; all comparisons exploratory.','Bootstrap conditional on frozen trained models and predictions, not training uncertainty.','Calibration fits are diagnostic only; no probability changed.','ECE is bin-dependent; reliability bins are descriptive.','Separate Holm families preserve previous analysis design; joint 40 is sensitivity.','No paired original-versus-corrected inference or missing-CXR simulation in this step.']}
    for q,h in pins.items():pin(q,h)
    old.verify_protected(repo);print(json.dumps(result,sort_keys=True,indent=2,allow_nan=False))

if __name__=='__main__':
    try:main()
    except Exception as exc:
        print(json.dumps({'status':'STOPPED','stage':STAGE,'exception':type(exc).__name__,'frames':[{'file':Path(f.filename).name,'line':f.lineno,'function':f.name} for f in traceback.extract_tb(exc.__traceback__)]}),file=sys.stderr);sys.exit(1)
