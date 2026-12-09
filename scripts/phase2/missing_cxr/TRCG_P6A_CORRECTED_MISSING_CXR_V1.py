#!/usr/bin/env python3
"""Corrected retrospective missing-CXR simulation. No new inference or fitting.
Read only authenticated frozen outer probabilities; emit aggregate JSON only.
"""
from __future__ import annotations
import argparse, hashlib, json, sys, traceback
from pathlib import Path
import numpy as np

PINS={
 'TRCG_P4E7C_CORRECTED_STATISTICS_V1.py':'a1d5a174e961b445b811d21f06beead39849b0b67bedd59331b2feaaa2ac9a6b',
 'task1_p4e7c_corrected_statistics_v1.json':'51daeb6a66bdc74fc8fee2a6dbb98e6a032f0661b36b42949ace100c721de933',
 'task1_p4e7c_windows_verification_v1.json':'7e610e3fc69d23000b743be1fff348ab60bc6448526b1545a159699d73f108bb',
}
LEVELS=(0,10,25,50,75,100); SEEDS=tuple(range(1001,1021)); SCALES=('raw','calibrated'); METRICS=('auroc','auprc','brier','log_loss')
STAGE='setup'
def need(ok,tag):
    if not ok: raise ValueError(tag)
def protocol():
    return {'classification':'exploratory_internal_previously_examined_outer_folds','levels':list(LEVELS),'mask_seeds':list(SEEDS),'mask_grain':'subject_across_all_stays','selection':'lexicographically sorted string subject IDs, numpy default_rng(seed) permutation, nearest prefix cumulative stay count, shorter prefix on ties; nested within each seed','fallback':'where missing use frozen EHR probability on the same scale; otherwise frozen SafeTRCG probability','training_seed_aggregation':'three seeds averaged within fold before masking','scales':list(SCALES),'metrics':list(METRICS),'sd':'sample standard deviation across mask seeds, not clinical uncertainty','actual_missing_cxr':'not_evaluated_in_paired_cohort','original_mask_identity':'not_verified_original_generator_source_unavailable','no_training_inference_or_calibrator_refit':True}

def masks(subjects,seed):
    subjects=np.asarray(subjects).astype(str);need(subjects.ndim==1 and len(subjects)>0 and all(x.strip() for x in subjects),'subjects')
    u,inv,c=np.unique(subjects,return_inverse=True,return_counts=True)
    order=np.random.default_rng(seed).permutation(len(u));cs=np.r_[0,np.cumsum(c[order])];n=len(subjects);prev=np.zeros(n,dtype=bool);out={}
    for level in LEVELS:
        # Integer arithmetic avoids floating-point ties in nearest prefix selection.
        k=int(np.argmin(np.abs(100*cs-level*n)));chosen=np.zeros(len(u),dtype=bool);chosen[order[:k]]=True;m=chosen[inv]
        need(int(m.sum())==int(cs[k]) and np.all(~prev|m),'mask_nested_count');out[level]=(m,k);prev=m
    need(not out[0][0].any() and out[100][0].all(),'mask_endpoints');return out

def simulate(a,metric):
    y=a['label'];n=len(y);ns=len(set(a['subject_id']));results={}
    for scale in SCALES:
        e=a[f'{scale}__ehr'];s=a[f'{scale}__safe_trcg'];need(e.shape==s.shape==y.shape and np.isfinite(e).all() and np.isfinite(s).all() and ((e>=0)&(e<=1)&(s>=0)&(s<=1)).all(),'probabilities')
        ref=metric(y,e);start=metric(y,s);sc={str(k):[] for k in LEVELS}
        for seed in SEEDS:
            for level,(mask,count) in masks(a['subject_id'],seed).items():
                p=np.where(mask,e,s);need(np.array_equal(p[mask],e[mask]) and np.array_equal(p[~mask],s[~mask]),'exact_fallback')
                if level==0:need(np.array_equal(p,s),'zero_endpoint')
                if level==100:need(np.array_equal(p,e),'full_endpoint')
                val=metric(y,p);need(set(val)==set(METRICS) and all(np.isfinite(x) for x in val.values()),'metric_values')
                if level in (0,100):need(all(abs(val[k]-(start if level==0 else ref)[k])<1e-12 for k in METRICS),'endpoint_metrics')
                sc[str(level)].append({'missingness_seed':seed,'masked_stays':int(mask.sum()),'masked_subjects':count,'achieved_missing_stays_percent':float(100*mask.sum()/n),'achieved_missing_subjects_percent':float(100*count/ns),'metrics':val})
        summaries={}
        for level,rows in sc.items():
            achieved=[r['achieved_missing_stays_percent'] for r in rows];mm={}
            for k in METRICS:
                x=np.array([r['metrics'][k] for r in rows]);mm[k]={'mean':float(x.mean()),'std_across_missingness_seeds':float(x.std(ddof=1)),'mean_minus_ehr':float(x.mean()-ref[k])}
            summaries[level]={'missingness_seed_count':len(rows),'achieved_missing_stays_percent_min':min(achieved),'achieved_missing_stays_percent_max':max(achieved),'achieved_missing_stays_percent_mean':float(np.mean(achieved)),'metrics':mm,'seed_level_aggregate_results':rows}
        results[scale]={'original_frozen_metrics':{'ehr':ref,'safe_trcg':start},'scenarios':summaries}
    for level in map(str,LEVELS):
        for r,c in zip(results['raw']['scenarios'][level]['seed_level_aggregate_results'],results['calibrated']['scenarios'][level]['seed_level_aggregate_results'],strict=True):
            need(all(r[k]==c[k] for k in ('missingness_seed','masked_stays','masked_subjects')),'scale_mask_count')
    return results

CHECKS={'subject_consistency':True,'nearest_prefix':True,'nested_masks':True,'row_order_invariant':True,'exact_endpoints':True,'same_masks_both_scales':True,'scenario_inventory_240':True}
def synthetic(metric):
    subjects=np.array(['z','a','z','b','b','b','c','d','e','f','g','h']);n=len(subjects);rng=np.random.default_rng(71);y=np.tile([0,1,0],4);a={'label':y,'subject_id':subjects}
    for scale in SCALES:
        a[f'{scale}__ehr']=rng.uniform(.01,.9,n);a[f'{scale}__safe_trcg']=rng.uniform(.01,.9,n)
    perm=rng.permutation(n)
    for seed in SEEDS:
        mm=masks(subjects,seed);rr=masks(subjects[perm],seed);u,c=np.unique(subjects,return_counts=True);order=np.random.default_rng(seed).permutation(len(u));cs=np.r_[0,np.cumsum(c[order])]
        for level,(m,k) in mm.items():
            need(all(len(set(m[subjects==sub]))==1 for sub in u),'subject_consistency');need(np.array_equal(m[perm],rr[level][0]),'row_order_invariant');need(k==int(np.argmin(abs(cs*100-level*n))),'nearest_prefix')
    z=simulate(a,metric);need(sum(len(q['seed_level_aggregate_results']) for v in z.values() for q in v['scenarios'].values())==240,'inventory')
    return CHECKS.copy()

def main():
    global STAGE
    p=argparse.ArgumentParser(allow_abbrev=False);g=p.add_mutually_exclusive_group(required=True);g.add_argument('--self-test',action='store_true');g.add_argument('--execute-simulation',action='store_true');p.add_argument('--repo',required=True);p.add_argument('--inputs',required=True);p.add_argument('--verification');p.add_argument('--authorization');p.add_argument('--approve-local-simulation',action='store_true');a=p.parse_args()
    repo=Path(a.repo).resolve(strict=True);inputs=Path(a.inputs).resolve(strict=True)
    # Verify the dependency before importing its functions.
    def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    for name,h in PINS.items():need(sha(inputs/name)==h,'input_pin')
    import importlib.util
    spec=importlib.util.spec_from_file_location('_p6a_stats',inputs/'TRCG_P4E7C_CORRECTED_STATISTICS_V1.py');st=importlib.util.module_from_spec(spec);sys.modules[spec.name]=st;spec.loader.exec_module(st)
    pins={inputs/k:v for k,v in (PINS|st.PINS).items()};pins[repo/'p4/evaluation_statistics.py']=st.METRIC_PIN
    for path,h in pins.items():st.pin(path,h)
    sys.path.insert(0,str(repo));old=st.load_module(inputs/'TRCG_PHASE2_TASK4_STATISTICS_CALIBRATION_V1.py','_p6a_old');old.verify_protected(repo)
    import p4.evaluation_statistics as ms
    need(Path(ms.__file__).resolve()==(repo/'p4/evaluation_statistics.py').resolve(),'metric_import')
    e=st.read(inputs/'task1_p4e7b_outer_evaluation_v1.json');stat=st.read(inputs/'task1_p4e7c_corrected_statistics_v1.json');sv=st.read(inputs/'task1_p4e7c_windows_verification_v1.json')
    need(stat['status']=='STATISTICS_COMPLETE' and stat['verification_sha256']==PINS['task1_p4e7c_windows_verification_v1.json'] and stat['outer_evaluation_sha256']==st.PINS['task1_p4e7b_outer_evaluation_v1.json'] and stat['pooled_prediction_sha256']==e['pooled_prediction_sha256'] and stat['population']==e['population']==st.POP and stat['reproduced_all_130_model_context_metric_tables'] and sv['status']=='PASS' and sv['checks']==st.CHECKS,'upstream_binding')
    source=sha(__file__);base={'source_sha256':source,'statistics_sha256':PINS['task1_p4e7c_corrected_statistics_v1.json'],'outer_evaluation_sha256':st.PINS['task1_p4e7b_outer_evaluation_v1.json'],'protocol_sha256':st.canonical(protocol()),'original_p5_protected_pins_verified':True}
    expected={**base,'artifact_type':'TRCG_P6A_WINDOWS_VERIFICATION_V1','status':'PASS','checks':CHECKS,'no_clinical_payload_access':True}
    if a.self_test:
        need(not a.authorization and not a.verification and not a.approve_local_simulation,'self_test_scope');STAGE='synthetic';need(synthetic(old.metric_values)==CHECKS,'synthetic');result=expected
    else:
        need(a.approve_local_simulation and a.verification and a.authorization,'authorization_required');v=st.read(a.verification);auth=st.read(a.authorization);vh=sha(a.verification);ah=sha(a.authorization)
        need(v==expected,'verification_contract');need(auth=={'artifact_type':'TRCG_P6A_SIMULATION_AUTHORIZATION_V1','runner_sha256':source,'verification_sha256':vh,'statistics_sha256':base['statistics_sha256'],'outer_evaluation_sha256':base['outer_evaluation_sha256'],'protocol_sha256':base['protocol_sha256'],'simulation':True,'training':False,'predictive_calibration_refit':False,'historical_holdout_access':False,'raw_scan':False},'authorization_contract');pins[Path(a.verification)]=vh;pins[Path(a.authorization)]=ah
        STAGE='payload_binding';root=repo/'p4e1/generated/corrected-availability-v1/stage4-outer-evaluation-v1';need(root.is_dir() and root.resolve()==root,'outer_root');completion=root/'evaluation.complete.json';need(st.read(completion)==e,'completion');pins[completion]=sha(completion)
        pp=root/'pooled_seed_mean.npz';h=e['pooled_prediction_sha256'];data=st.load_npz(pp,h,True);pins[pp]=h
        need({'stays':len(data['label']),'subjects':len(set(data['subject_id'])),'deaths':int(data['label'].sum()),'invalid_anchors':int((data['anchor_valid']==0).sum())}==st.POP,'population');old.grouped_subjects(data['fold'],data['subject_id']);st.match_metrics(st.metrics(data,old),e['pooled'])
        STAGE='simulation';results=simulate(data,old.metric_values)
        result={**base,'artifact_type':'TRCG_P6A_CORRECTED_MISSING_CXR_V1','status':'SIMULATION_COMPLETE','aggregate_only':True,'population':st.POP,'protocol':protocol(),'verification_sha256':vh,'authorization_sha256':ah,'pooled_prediction_sha256':h,'completed_scenario_scale_seed_evaluations':240,'exact_zero_and_full_missingness_endpoints':True,'no_training_inference_calibration_refit_or_raw_scan':True,'historical_holdout_episodes_not_read':True,'actual_missing_cxr':'NOT_EVALUATED_CURRENT_PAIRED_COHORT','results':results}
    for path,h in pins.items():st.pin(path,h)
    old.verify_protected(repo);print(json.dumps(result,sort_keys=True,indent=2,allow_nan=False))

if __name__=='__main__':
    try:main()
    except Exception as exc:
        print(json.dumps({'status':'STOPPED','stage':STAGE,'exception':type(exc).__name__,'frames':[{'file':Path(f.filename).name,'line':f.lineno,'function':f.name} for f in traceback.extract_tb(exc.__traceback__)]}),file=sys.stderr);sys.exit(1)
