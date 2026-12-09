#!/usr/bin/env python3
"""Retrospective paired original versus corrected P5 prediction comparison.
Read-only, six original P5 models, no new inference or historical holdout episodes.
"""
from __future__ import annotations
import argparse, json, os, sys, hashlib, importlib.util, traceback
from pathlib import Path
import numpy as np

STAGE='setup'
MODELS=('ehr','frozen_mlp','safe_trcg','p4_null_w','p4_a_w','p5_null_u')
SCALES=('raw','calibrated'); METRICS=('auroc','auprc','brier','log_loss')
N=1999; SEED=20261207
PINS={'TRCG_P4E7C_CORRECTED_STATISTICS_V1.py':'a1d5a174e961b445b811d21f06beead39849b0b67bedd59331b2feaaa2ac9a6b','task1_p4e7c_corrected_statistics_v1.json':'51daeb6a66bdc74fc8fee2a6dbb98e6a032f0661b36b42949ace100c721de933','task1_p6b5_frozen_no_ap_evaluation_v1.json':'35c645fb46f1f3e02c2879fc25e26c02c638ba68d55908e2370435b86e72242b','task1_p6b5_windows_verification_v1.json':'abbb71637a7f028920ce352e7f8b274b2b5f4d4447b992ca31764f55488b1b8b'}
ORIGINAL_AGG='professor_tasks/new_research_phase_2026/generated/task4_paired_statistics_calibration_v1/task4_statistics_calibration_aggregate_v1.json'
ORIGINAL_SHA='c65c81eca703dd07f4df2ee6e40bbc9b4073da3eeeac3e6caf9d4203dd117297'
CHECKS={k:True for k in ('identity_reordering','mismatched_subject_label_fold_rejected','duplicate_missing_stay_rejected','equal_probability_zero_delta','paired_bootstrap_and_holm_24','same_draws_and_reverse_direction')}

def need(ok,tag):
    if not ok:raise ValueError(tag)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def pin(p,h):need(Path(p).is_file() and not Path(p).is_symlink() and sha(p)==h,'file_pin:'+Path(p).name)
def canonical(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def protocol():return {'classification':'exploratory retrospective within identical previously examined P5 outer folds','models':list(MODELS),'scales':list(SCALES),'metrics':list(METRICS),'estimand':'corrected full pipeline minus original full pipeline; not isolated causal effect of recording-time filtering','seed_aggregation':'average three seed probabilities within each fold, then pool','bootstrap':'same paired patient cluster draws stratified within outer fold; percentile unadjusted 95% CI; centered approximate two-sided p','replicates':N,'seed':SEED,'multiplicity':'one separate Holm family of 24 calibrated changes; raw point changes only','no_new_inference_training_refit_or_historical_episode_access':True}

def align(a,b):
    n=len(a['labels']); need(n>0 and len(b['label'])==n,'length')
    def ids(f,s,u,y):
        need(all(len(x)==n and np.asarray(x).ndim==1 for x in (f,s,u,y)),'shape');need(np.isin(y,[0,1]).all(),'labels')
        rows=[(int(g),str(i),str(j),int(k)) for g,i,j,k in zip(f,s,u,y,strict=True)]
        need(len({r[1] for r in rows})==n and all(r[1] and r[2] for r in rows),'duplicate_or_empty');return rows
    x=ids(a['folds'],a['stays'],a['subjects'],a['labels']);z=ids(b['fold'],b['stay_id'],b['subject_id'],b['label'])
    idx={r:i for i,r in enumerate(z)};need(set(x)==set(z),'identity_mismatch');order=np.array([idx[r] for r in x],dtype=int)
    out={'labels':np.asarray(a['labels']),'folds':np.asarray(a['folds']),'subjects':np.asarray(a['subjects']),'pred':{s:{} for s in SCALES}}
    for s in SCALES:
        for m in MODELS:
            for version,v in [('original',np.asarray(a['pred'][s][m])),('corrected',np.asarray(b[f'{s}__{m}'])[order])]:
                need(v.shape==(n,) and np.isfinite(v).all() and ((v>=0)&(v<=1)).all(),'probability');out['pred'][s][version+'__'+m]=v
    return out

def compare(a,old,n=N,seed=SEED):
    mods=tuple(version+'__'+m for version in ('original','corrected') for m in MODELS)
    pairs=tuple(('corrected__'+m,'original__'+m) for m in MODELS)
    old_models,old_pairs=old.MODELS,old.COMPARISONS
    try:
        old.MODELS=mods;old.COMPARISONS=pairs
        rows=old.centered_bootstrap_family(a,n=n,seed=seed)
    finally:old.MODELS=old_models;old.COMPARISONS=old_pairs
    adj=old.holm_adjust([x['centered_bootstrap_p_two_sided_approximate'] for x in rows]);out=[]
    for r,p in zip(rows,adj,strict=True):
        m=r['model_a'].split('__',1)[1];need(r['model_b']=='original__'+m,'pair');out.append({**r,'model':m,'holm_adjusted_p':float(p)})
    points={}
    for s in SCALES:
        points[s]={}
        for m in MODELS:
            o=old.metric_values(a['labels'],a['pred'][s]['original__'+m]);c=old.metric_values(a['labels'],a['pred'][s]['corrected__'+m]);points[s][m]={'original':o,'corrected':c,'corrected_minus_original':{k:c[k]-o[k] for k in METRICS}}
    need(len(out)==24 and all(abs(r['observed_model_a_minus_b']-points['calibrated'][r['model']]['corrected_minus_original'][r['metric']])<1e-12 for r in out),'delta_check')
    return out,points

def synthetic(old):
    rng=np.random.default_rng(4);n=48;y=np.tile([0,1,0,1],12);f=np.repeat([2,3,4],16);sub=np.array([str(i//2) for i in range(n)]);sid=np.array([str(i) for i in range(n)]);a={'labels':y,'folds':f,'subjects':sub,'stays':sid,'pred':{s:{m:rng.uniform(.05,.95,n) for m in MODELS} for s in SCALES}};b={'label':y.copy(),'fold':f.copy(),'subject_id':sub.copy(),'stay_id':sid.copy()}
    for s in SCALES:
        for m in MODELS:b[f'{s}__{m}']=a['pred'][s][m].copy()
    order=rng.permutation(n);sh={k:v[order] for k,v in b.items()};al=align(a,sh);r,p=compare(al,old,n=39,seed=8);need(all(q['observed_model_a_minus_b']==q['paired_cluster_bootstrap_ci_lower']==q['paired_cluster_bootstrap_ci_upper']==0 and q['holm_adjusted_p']==1 for q in r),'zero')
    for k in ('subject_id','label','fold','stay_id'):
        bad={j:v.copy() for j,v in b.items()};bad[k][0]=bad[k][-1] if k!='label' else 1-bad[k][0]
        try:align(a,bad)
        except ValueError:pass
        else:raise ValueError('negative_identity')
    for s in SCALES:
        b[f'{s}__ehr']=.1+.8*y
    al=align(a,b);r,p=compare(al,old,n=39,seed=8);rr,_=compare(al,old,n=39,seed=8);need(r==rr and len(r)==24,'reproducibility')
    rev={**al,'pred':{s:{v+'__'+m:al['pred'][s][('corrected' if v=='original' else 'original')+'__'+m] for v in ('original','corrected') for m in MODELS} for s in SCALES}};r2,_=compare(rev,old,n=39,seed=8)
    need(all(np.allclose([q['observed_model_a_minus_b'],q['paired_cluster_bootstrap_ci_lower'],q['paired_cluster_bootstrap_ci_upper']],[-w['observed_model_a_minus_b'],-w['paired_cluster_bootstrap_ci_upper'],-w['paired_cluster_bootstrap_ci_lower']],atol=1e-12) for q,w in zip(r,r2,strict=True)),'reverse');return CHECKS.copy()

def main():
    global STAGE
    p=argparse.ArgumentParser(allow_abbrev=False);p.add_argument('--repo',required=True);p.add_argument('--inputs',required=True);g=p.add_mutually_exclusive_group(required=True);g.add_argument('--self-test',action='store_true');g.add_argument('--execute',action='store_true');p.add_argument('--verification');p.add_argument('--authorization');p.add_argument('--approve-local-statistics',action='store_true');a=p.parse_args()
    repo=Path(a.repo).resolve(strict=True);inputs=Path(a.inputs).resolve(strict=True);os.chdir(repo);sys.path.insert(0,str(repo));pins={inputs/k:v for k,v in PINS.items()}
    for path,h in pins.items():pin(path,h)
    spec=importlib.util.spec_from_file_location('_p7a_st',inputs/'TRCG_P4E7C_CORRECTED_STATISTICS_V1.py');st=importlib.util.module_from_spec(spec);sys.modules[spec.name]=st;spec.loader.exec_module(st)
    pins.update({inputs/k:v for k,v in st.PINS.items()});pins[repo/'p4/evaluation_statistics.py']=st.METRIC_PIN;pins[repo/ORIGINAL_AGG]=ORIGINAL_SHA
    for path,h in pins.items():pin(path,h)
    old=st.load_module(inputs/'TRCG_PHASE2_TASK4_STATISTICS_CALIBRATION_V1.py','_p7a_old');old.verify_protected(repo)
    import p4.evaluation_statistics as ms
    need(Path(ms.__file__).resolve()==(repo/'p4/evaluation_statistics.py').resolve(),'metric_import')
    e=st.read(inputs/'task1_p4e7b_outer_evaluation_v1.json');oa=st.read(repo/ORIGINAL_AGG);sa=st.read(inputs/'task1_p4e7c_corrected_statistics_v1.json');need(e['status']=='OUTER_EVALUATION_COMPLETE' and sa['status']=='STATISTICS_COMPLETE' and sa['outer_evaluation_sha256']==st.PINS['task1_p4e7b_outer_evaluation_v1.json'] and sa['pooled_prediction_sha256']==e['pooled_prediction_sha256'] and sa['reproduced_all_130_model_context_metric_tables'] and oa['status']=='complete' and oa['source_sha256']==st.PINS['TRCG_PHASE2_TASK4_STATISTICS_CALIBRATION_V1.py'] and oa['population']=={'stays':2944,'subjects':2648,'events':442},'upstream')
    source=sha(__file__);base={'source_sha256':source,'protocol_sha256':canonical(protocol()),'original_aggregate_sha256':ORIGINAL_SHA,'corrected_outer_sha256':st.PINS['task1_p4e7b_outer_evaluation_v1.json'],'original_p5_protected_pins_verified':True};expected={**base,'artifact_type':'TRCG_P7A_WINDOWS_VERIFICATION_V1','status':'PASS','checks':CHECKS,'no_clinical_prediction_access':True}
    if a.self_test:
        need(not a.verification and not a.authorization and not a.approve_local_statistics,'scope');STAGE='synthetic';need(synthetic(old)==CHECKS,'synthetic');STAGE='metadata';old.official_preflight(repo,repo/'p1r/artifacts');result=expected
    else:
        need(a.approve_local_statistics and a.verification and a.authorization,'authorization_required');vh=sha(a.verification);ah=sha(a.authorization);need(st.read(a.verification)==expected,'verification');need(st.read(a.authorization)=={'artifact_type':'TRCG_P7A_STATISTICS_AUTHORIZATION_V1','runner_sha256':source,'verification_sha256':vh,'protocol_sha256':base['protocol_sha256'],'original_aggregate_sha256':ORIGINAL_SHA,'corrected_outer_sha256':base['corrected_outer_sha256'],'statistics':True,'training':False,'inference':False,'raw_scan':False,'calibration_refit':False,'historical_holdout_episode_access':False},'authorization');pins[Path(a.verification)]=vh;pins[Path(a.authorization)]=ah
        STAGE='original_predictions';manifest,ledger,ledger_sha,pf,sealed=old.official_preflight(repo,repo/'p1r/artifacts');runs=old.load_all_frozen_runs(manifest,ledger,ledger_sha,pf);orig=old.aligned_runs(runs);need(old.validate_sealed(sealed,orig),'original_reproduction')
        STAGE='corrected_predictions';root=repo/'p4e1/generated/corrected-availability-v1/stage4-outer-evaluation-v1';need(root.resolve()==root,'root');completion=root/'evaluation.complete.json';need(st.read(completion)==e,'completion');pins[completion]=sha(completion);h=e['pooled_prediction_sha256'];pp=root/'pooled_seed_mean.npz';corr=st.load_npz(pp,h,True);pins[pp]=h;st.match_metrics(st.metrics(corr,old),e['pooled']);need(e['population']==st.POP and len(corr['label'])==2944 and len(set(corr['subject_id']))==2648 and int(corr['label'].sum())==442,'population')
        STAGE='paired_alignment';al=align(orig,corr);old.grouped_subjects(al['folds'],al['subjects']);print('P7A_ORIGINAL_AND_CORRECTED_METRICS_REPRODUCED_AND_IDENTITIES_MATCHED',file=sys.stderr,flush=True)
        STAGE='bootstrap';rows,points=compare(al,old);need(all(r['valid_replicates']==N and r['invalid_single_class_replicates']==0 for r in rows),'replicates');print('P7A_PAIRED_BOOTSTRAP_COMPLETE',file=sys.stderr,flush=True)
        result={**base,'artifact_type':'TRCG_P7A_AVAILABILITY_SENSITIVITY_V1','status':'STATISTICS_COMPLETE','aggregate_only':True,'protocol':protocol(),'verification_sha256':vh,'authorization_sha256':ah,'population':{'stays':2944,'subjects':2648,'deaths':442},'original_prediction_runs':len(runs),'corrected_pooled_prediction_sha256':h,'exact_paired_stay_subject_fold_label_identity':True,'original_sealed_and_corrected_pooled_metrics_reproduced':True,'paired_comparisons':rows,'point_metrics':points,'no_training_inference_refit_raw_scan_or_historical_holdout_episode_access':True,'limitations':['Six originally sealed P5 models only; additional baseline comparisons are descriptive elsewhere.','Corrected minus original compares complete pipelines including retraining and recalibration; cannot isolate one source of change.','Conditional on frozen predictions and previously examined internal cohort; unadjusted CI, Holm-adjusted p values.']}
    for path,h in pins.items():pin(path,h)
    old.verify_protected(repo);print(json.dumps(result,sort_keys=True,indent=2,allow_nan=False))

if __name__=='__main__':
    try:main()
    except Exception as exc:
        print(json.dumps({'status':'STOPPED','stage':STAGE,'exception':type(exc).__name__,'frames':[{'file':Path(f.filename).name,'line':f.lineno,'function':f.name} for f in traceback.extract_tb(exc.__traceback__)]}),file=sys.stderr);sys.exit(1)
