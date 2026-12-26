"""T7: Authenticate T6 private paired predictions; run frozen T0 statistical protocol."""
from __future__ import annotations
import argparse,hashlib,importlib.util,json,os,sys
from pathlib import Path
import numpy as np
T6_SHA='c76b91b4f8ce31387fe5b92b88255380f16735ec04fbe2813f1622d0dfe42c7d'
T6_RUNNER='81e03113593ce518eecb70f1af80b05d973f1c9475d245fe53619a532f12d522'
STATS_SHA='ee2191639cf9a86a44f48f7c82e958c5055afa4e41f03026e52de7e38c651c76'
PLAN_SHA='1e55174b09f7390820030bfe065d2a5afef32adbb353679d6e9e81c7043cd61e'
THRESHOLDS={'AUROC':.01,'AUPRC':.01,'Brier':.001,'LogLoss':.005}
KEYS={'AUROC':'auroc','AUPRC':'auprc','Brier':'brier','LogLoss':'log_loss'}
MODELS=('ehr','safe_trcg','frozen_mlp','p4_null_w','p4_a_w')
def need(ok,tag):
    if not ok:raise RuntimeError(tag)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def pin(path,expected):
    need(path.is_file() and not path.is_symlink() and sha(path)==expected,'PIN_MISMATCH_'+path.name)
def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def load_stats(path):
    pin(path,STATS_SHA)
    spec=importlib.util.spec_from_file_location('_verified_targeted_statistics',path)
    m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
    need(m.MODELS==MODELS and m.METRICS==tuple(KEYS) and m.B==1999 and m.SEED==20261219,'STATISTICS_PROTOCOL')
    return m
def check_input(a,pop,known,stats):
    n=pop['stays'];y=a['label'];need(len(y)==n and int(y.sum())==pop['deaths'] and len(set(a['subject_id']))==pop['subjects'],'T6_POPULATION')
    need(a['anchor_valid'].shape==(n,) and np.isin(a['anchor_valid'],[0,1]).all() and int((a['anchor_valid']==0).sum())==pop['invalid_anchors'],'T6_ANCHOR_POPULATION')
    need(a['raw_p'].shape==(3,5,n) and np.isfinite(a['raw_p']).all() and ((a['raw_p']>=0)&(a['raw_p']<=1)).all(),'T6_RAW_SCORE_SCHEMA')
    for scale,key in [('calibrated','p'),('raw','raw_p')]:
        for i,name in enumerate(MODELS):
            got=stats.metrics(y,a[key][:,i].astype(float).mean(0))
            ref=np.array([known[name][scale][KEYS[k]] for k in stats.METRICS])
            need(np.allclose(got,ref,rtol=1e-7,atol=3e-8),'T6_METRIC_PARITY')
def review_rows(r,t6):
    need(r['support_stays']==2944 and r['patient_clusters']==2648 and r['bootstrap_replicates']==1999,'BOOTSTRAP_SUPPORT')
    need(len(r['rows'])==20 and {(x['model'],x['metric']) for x in r['rows']}=={(n,k) for n in MODELS for k in KEYS},'CONTRAST_INVENTORY')
    flags=[]
    for x in r['rows']:
        n,k=x['model'],x['metric'];before=t6['before_metrics'][n]['calibrated'][KEYS[k]];after=t6['after_metrics'][n]['calibrated'][KEYS[k]]
        need(np.allclose([x['before'],x['after'],x['difference']],[before,after,after-before],rtol=1e-7,atol=3e-8),'CONTRAST_PARITY')
        need(len(x['ci95'])==2 and np.isfinite(x['ci95']).all() and x['ci95'][0]<=x['ci95'][1] and 0<=x['p']<=x['p_holm']<=1,'CONTRAST_INFERENCE')
        x['practical_review_threshold']=THRESHOLDS[k];x['point_estimate_review_flag']=abs(x['difference'])>=THRESHOLDS[k]
        if x['point_estimate_review_flag']:flags.append({'model':n,'metric':k,'difference':x['difference']})
    return flags
def write_once(path,result):
    if path.exists():
        need(not path.is_symlink() and read(path)==result,'RESULT_EXISTS_DIFFERENT');return
    temp=path.with_name(path.name+'.partial')
    with temp.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.rename(temp,path)
def main(a):
    pin(Path(__file__).resolve().parent/'PLAN.md',PLAN_SHA)
    report=a.results/'T6_OUTER_EVALUATION.json';pin(report,T6_SHA);t6=read(report)
    need(t6['status']=='PASS' and t6['runner_sha256']==T6_RUNNER and t6['aggregate_only'] is True and t6['reference_pooled_exact'] is True and t6['completed_contexts']==9 and t6['completed_model_contexts']==45 and t6['historical_holdout_evaluation'] is False and t6['weights_trained'] is False and t6['calibration_refitted'] is False,'T6_REPORT_SCOPE')
    need(t6['population_before']=={'stays':2944,'subjects':2648,'deaths':442,'invalid_anchors':40} and t6['population_after']=={'stays':2944,'subjects':2648,'deaths':442,'invalid_anchors':42} and t6['common_valid_anchors']==2902,'T6_REPORT_POPULATIONS')
    root=a.work/'combined_outer_v1';p=root/'PRIVATE_before.npz';q=root/'PRIVATE_after.npz'
    pin(p,t6['private_before_sha256']);pin(q,t6['private_after_sha256'])
    stats=load_stats(a.bundle/'targeted_statistics.py')
    before,after=stats.load(p),stats.load(q);stats.same(before,after)
    check_input(before,t6['population_before'],t6['before_metrics'],stats);check_input(after,t6['population_after'],t6['after_metrics'],stats)
    need(int(np.sum((before['anchor_valid']==1)&(after['anchor_valid']==1)))==2902,'COMMON_ANCHORS')
    print('PAIRING_AND_T6_METRIC_PARITY_PASS',flush=True)
    print('BOOTSTRAP_START 1999 replicates x 20 contrasts',flush=True)
    result=stats.before_after(before,after)
    flags=review_rows(result,t6)
    need(np.allclose([x['p_holm'] for x in result['rows']],stats.holm([x['p'] for x in result['rows']]),rtol=0,atol=1e-14),'HOLM_CHECK')
    pin(p,t6['private_before_sha256']);pin(q,t6['private_after_sha256']);pin(report,T6_SHA);pin(a.bundle/'targeted_statistics.py',STATS_SHA)
    out={**result,'status':'PASS','aggregate_only':True,'protocol':'targeted-combined-v1','source_sha256':sha(Path(__file__)),'statistics_sha256':STATS_SHA,'interpretation_plan_sha256':PLAN_SHA,'T6_report_sha256':T6_SHA,'private_before_sha256':t6['private_before_sha256'],'private_after_sha256':t6['private_after_sha256'],'bootstrap_unit':'patient cluster within outer fold; paired across models and preprocessing versions; stay-weighted metrics','confidence_interval':'nominal 95% percentile; not simultaneous','p_value_method':'centered two-sided bootstrap with plus-one correction; Holm across twenty contrasts','practical_review_flags':flags,'equivalence_not_established':True,'principal_substitution_results_pending':True,'weights_trained':False,'calibration_refitted':False,'historical_holdout_evaluation':False}
    path=a.results/'T7_PAIRED_STATISTICS.json';write_once(path,out);print('UPLOAD:',path,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['T7'])
    for n in ('bundle','work','results','repo'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args()
    try:
        need(not a.results.resolve().is_relative_to(a.repo.resolve()),'REFERENCE_WRITE_BOUNDARY');main(a)
    except Exception as e:
        # Do not print patient-level payload or identifiers.
        m=str(e);safe=m if isinstance(e,RuntimeError) and m.replace('_','').replace('.','').isalnum() and len(m)<150 else 'LOCAL_REVIEW_REQUIRED'
        print('STOPPED',type(e).__name__,safe,file=sys.stderr,flush=True);sys.exit(1)
