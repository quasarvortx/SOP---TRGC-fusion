#!/usr/bin/env python3
"""Aggregate-only, post-hoc paired comparison of sealed development predictions.
Never trains, recalibrates, infers, reads historical populations, or exports IDs.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, math, os, sys, traceback, zipfile
from pathlib import Path
import numpy as np
A_SHA='590a29389b4b92e9b21be748d528b8908eded7c6412a03f0a9346a15d86f0c00'
R_SHA='5025a979a6311e65dc03f1a8e734ab9ed979f5b542009135693cea26ed9ba1b9'
METRIC_SHA='8f7192ed31a46a96c808db5c70c845de9aeaaa9189f9e5dbe4614867f4a452f3'
REF_NAME='task1_p4e7b_outer_evaluation_v1.json'
A_NAME='p11e_arm_b_outer_evaluation_aggregate_v1.json'
MODELS=('ehr','cxr','frozen_mlp','safe_trcg','p4_null_w','p4_a_w','p5_null_u','attention','medfuse_style','late_fusion')
METRICS=('auroc','auprc','brier','log_loss')
SCALES=('raw','calibrated')
FOLDS=(2,3,4); SEEDS=(42,43,44)
POP={'stays':2944,'subjects':2648,'deaths':442,'invalid_anchors':40}
B=1999; SEED=20261218
STAGE='setup'
def need(x,tag):
    if not x: raise RuntimeError(tag)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def pin(p,h):
    p=Path(p);need(p.is_file() and not p.is_symlink() and p.resolve()==p.absolute() and sha(p)==h,'PIN_MISMATCH');return p
def load_json(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def reference(dl,repo):
    for root in (dl,repo/'p4e1/generated/corrected-availability-v1'):
        for p in root.rglob(REF_NAME):
            if p.is_file() and not p.is_symlink() and p.resolve()==p.absolute() and sha(p)==R_SHA:return load_json(p)
    for pattern in ('TRCG_ULTRA_CONTEXT_TRANSFER_EVIDENCE_2026-12-07.zip','*P10*MASTER*.zip','*P10*GAP*.zip'):
        for p in dl.rglob(pattern):
            if p.is_symlink() or not p.is_file():continue
            with zipfile.ZipFile(p) as z:
                for i in z.infolist():
                    if i.filename.replace('\\','/').split('/')[-1]==REF_NAME and i.file_size<1_000_000:
                        b=z.read(i)
                        if hashlib.sha256(b).hexdigest()==R_SHA:return json.loads(b.decode('utf-8-sig'))
    raise RuntimeError('MISSING_PINNED_REFERENCE_AGGREGATE')
def metric_api(repo):
    p=pin(repo/'p4/evaluation_statistics.py',METRIC_SHA);sys.path.insert(0,str(repo));spec=importlib.util.spec_from_file_location('_p11e_original_metric',p);mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
    need(tuple(mod.METRICS)==METRICS and callable(mod.metric_values),'METRIC_API')
    def metric(y,p):
        m=mod.metric_values(np.asarray(y,dtype=np.int64),np.asarray(p,dtype=np.float64));r={k:float(m[k]) for k in METRICS};need(all(math.isfinite(v) for v in r.values()),'NONFINITE_METRIC');return r
    return metric

def validate_aggregate(d,arm):
    need(d['aggregate_only'] is True and d['completed_contexts']==9 and d['completed_model_contexts']==90 and d.get('logical_outer_stays',8832)==8832 and d['population']==POP,'AGGREGATE_GRID')
    need(len(d['runs'])==9 and {(x['fold'],x['seed']) for x in d['runs']}=={(f,s) for f in FOLDS for s in SEEDS},'CONTEXT_GRID')
    if arm:need(d['status']=='COMPLETE' and d['scope']=='arm_b_development_outer_evaluation_only' and all(d[k] is False for k in ('training','raw_scan','calibration_refit','historical_holdout_access')),'ARM_A_SCOPE')
    else:need(d['status']=='OUTER_EVALUATION_COMPLETE' and d['artifact_type']=='TRCG_P4E7B_OUTER_EVALUATION_V1' and d['no_training_calibration_refit_or_raw_scan'] is True and d['historical_holdout_episodes_not_read'] is True,'REFERENCE_SCOPE')
    need(set(d['pooled'])==set(MODELS) and set(d['per_fold'])=={'2','3','4'},'METRIC_GRID')

def load_pool(p,h):
    pin(p,h)
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def validate_pool(a,expected=None):
    keys={'stay_id','subject_id','label','anchor_valid','fold'}|{f'{s}__{m}' for s in SCALES for m in MODELS}
    need(set(a)==keys,'PAYLOAD_FIELDS');n=len(a['label']);need(n>0 and all(v.shape==(n,) for v in a.values()),'PAYLOAD_SHAPE')
    need(np.isin(a['label'],[0,1]).all() and np.isin(a['anchor_valid'],[0,1]).all() and set(a['fold'])==set(FOLDS),'PAYLOAD_BINARY_OR_FOLD')
    need(len(set(a['stay_id']))==n,'DUPLICATE_STAY');seen=set()
    for f in FOLDS:
        subs=set(a['subject_id'][a['fold']==f]);need(not seen&subs,'CROSS_FOLD_SUBJECT');seen|=subs
    for k in keys-{'stay_id','subject_id','label','anchor_valid','fold'}:need(np.isfinite(a[k]).all() and ((a[k]>=0)&(a[k]<=1)).all(),'INVALID_PROBABILITY')
    # The pool is the mean of seed-level averages; rounding order may differ by dtype.
    for s in SCALES:need(np.allclose(a[f'{s}__late_fusion'],(a[f'{s}__ehr']+a[f'{s}__cxr'])/2,rtol=0,atol=2e-7),'LATE_FUSION')
    pop={'stays':n,'subjects':len(seen),'deaths':int(a['label'].sum()),'invalid_anchors':int((a['anchor_valid']==0).sum())}
    if expected is not None:need(pop==expected,'POPULATION')
    return pop

def align(a,r):
    # Explicit identity join rather than assuming physical row order.
    keys=lambda x:list(zip(x['fold'].astype(int),x['stay_id'].astype(str)))
    ar=keys(a);rr=keys(r);ri={k:i for i,k in enumerate(rr)}
    need(len(ri)==len(rr)==len(ar)==len(set(ar)) and set(ar)==set(rr),'PAIRED_STAY_GRID');idx=np.array([ri[k] for k in ar],dtype=int);r={k:v[idx] for k,v in r.items()}
    for k in ('fold','stay_id','subject_id','label','anchor_valid'):need(np.array_equal(a[k].astype(str),r[k].astype(str)),'PAIRED_IDENTITY')
    return r

def reproduce(a,d,metric):
    count=0
    for f in (None,*FOLDS):
        ix=np.ones(len(a['label']),bool) if f is None else a['fold']==f
        table=d['pooled'] if f is None else d['per_fold'][str(f)]
        for m in MODELS:
            for s in SCALES:
                got=metric(a['label'][ix],a[f'{s}__{m}'][ix]);want=table[m][s]
                for k in METRICS:need(np.isclose(got[k],want[k],rtol=1e-7,atol=3e-8),'SEALED_METRIC_PARITY');count+=1
    return count

def clusters(a):
    out=[]
    for f in FOLDS:
        ix=np.flatnonzero(a['fold']==f);groups={}
        for i in ix:groups.setdefault(str(a['subject_id'][i]),[]).append(int(i))
        out.append([np.array(groups[k],int) for k in sorted(groups)])
    return out

def holm(p):
    p=np.asarray(p,float);order=np.argsort(p,kind='stable');adjusted=np.empty(len(p));adjusted[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))));return adjusted

def paired(a,r,metric,b=B,seed=SEED,progress=False):
    y=a['label'];vectors={f'{arm}:{m}':v[f'calibrated__{m}'] for arm,v in (('arm_b',a),('reference',r)) for m in MODELS}
    pairs=[('same_subject_mask',f'arm_b:{m}',f'reference:{m}') for m in MODELS]+[('safe_comparison','arm_b:safe_trcg',f'arm_b:{m}') for m in MODELS if m!='safe_trcg']
    ks=[(fam,x,z,k) for fam,x,z in pairs for k in METRICS]
    scores={n:metric(y,p) for n,p in vectors.items()};obs=np.array([scores[x][k]-scores[z][k] for fam,x,z,k in ks]);draws=[];rng=np.random.default_rng(seed);groups=clusters(a);invalid=0
    for i in range(b):
        ix=np.concatenate([g[int(j)] for g in groups for j in rng.integers(len(g),size=len(g))]);yb=y[ix]
        if len(np.unique(yb))!=2:invalid+=1
        else:
            ms={n:metric(yb,v[ix]) for n,v in vectors.items()};draws.append([ms[x][k]-ms[z][k] for fam,x,z,k in ks])
        if progress and ((i+1)%100==0 or i+1==b):print(f'P11E_ARM_A_BOOTSTRAP {i+1}/{b}',flush=True)
    need(len(draws)>0 and len(draws)>=math.ceil(.95*b),'BOOTSTRAP_VALIDITY');d=np.asarray(draws);lo,hi=np.quantile(d,[.025,.975],axis=0);p=(1+np.sum(np.abs(d-obs)>=np.maximum(0,np.abs(obs)-1e-12),axis=0))/(len(d)+1);joint=holm(p);family=np.empty(len(p))
    for fam in ('same_subject_mask','safe_comparison'):
        ix=[i for i,k in enumerate(ks) if k[0]==fam];family[ix]=holm(p[ix])
    records=[]
    for i,(fam,x,z,k) in enumerate(ks):records.append({'family':fam,'model_a':x,'model_b':z,'metric':k,'arm_b_minus_comparator':float(obs[i]),'ci95_percentile_unadjusted':[float(lo[i]),float(hi[i])],'p_centered_bootstrap_two_sided_approx':float(p[i]),'p_holm_family':float(family[i]),'p_holm_joint_76':float(joint[i])})
    return records,len(draws),invalid

def selftest():
    from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss,log_loss
    def m(y,p):return dict(auroc=roc_auc_score(y,p),auprc=average_precision_score(y,p),brier=brier_score_loss(y,p),log_loss=log_loss(y,p,labels=[0,1]))
    rng=np.random.default_rng(7);n=36;f=np.repeat(FOLDS,12);y=np.tile([0,1,0,1],9);a={'stay_id':np.array([f's{i}' for i in range(n)]),'subject_id':np.array([f'p{i//2}' for i in range(n)]),'fold':f,'label':y,'anchor_valid':np.ones(n,int)}
    for s in SCALES:
        for k in MODELS:a[f'{s}__{k}']=rng.uniform(.05,.95,n)
        a[f'{s}__late_fusion']=(a[f'{s}__ehr']+a[f'{s}__cxr'])/2
    validate_pool(a);idx=rng.permutation(n);r=align(a,{k:v[idx] for k,v in a.items()});need(all(np.array_equal(v,r[k]) for k,v in a.items()),'SYNTHETIC_JOIN');bad={k:v.copy() for k,v in r.items()};bad['label'][0]=1-bad['label'][0]
    try:align(a,bad)
    except RuntimeError:pass
    else:raise AssertionError('identity tamper accepted')
    rec,valid,invalid=paired(a,r,m,19,7);need(len(rec)==76 and valid+invalid==19 and all(v['arm_b_minus_comparator']==0 and v['p_holm_family']==1 for v in rec if v['family']=='same_subject_mask'),'SYNTHETIC_IDENTICAL');need(np.allclose(holm([.01,.04,.03]),[.03,.06,.06]),'SYNTHETIC_HOLM');print('P11E_ARM_B_PAIRED_SELF_TEST_PASS',flush=True)

def main():
    global STAGE
    ap=argparse.ArgumentParser(allow_abbrev=False);ap.add_argument('--repo',type=Path);ap.add_argument('--downloads',type=Path);ap.add_argument('--self-test',action='store_true');a=ap.parse_args()
    if a.self_test:selftest();return
    need(a.repo is not None and a.downloads is not None,'MISSING_PATHS');repo=a.repo.resolve(strict=True);dl=a.downloads.resolve(strict=True);results=dl/'TRCG_Phase3_Results';out=results/'p11e_arm_b_paired_statistics_aggregate_v1.json';need(not out.exists() and not out.with_suffix('.partial').exists(),'OUTPUT_EXISTS');lock=results/'p11e_arm_b_paired_statistics_v1.lock'
    with lock.open('x') as fd:fd.write(str(os.getpid()))
    try:
        STAGE='aggregate_authentication';aa=load_json(pin(results/A_NAME,A_SHA));ra=reference(dl,repo);validate_aggregate(aa,True);validate_aggregate(ra,False)
        STAGE='sealed_prediction_authentication';apath=repo/'phase3_p11e_arm_b_v1/private_outer_evaluation_v1/pooled_seed_mean.npz';rpath=repo/'p4e1/generated/corrected-availability-v1/stage4-outer-evaluation-v1/pooled_seed_mean.npz';av=load_pool(apath,aa['pooled_prediction_sha256']);rv=load_pool(rpath,ra['pooled_prediction_sha256']);validate_pool(av,POP);validate_pool(rv,POP);rv=align(av,rv)
        STAGE='negative_controls'
        unaffected=('ehr','cxr','frozen_mlp','attention','medfuse_style','late_fusion')
        need(all(np.array_equal(av[f'{s}__{m}'],rv[f'{s}__{m}']) for m in unaffected for s in SCALES),'UNEXPECTED_UNCHANGED_MODEL_DRIFT')
        STAGE='metric_parity';metric=metric_api(repo);parity=reproduce(av,aa,metric)+reproduce(rv,ra,metric);print(f'P11E_ARM_B_PAIRED_PREFLIGHT_PASS metric_checks={parity}',flush=True)
        STAGE='paired_bootstrap';rec,n,invalid=paired(av,rv,metric,progress=True)
        STAGE='final_authentication';pin(apath,aa['pooled_prediction_sha256']);pin(rpath,ra['pooled_prediction_sha256']);pin(results/A_NAME,A_SHA);pin(repo/'p4/evaluation_statistics.py',METRIC_SHA);need(reference(dl,repo)==ra,'REFERENCE_CHANGED')
        res={'status':'COMPLETE','aggregate_only':True,'scope':'retrospective_development_outer_paired_sensitivity','arm_b_outer_sha256':A_SHA,'reference_outer_sha256':R_SHA,'arm_b_prediction_sha256':aa['pooled_prediction_sha256'],'reference_prediction_sha256':ra['pooled_prediction_sha256'],'metric_source_sha256':METRIC_SHA,'runner_sha256':sha(__file__),'population':POP,'metric_parity_checks':parity,'bootstrap':{'requested':B,'valid':n,'invalid_single_class':invalid,'seed':SEED,'sampling':'paired subject clusters stratified by outer fold; fixed predictions; all stays for sampled subject','scale':'calibrated','families':{'same_subject_mask':40,'safe_comparison':36},'joint_family_size':76},'comparisons':rec,'cxr_raw_probability_max_abs_difference':float(np.max(np.abs(av['raw__cxr']-rv['raw__cxr']))),'cxr_calibrated_probability_max_abs_difference':float(np.max(np.abs(av['calibrated__cxr']-rv['calibrated__cxr']))),'training':False,'inference':False,'calibration_refit':False,'historical_holdout_access':False,'limitations':['Post-hoc retrospective development masking sensitivity, not independent validation.','Paired bootstrap conditional on fitted models, not training-seed uncertainty.','Percentile confidence intervals are unadjusted; Holm-adjusted p-values reported within each family and jointly.','No equivalence margin specified; non-significance does not establish equivalence.','Alignment and dependent fusion training are repeated as part of the specified mask-only intervention; this is not an estimate of pure numerical loss sensitivity.']}
        tmp=out.with_suffix('.partial')
        with tmp.open('x',encoding='utf-8') as fd:json.dump(res,fd,indent=2,sort_keys=True,allow_nan=False);fd.write('\n');fd.flush();os.fsync(fd.fileno())
        need(not out.exists(),'OUTPUT_EXISTS');os.replace(tmp,out);print('UPLOAD: '+str(out),flush=True)
    finally:lock.unlink()
if __name__=='__main__':
    try:main()
    except Exception as e:
        tag=str(e);print(json.dumps({'status':'STOPPED','stage':STAGE,'exception':type(e).__name__,'category':tag if isinstance(e,RuntimeError) and tag.replace('_','').isalnum() and tag.isupper() else 'LOCAL_CHECK_FAILED','frames':[{'file':Path(x.filename).name,'line':x.lineno,'function':x.name} for x in traceback.extract_tb(e.__traceback__)[-5:]]}),file=sys.stderr);sys.exit(1)
