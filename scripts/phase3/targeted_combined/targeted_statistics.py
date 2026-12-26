"""Aggregate-only analyses of private, authenticated outer score exports.

Input contract (created by future verified refit/export adapter, not hand-edited):
  before/after: stay_id,subject_id,fold,label (all aligned), p shape (3,5,N)
  substitution: same identity arrays, p shape (3,201,5,N), condition
  models array exactly MODELS; seeds [42,43,44]. Scores are calibrated probabilities.
"""
import argparse, json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from scipy.optimize import linear_sum_assignment
MODELS=('ehr','safe_trcg','frozen_mlp','p4_null_w','p4_a_w')
METRICS=('AUROC','AUPRC','Brier','LogLoss')
FOLDS=(2,3,4);SEEDS=(42,43,44);DRAWS=200;SEED=20261219;B=1999
def need(b,s):
    if not b:raise RuntimeError(s)
def load(p,sub=False):
    with np.load(p,allow_pickle=False) as z:q={k:z[k] for k in z.files}
    need(set(('stay_id','subject_id','label','fold','p','models','seeds'))<=set(q),'SCORE_SCHEMA')
    need(tuple(q['models'])==MODELS and tuple(q['seeds'])==SEEDS,'MODEL_OR_SEED_ORDER')
    n=len(q['label']);need(all(q[k].shape==(n,) for k in ('stay_id','subject_id','fold','label')),'IDENTITY_SHAPE')
    need(len(set(q['stay_id']))==n and set(q['fold'])==set(FOLDS) and set(q['label'])=={0,1},'SUPPORT')
    need(all(len(set(q['fold'][q['subject_id']==u]))==1 for u in set(q['subject_id'])),'OUTER_PATIENT_OVERLAP')
    want=(3,201,5,n) if sub else (3,5,n)
    need(q['p'].shape==want and np.isfinite(q['p']).all() and ((q['p']>=0)&(q['p']<=1)).all(),'SCORE_VALUES')
    return q
def same(a,b):
    need(all(np.array_equal(a[k],b[k]) for k in ('stay_id','subject_id','fold','label','models','seeds')),'PAIRED_IDENTITY_MISMATCH')
def metrics(y,p):
    q=np.clip(p,1e-7,1-1e-7)
    return np.array([roc_auc_score(y,p),average_precision_score(y,p),np.mean((p-y)**2),np.mean(-y*np.log(q)-(1-y)*np.log1p(-q))])
def clusters(ids,fold,b=B):
    rng=np.random.default_rng(SEED+1)
    groups=[]
    for f in FOLDS:
        ix=np.flatnonzero(fold==f);groups.append([ix[ids[ix]==u] for u in np.unique(ids[ix])])
    for _ in range(b):
        yield np.concatenate([g[j] for g in groups for j in rng.integers(len(g),size=len(g))])
def holm(p):
    p=np.asarray(p);order=np.argsort(p);q=np.empty(len(p));q[order]=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)));return q
def inference(point,boot):
    boot=np.asarray(boot);need(len(boot)>=int(.95*B),'BOOTSTRAP_ESTIMABILITY')
    ci=np.quantile(boot,[.025,.975],axis=0);p=(1+np.sum(np.abs(boot-point)>=np.abs(point),axis=0))/(len(boot)+1)
    return ci,p
def before_after(a,b):
    same(a,b);y=a['label'];pa=a['p'].astype(float).mean(0);pb=b['p'].astype(float).mean(0)
    ma=np.array([metrics(y,p) for p in pa]);mb=np.array([metrics(y,p) for p in pb]);point=mb-ma
    boot=[]
    for i in clusters(a['subject_id'],a['fold']):
        if len(set(y[i]))<2:continue
        boot.append(np.array([metrics(y[i],p[i]) for p in pb])-np.array([metrics(y[i],p[i]) for p in pa]))
    ci,p=inference(point,boot);adj=holm(p.ravel()).reshape(5,4)
    return {'support_stays':len(y),'patient_clusters':len(set(a['subject_id'])),'bootstrap_replicates':len(boot),'family':'20 pre/post model-metric contrasts; Holm','effect':'after minus before','rows':[{'model':m,'metric':v,'before':float(ma[j,k]),'after':float(mb[j,k]),'difference':float(point[j,k]),'ci95':ci[:,j,k].tolist(),'p':float(p[j,k]),'p_holm':float(adj[j,k])} for j,m in enumerate(MODELS) for k,v in enumerate(METRICS)]}
def substitution(a,b):
    same(a,b);y=a['label'];tests=[];descriptive=[]
    own_a=a['p'][:,0].astype(float).mean(0);own_b=b['p'][:,0].astype(float).mean(0)
    need(np.array_equal(own_a,own_b),'MATCHED_CONDITION_MISMATCH')
    columns=[(own_a[0]-y)**2-(own_a[1]-y)**2];names=['matched_EHR_minus_SafeTRCG_Brier']
    for cond,q in [('random',a),('age_matched',b)]:
        arr=q['p'].astype(float).mean(0)
        need(np.array_equal(q['p'][:,:,0,:],np.broadcast_to(q['p'][:,0:1,0,:],q['p'][:,:,0,:].shape)),'EHR_SUBSTITUTION_INVARIANCE')
        d=((arr[1:]-y)**2).mean(0)-(arr[0]-y)**2
        columns.append(d[1]);names.append(cond+'|SafeTRCG_deterioration')
        for j in (2,3,4):
            columns.append(d[1]-d[j]);names.append(cond+'|SafeTRCG_minus_'+MODELS[j]+'_deterioration')
        for j,m in enumerate(MODELS):
            base=metrics(y,arr[0,j]);draw=np.array([metrics(y,p) for p in arr[1:,j]])
            descriptive.append({'condition':cond,'model':m,'matched':dict(zip(METRICS,base.tolist())),'mean_substituted':dict(zip(METRICS,draw.mean(0).tolist())),'brier_deterioration':float(d[j].mean()),'donor_draw_brier_quantiles':np.quantile(draw[:,2]-base[2],[.025,.5,.975]).tolist()})
    d=np.column_stack(columns);point=d.mean(0);boot=np.asarray([d[i].mean(0) for i in clusters(a['subject_id'],a['fold'])]);ci,p=inference(point,boot);adj=holm(p)
    return {'support_stays':len(y),'patient_clusters':len(set(a['subject_id'])),'donor_draws_per_condition':DRAWS,'family':'9 prespecified Brier contrasts; Holm','inference':'conditional on donor assignments; patient clusters resampled within fold','descriptive':descriptive,'tests':[{'contrast':n,'difference':float(point[j]),'ci95':ci[:,j].tolist(),'p':float(p[j]),'p_holm':float(adj[j])} for j,n in enumerate(names)]}
def donor_maps(subject,age,valid,fold,condition,old=None):
    # Local indices within original ordered outer fold. Never move recipients between folds.
    ix=np.flatnonzero(valid);need(len(ix)>1,'NO_COMMON_SUPPORT')
    ok=subject[ix,None]!=subject[None,ix];need(condition in ('random','age_matched'),'CONDITION')
    if condition=='age_matched':ok&=np.abs(age[ix,None]-age[None,ix])<=2
    if old is not None:
        need(np.array_equal(old['recipients'],ix),'OLD_MAP_SUPPORT')
        d=old['donors'];need(d.shape==(DRAWS,len(ix)),'MAP_SHAPE')
    else:
        maps=[]
        for j in range(DRAWS):
            rng=np.random.default_rng([SEED,fold,0,int(condition=='age_matched'),j]);cost=rng.random(ok.shape);cost[~ok]=np.inf
            try:r,c=linear_sum_assignment(cost)
            except ValueError:raise RuntimeError('INFEASIBLE_COMMON_SUPPORT') from None
            need(np.array_equal(r,np.arange(len(ix))) and ok[r,c].all(),'INVALID_DONOR')
            maps.append(ix[c])
        d=np.array(maps,dtype=np.int32)
    for donors in d:
        need(set(donors)==set(ix) and np.all(subject[donors]!=subject[ix]),'DONOR_BIJECTION')
        if condition=='age_matched':need(np.all(np.abs(age[donors]-age[ix])<=2),'CALIPER')
    return {'recipients':ix,'donors':d}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['before-after','substitution']);p.add_argument('--a',type=Path,required=True);p.add_argument('--b',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    # Only run on inputs checked and bound by the future refit/export adapter.
    q=load(a.a,a.mode=='substitution');r=load(a.b,a.mode=='substitution');out=(before_after if a.mode=='before-after' else substitution)(q,r)
    with a.output.open('x',encoding='utf-8') as f:json.dump(out,f,indent=2,allow_nan=False)
