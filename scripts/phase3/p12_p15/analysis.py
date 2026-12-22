"""Analysis tables. IDs, predictions, and donor assignments stay on the executing machine."""
import csv
import io
import itertools
import zipfile
import hashlib
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
from stages import MODELS, GRID, pooled, require, read, sha, arrays, SEED

METRICS=('auroc','average_precision','brier','log_loss','calibration_intercept','calibration_slope')
MECH=('gamma','cxr_reliability','ehr_reliability','effective','residual_norm','gated_residual_norm','logit_correction','absolute_logit_correction')

def losses(y,p):
    q=np.clip(p,1e-7,1-1e-7)
    return (p-y)**2,-y*np.log(q)-(1-y)*np.log1p(-q)

def metrics(y,p):
    b,l=losses(y,p)
    auc=ap=intercept=slope=np.nan
    if np.unique(y).size==2:
        auc=roc_auc_score(y,p);ap=average_precision_score(y,p)
        x=logit(np.clip(p,1e-7,1-1e-7))
        if np.ptp(x)>1e-10 and x[y==1].min()<x[y==0].max() and x[y==0].min()<x[y==1].max():
            def objective(v):
                z=v[0]+v[1]*x
                d=expit(z)-y
                return np.mean(np.logaddexp(0,z)-y*z),np.array([d.mean(),np.mean(d*x)])
            fit=minimize(objective,[0.,1.],jac=True,method='BFGS')
            if fit.success:intercept,slope=fit.x
    return np.array([auc,ap,b.mean(),l.mean(),intercept,slope])

def summary(v):
    a=np.asarray(v);a=a[np.isfinite(a)]
    if not len(a):return {'estimable':0}
    return dict(estimable=len(a),mean=float(a.mean()),sd=float(a.std(ddof=1)) if len(a)>1 else None,q025_median_q975=np.quantile(a,[.025,.5,.975]).tolist())

BOOTSTRAP=1999

def cluster_indices(ids,fold):
    rng=np.random.default_rng(SEED+1)
    groups=[]
    for f in np.unique(fold):
        ix=np.flatnonzero(fold==f)
        groups.append([ix[ids[ix]==u] for u in np.unique(ids[ix])])
    for _ in range(BOOTSTRAP):
        yield np.concatenate([g[j] for g in groups for j in rng.integers(len(g),size=len(g))])

def paired(d,ids,fold):
    d=np.asarray(d)
    point=d.mean(axis=0)
    boot=np.array([d[ix].mean(axis=0) for ix in cluster_indices(ids,fold)])
    p=(1+(np.abs(boot-point)>=np.abs(point)).sum(axis=0))/(len(boot)+1)
    return point,np.quantile(boot,[.025,.975],axis=0).T,p

def holm(values):
    order=np.argsort(values)
    q=np.empty(len(order))
    q[order]=np.minimum(1,np.maximum.accumulate(np.asarray(values)[order]*np.arange(len(order),0,-1)))
    return q

def checked_scores(a,f,s,scope,cond):
    name=f'scores_{f}_{s}_{scope}_{cond}.npz'
    return arrays(a.work/name)

def load_condition(a,scope,cond,mechanism=False):
    z=pooled(a)
    parts=[]; metadata=[]
    for f in (2,3,4):
        running=None
        for s in (42,43,44):
            b=checked_scores(a,f,s,scope,cond)
            ix=b['ix']
            if s==42:
                baseix=ix; age=b['age'];coverage=b['coverage']
            else:
                require(np.array_equal(ix,baseix) and np.array_equal(age,b['age']) and np.array_equal(coverage,b['coverage']),'SEED_ALIGNMENT')
            data=b['mechanism' if mechanism else 'p']
            if running is None:running=data.astype(np.float64)
            else:running+=data
        parts.append(running/3)
        metadata.append({**{k:z[k][z['fold']==f][ix] for k in ('label','subject_id','fold','anchor_valid')},'age':age,'coverage':coverage})
    return np.concatenate(parts,axis=1 if mechanism else 2),{k:np.concatenate([b[k] for b in metadata]) for k in metadata[0]}

def p12(a):
    rows=[];tests=[]
    for scope,cond in itertools.product(('primary','full'),('random','age_matched')):
        p,m=load_condition(a,scope,cond)
        y=m['label']; require(np.all(p[:,0]==p[0,0]),'EHR_INVARIANCE')
        differences=[]
        for j,model in enumerate(MODELS):
            own=metrics(y,p[0,j]);draw=np.array([metrics(y,v) for v in p[1:,j]])
            effect=(draw[:,:4]-own[:4])*np.array([-1,-1,1,1])
            rows.append(dict(support=scope,condition=cond,model=model,own=dict(zip(METRICS,[float(x) if np.isfinite(x) else None for x in own])),shuffled={k:summary(draw[:,i]) for i,k in enumerate(METRICS)},own_advantage={k:summary(effect[:,i]) for i,k in enumerate(METRICS[:4])}))
            differences.append(((p[1:,j]-y)**2).mean(0)-(p[0,j]-y)**2)
        if scope=='primary':
            rows[-len(MODELS)+MODELS.index('safe_trcg')]['conditional_bootstrap']=uncertainty(y,p[0,2],p[1:,2],m['subject_id'],m['fold'])
            safe=MODELS.index('safe_trcg')
            contrasts=[('safe_own_advantage',differences[safe]),('safe_own_vs_ehr',(p[0,0]-y)**2-(p[0,safe]-y)**2)]
            for j in (3,4,5,6):
                contrasts.append(('safe_minus_'+MODELS[j]+'_degradation',differences[safe]-differences[j]))
            # Own vs EHR has identical inputs across conditions. It enters the family once.
            if cond=='age_matched':contrasts.pop(1)
            point,ci,pv=paired(np.column_stack([x for _,x in contrasts]),m['subject_id'],m['fold'])
            for j,(name,_) in enumerate(contrasts):
                tests.append(dict(condition=cond,contrast=name,brier_difference=point[j],ci95=ci[j].tolist(),p=pv[j]))
    for r,q in zip(tests,holm([r['p'] for r in tests])):r['p_holm']=q
    return dict(status='PASS',conditional_recipient_cluster_inference=tests,descriptive_assignment_results=rows)

def corr(x,y):
    if len(x)<3 or np.ptp(x)==0 or np.ptp(y)==0:return None
    return dict(pearson=float(np.corrcoef(x,y)[0,1]),spearman=float(spearmanr(x,y).statistic))

def p13(a):
    rows=[];contexts=[]
    for cond in ('random','age_matched'):
        mech,m=load_condition(a,'full',cond,True)
        p,_=load_condition(a,'full',cond)
        y=m['label']; ix=MODELS.index('safe_trcg')
        for drawset,idx in [('own',slice(0,1)),('substituted',slice(1,None))]:
            selected=mech[idx]
            delta=((p[idx,0]-y)**2-(p[idx,ix]-y)**2).mean(0)
            error=np.abs(p[idx,ix]-y).mean(0)
            effective=selected[:,:,3].mean(0)
            rho=corr(effective,delta)
            if rho is not None:
                samples=[corr(effective[t],delta[t]) for t in cluster_indices(m['subject_id'],m['fold'])]
                rows.append(dict(condition=cond,images=drawset,association='effective_gate_vs_brier_gain',estimate=rho,bootstrap={k:summary([u[k] for u in samples if u is not None]) for k in ('pearson','spearman')}))
            for group,mask in groups(m):
                if not reportable(y,mask,m['subject_id']):continue
                for j,name in enumerate(MECH):
                    v=selected[:,:,j][:,mask]
                    counts,edges=np.histogram(v,bins=10,range=(0.,1.) if j<4 else None)
                    rows.append(dict(histogram_counts=counts.tolist(),histogram_edges=edges.tolist(),condition=cond,images=drawset,stratum=group,field=name,distribution=summary(v),fraction_near_zero=float((np.abs(v)<1e-6).mean()),fraction_near_one=float((v>.99).mean()) if j<4 else None,association_with_brier_gain=corr(v.mean(0),delta[mask]),association_with_absolute_error=corr(v.mean(0),error[mask])))
        # Paired change in each mechanism, averaged over maps within recipient.
        d=mech[1:].mean(0)-mech[0]
        pt,ci,_=paired(d,m['subject_id'],m['fold'])
        for f,s in GRID:
            b=checked_scores(a,f,s,'full',cond)['mechanism']
            contexts.append(dict(fold=f,seed=s,condition=cond,own_means=b[0].mean(0).tolist(),substituted_means=b[1:].mean(axis=(0,1)).tolist()))
        rows.append(dict(condition=cond,paired_mean_changes={n:dict(delta=pt[i],ci95=ci[i].tolist()) for i,n in enumerate(MECH)}))
    return dict(status='PASS',fields=MECH,context_means=contexts,seed_mean_records=rows)

def groups(m):
    v=m['anchor_valid'].astype(bool)
    yield 'all',np.ones(len(v),bool)
    yield 'anchor_valid',v
    yield 'anchor_invalid',~v
    for low,high in ((0,12),(12,24),(24,36),(36,49)):
        yield f'image_age_{low}_to_{min(high,48)}h',(m['age']>=low)&(m['age']<high)
    yield 'under_half_variables_observed',m['coverage']<.5
    yield 'at_least_half_variables_observed',m['coverage']>=.5

def reportable(y,mask,ids):
    return len(np.unique(ids[mask]))>=30 and y[mask].sum()>=10 and (1-y[mask]).sum()>=10

def p15(a):
    p,m=load_condition(a,'full','random');p=p[0]; y=m['label']; safe=MODELS.index('safe_trcg')
    groupspec=list(groups(m))
    for lo,hi in ((0,.1),(.1,.2),(.2,1.01)):
        groupspec.append((f'ehr_risk_{lo}_{min(1,hi)}',(p[0]>=lo)&(p[0]<hi)))
    rows=[];interactions=[]
    for j in (0,3,4,5):
        d=(p[j]-y)**2-(p[safe]-y)**2
        for name,mask in groupspec:
            if not reportable(y,mask,m['subject_id']):
                rows.append(dict(comparator=MODELS[j],stratum=name,status='SUPPRESSED'));continue
            tbl={}
            for model in (j,safe):
                vals=metrics(y[mask],p[model,mask])
                tbl[MODELS[model]]={k:float(v) if np.isfinite(v) else None for k,v in zip(METRICS,vals)}
            pt,ci,pv=paired(d[mask,None],m['subject_id'][mask],m['fold'][mask])
            weights=np.array([np.bincount(x,minlength=int(mask.sum())) for x in cluster_indices(m['subject_id'][mask],m['fold'][mask])],dtype=np.int32)
            rank_gain=discrimination_batches(y[mask],p[safe,mask],weights)-discrimination_batches(y[mask],p[j,mask],weights)
            log_gain=losses(y[mask],p[j,mask])[1]-losses(y[mask],p[safe,mask])[1]
            intervals={k:summary(rank_gain[:,i]) for i,k in enumerate(METRICS[:2])}
            intervals['log_loss']=summary((weights@log_gain)/weights.sum(1))
            rows.append(dict(comparator=MODELS[j],stratum=name,other_metric_gain_bootstrap=intervals,stays=int(mask.sum()),subjects=len(np.unique(m['subject_id'][mask])),deaths=int(y[mask].sum()),metrics=tbl,brier_gain=pt[0],ci95=ci[0].tolist(),improved=int((d[mask]>1e-12).sum()),worsened=int((d[mask]<-1e-12).sum()),tied=int((abs(d[mask])<=1e-12).sum())))
        for name,mask in [('coverage',m['coverage']<.5),('older_image',m['age']>=24),('invalid_anchor',m['anchor_valid']==0)]:
            if not all(reportable(y,k,m['subject_id']) for k in (mask,~mask)):continue
            def effect(ix):
                g=mask[ix];return d[ix][g].mean()-d[ix][~g].mean() if g.any() and (~g).any() else np.nan
            pt=effect(np.arange(len(y)))
            boots=np.array([effect(ix) for ix in cluster_indices(m['subject_id'],m['fold'])]);boots=boots[np.isfinite(boots)]
            interactions.append(dict(comparator=MODELS[j],stratum=name,brier_interaction=pt,ci95=np.quantile(boots,[.025,.975]).tolist(),p=(1+int((abs(boots-pt)>=abs(pt)).sum()))/(1+len(boots))))
    for r,q in zip(interactions,holm([r['p'] for r in interactions])):r['p_holm']=q
    return dict(status='PASS',subgroups=rows,interactions=interactions,unavailable=['patient chronological age','validated baseline severity'])

def p14(a):
    name='INTERNAL_ONLY_clinical_change_metrics.csv'
    candidates={hashlib.sha256(p.read_bytes()).hexdigest():p.read_bytes() for p in a.dl.rglob(name)}
    for pattern in ('*P9B*EVIDENCE*.zip','*P10*MASTER*.zip'):
        for p in a.dl.rglob(pattern):
            with zipfile.ZipFile(p) as z:
                for info in z.infolist():
                    if Path(info.filename).name==name:
                        data=z.read(info);candidates[hashlib.sha256(data).hexdigest()]=data
    if len(candidates)!=1:return dict(status='EVIDENCE_REVIEW_REQUIRED',distinct_candidate_files=len(candidates))
    digest,data=next(iter(candidates.items()))
    reader=csv.DictReader(io.StringIO(data.decode('utf-8-sig')))
    rows=list(reader); cols=reader.fieldnames or []
    key=next((k for k in ('variant','cell','model','configuration') if k in cols),None)
    if not key or not {'fold','seed'}.issubset(cols):
        return dict(status='CONTEXT_LEVEL_EVIDENCE_REQUIRED',columns=cols,source_sha256=digest)
    grid={};variants=('null','c','a','ac','q','cq','aq','acq')
    for r in rows:
        variant=r[key].lower().removeprefix('p4_')
        if variant not in variants:continue
        k=int(r['fold']),int(r['seed']),variant
        require(k not in grid,'AMBIGUOUS_LEGACY_CONTEXT');grid[k]=r
    if set(grid)!={(f,s,v) for f,s in GRID for v in variants}:
        return dict(status='CONTEXT_LEVEL_EVIDENCE_REQUIRED',found_cells=len(grid),source_sha256=digest)
    contrasts=[]
    for met in ('auroc','auprc','brier','log_loss','calibration_slope','calibration_intercept'):
        if met not in cols:continue
        for off,on in zip(variants[::2],variants[1::2]):
            d=[float(grid[f,s,on][met])-float(grid[f,s,off][met]) for f,s in GRID]
            require(np.isfinite(d).all(),'LEGACY_NONFINITE')
            contrasts.append(dict(metric=met,off=off,on=on,change_on_minus_off_by_context=d,mean=float(np.mean(d))))
    return dict(status='INTERNAL_DESCRIPTIVE_COMPLETE' if contrasts else 'METRIC_SCHEMA_REVIEW_REQUIRED',source_sha256=digest,grid=GRID,cell_count=72,contrasts=contrasts,publication_release='unresolved',corrected_lineage='unverified')

def discrimination_batches(y,p,w):
    """Exact weighted AUROC/AP with ties, one ranking and many cluster resamples."""
    order=np.argsort(-p,kind='stable')
    yy=y[order]
    ends=np.r_[np.flatnonzero(np.diff(p[order])),len(y)-1]
    out=[]
    for chunk in np.array_split(w, max(1,(len(w)+63)//64)):
        weights=chunk[:,order]
        pos=np.cumsum(weights*yy,axis=1)[:,ends]
        neg=np.cumsum(weights*(1-yy),axis=1)[:,ends]
        dp=np.diff(pos,axis=1,prepend=0);dn=np.diff(neg,axis=1,prepend=0)
        with np.errstate(invalid='ignore',divide='ignore'):
            precision=np.divide(pos,pos+neg,out=np.zeros(pos.shape,float),where=pos+neg>0)
            ap=(precision*dp).sum(1)/pos[:,-1]
            auc=((pos-.5*dp)*dn).sum(1)/(pos[:,-1]*neg[:,-1])
        out.append(np.column_stack([auc,ap]))
    return np.concatenate(out)

def uncertainty(y,own,subs,ids,fold):
    # The first seeded map supplies a prespecified paired rank-metric sensitivity.
    w=np.array([np.bincount(ix,minlength=len(y)) for ix in cluster_indices(ids,fold)],dtype=np.int32)
    a=discrimination_batches(y,own,w);b=discrimination_batches(y,subs[0],w)
    d=a-b
    intervals={name:summary(d[:,i]) for i,name in enumerate(METRICS[:2])}
    for name,original,perturbed in zip(METRICS[2:4],losses(y,own),losses(y,subs)):
        delta=perturbed.mean(0)-original
        intervals[name]=summary((w@delta)/w.sum(1))
    return intervals

def draft_report(a):
    from stages import atomic
    p12doc=read(a.results/'p12.json');p13doc=read(a.results/'p13.json');p15doc=read(a.results/'p15.json')
    lines=['# TRCG development outer-fold analysis','',
           'Retrospective development evaluation, folds 2–4, seeds 42–44. The full cohort includes 2,944 stays from 2,648 subjects with 442 deaths. Primary matched support contains 2,904 valid-anchor stays.','',
           '## P12. CXR substitution','','Positive own-image Brier advantage means lower error using the recipient image. Intervals condition on the fitted models and donor maps.','',
           '| Condition | Contrast | Difference | 95% interval | Holm p |','|---|---|---:|---:|---:|']
    for r in p12doc['conditional_recipient_cluster_inference']:
        lo,hi=r['ci95']
        lines.append(f"| {r['condition']} | {r['contrast']} | {r['brier_difference']:.5f} | [{lo:.5f}, {hi:.5f}] | {r['p_holm']:.4g} |")
    lines+=['','## P13. Effective image contribution','']
    for r in p13doc['seed_mean_records']:
        if 'paired_mean_changes' in r:
            g=r['paired_mean_changes']['effective']
            lines.append(f"- {r['condition']}: mean change in effective gate {g['delta']:.5f}, 95% interval [{g['ci95'][0]:.5f}, {g['ci95'][1]:.5f}].")
    lines+=['','## P15. Exploratory subgroup interactions','','Effects are differences in SafeTRCG Brier gain between the named group and its complement.','']
    for r in p15doc['interactions']:
        lines.append(f"- {r['stratum']} versus complement, relative to {r['comparator']}: {r['brier_interaction']:.5f}, adjusted p {r['p_holm']:.4g}.")
    lines+=['','## Scope','','Clinical-change evidence remains internal. Missing-image cases require their own cohort. Historical validation/test calculations, external validation and prospective inference are outside these results.']
    atomic(a.results/'development_report.md',lambda f:f.write(('\n'.join(lines)+'\n').encode()))
