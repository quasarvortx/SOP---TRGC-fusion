"""Conditional, internal P14 analysis of an independently authenticated local export."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from analysis import corr, losses, metrics, METRICS, paired, holm, cluster_indices, discrimination_batches, summary
from stages import GRID, sha, save, arrays, require

CELLS=('null','c','a','ac','q','cq','aq','acq')
FIELDS=('stay_id','subject_id','label','anchor_valid','change_available','change','image_age','post_count','coverage')

def analyze(manifest,digest):
    require(sha(manifest)==digest,'MANIFEST_PIN')
    record=json.loads(manifest.read_bytes())
    require(record['scope']=='retrospective_development_outer' and record['scale']=='frozen_calibrated_probability','FACTORIAL_SCOPE')
    require(all(record.get(k) for k in ('lineage','feature_definitions','checkpoint_lineage','calibrator_lineage','role_membership_proof','loss_definition','parameter_allocation')),'PROVENANCE_FIELDS')
    rows={(r['fold'],r['seed']):r for r in record['runs']}
    require(len(record['runs'])==len(rows)==9 and set(rows)==set(GRID),'FACTORIAL_GRID')
    parts=[];seen=set();stays=set();context_associations=[]
    for f in (2,3,4):
        seeds=[]
        for s in (42,43,44):
            r=rows[f,s];p=(manifest.parent/r['npz']).resolve()
            require(p.is_relative_to(manifest.parent.resolve()) and sha(p)==r['sha256'],'FACTORIAL_PAYLOAD')
            z=arrays(p);n=len(z['label'])
            require(all(z[k].shape==(n,) for k in (*FIELDS,*CELLS)) and len(set(z['stay_id']))==n,'ROW_INVENTORY')
            require(all(np.isin(z[k],[0,1]).all() for k in ('label','anchor_valid','change_available')),'BINARY_FLAGS')
            require(all(np.isfinite(z[k]).all() and ((z[k]>=0)&(z[k]<=1)).all() for k in (*CELLS,'coverage')),'PROBABILITY_OR_COVERAGE')
            have=z['change_available'].astype(bool)
            require(np.isfinite(z['change'][have]).all() and np.isfinite(z['post_count']).all() and (z['post_count']>=0).all() and ((z['image_age']>=0)&(z['image_age']<=48)).all(),'FEATURE_DOMAIN')
            context_associations.append(dict(fold=f,seed=s,available=int(have.sum()),invalid_anchors=int((z['anchor_valid']==0).sum()),change_vs={k:corr(z['change'][have],z[k][have]) for k in ('image_age','post_count','coverage')}))
            if seeds:
                require(all(np.array_equal(z[k],seeds[0][k]) for k in ('stay_id','subject_id','label','anchor_valid')),'CONTEXT_ORDER')
            seeds.append(z)
        b={k:seeds[0][k] for k in ('stay_id','subject_id','label')}
        require(not set(b['subject_id'])&seen and not set(b['stay_id'])&stays,'FOLD_LEAKAGE')
        seen.update(b['subject_id']);stays.update(b['stay_id'])
        b.update({k:np.mean([z[k] for z in seeds],axis=0) for k in CELLS});b['fold']=np.full(len(b['label']),f);parts.append(b)
    d={k:np.concatenate([z[k] for z in parts]) for k in parts[0]}
    y=d['label']; ids=d['subject_id'];fold=d['fold']
    w=np.array([np.bincount(ix,minlength=len(y)) for ix in cluster_indices(ids,fold)],dtype=np.int32)
    results=[]
    for off,on in zip(CELLS[::2],CELLS[1::2]):
        point=metrics(y,d[on])-metrics(y,d[off])
        rank=discrimination_batches(y,d[on],w)-discrimination_batches(y,d[off],w)
        boots=list(rank.T)
        for a,b in zip(losses(y,d[on]),losses(y,d[off])):
            boots.append((w@(a-b))/w.sum(1))
        for i,boot in enumerate(boots):
            boot=boot[np.isfinite(boot)]
            require(len(boot)>0,'UNESTIMABLE_CONTRAST')
            results.append(dict(off=off,on=on,metric=METRICS[i],on_minus_off=point[i],ci95=np.quantile(boot,[.025,.975]).tolist(),p=(1+int((abs(boot-point[i])>=abs(point[i])).sum()))/(1+len(boot))))
    for r,q in zip(results,holm([r['p'] for r in results])):r['p_holm']=q
    return dict(status='INTERNAL_COMPLETE',manifest_sha256=digest,contexts=context_associations,comparisons=results,cell_metrics={k:{m:float(v) if np.isfinite(v) else None for m,v in zip(METRICS,metrics(y,d[k]))} for k in CELLS})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--expected-sha256',required=True)
    a=p.parse_args()
    save(a.manifest.parent/'p14_detail_internal.json',analyze(a.manifest,a.expected_sha256))
    print('P14_DETAIL_INTERNAL_COMPLETE')
