"""Local, one-stage-at-a-time analysis of retrospective development outer folds."""
import argparse
import hashlib
import io
import json
import os
import sqlite3
import sys
import tempfile
import zipfile
from contextlib import closing
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

HERE = Path(__file__).resolve().parent
GRID = [(f,s) for f in (2,3,4) for s in (42,43,44)]
POOL = 'e1f70fa062917db600e34f3bef4703cfb52d34ff3f69505f4649c551d0268a4e'
REFERENCE = '5025a979a6311e65dc03f1a8e734ab9ed979f5b542009135693cea26ed9ba1b9'
MODELS = ('ehr','cxr','safe_trcg','frozen_mlp','p4_null_w','p4_a_w','attention')
DRAWS = 200
CALIPER = 2.0
SEED = 20261219

def require(value, reason):
    if not value:
        raise ValueError(reason)

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(4<<20),b''):
            h.update(block)
    return h.hexdigest()

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def atomic(path, writer):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as tmp:
        try:
            writer(tmp)
        except BaseException:
            tmp.close()
            os.unlink(tmp.name)
            raise
    os.replace(tmp.name,path)

def save(path, data):
    atomic(path,lambda f:f.write(json.dumps(data,indent=2,allow_nan=False).encode()))

def archive(path, **data):
    atomic(path,lambda f:np.savez_compressed(f,**data))

def arrays(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}

def pooled(a):
    p=a.outer/'pooled_seed_mean.npz'
    require(sha(p)==POOL,'REFERENCE_POOLED_HASH')
    z=arrays(p)
    require((len(z['label']),len(set(z['subject_id'])),int(z['label'].sum()),int((z['anchor_valid']==0).sum()))==(2944,2648,442,40),'REFERENCE_POPULATION')
    return z

def fold_data(a,f,z):
    from contextlib import closing
    db=a.base/'ehr-tensors-v1'/f'fold{f}'/'tensors.sqlite3'
    runs=read(HERE/'reference_runs.json')['runs']
    require({r['fold_tensor_database_sha256'] for r in runs if r['fold']==f}=={sha(db)},'TENSOR_DB_HASH')
    require(not any(Path(str(db)+tail).exists() for tail in ('-wal','-journal','-shm')),'SQLITE_SIDECAR')
    with closing(sqlite3.connect(db.as_uri()+'?mode=ro&immutable=1',uri=True)) as c:
        rows=c.execute("SELECT stay_id,subject_id,label,anchor_valid,cxr_elapsed_num,cxr_elapsed_den FROM tensors WHERE role=? ORDER BY ordinal",('outer_evaluation',)).fetchall()
    mask=z['fold']==f
    for j,k in enumerate(('stay_id','subject_id','label','anchor_valid')):
        require(np.array_equal(np.asarray([r[j] for r in rows]),z[k][mask]),'REFERENCE_ORDER_'+k)
    age=np.array([float((172800-Fraction(int(r[4]),int(r[5])))/3600) for r in rows],np.float32)
    require(np.isfinite(age).all() and ((age>=0)&(age<=48)).all(),'IMAGE_AGE')
    return z['subject_id'][mask],age,z['anchor_valid'][mask].astype(bool)

def allowed(subject,age,matched):
    ok=subject[:,None]!=subject[None,:]
    if matched:
        ok &= np.abs(age[:,None]-age[None,:])<=CALIPER
    return ok

def feasibility(a):
    z=pooled(a)
    report=[]
    for f in (2,3,4):
        subject,age,valid=fold_data(a,f,z)
        for scope,mask in [('primary',valid),('full',np.ones_like(valid))]:
            for condition in ('random','age_matched'):
                graph=allowed(subject[mask],age[mask],condition=='age_matched')
                assignment=maximum_bipartite_matching(csr_matrix(graph),perm_type='column')
                report.append(dict(fold=f,support=scope,condition=condition,rows=int(mask.sum()),matched=int((assignment>=0).sum())))
    return dict(status='PASS' if all(r['rows']==r['matched'] for r in report) else 'INSUFFICIENT_COMMON_SUPPORT',reference_stays=2944,primary_stays=2904,caliper_hours=CALIPER,checks=report)

def create_maps(a):
    z=pooled(a)
    report=[]
    for f in (2,3,4):
        sub,age,valid=fold_data(a,f,z)
        for scope,mask in [('primary',valid),('full',np.ones_like(valid))]:
            ix=np.flatnonzero(mask)
            for cond in ('random','age_matched'):
                ok=allowed(sub[ix],age[ix],cond=='age_matched')
                maps=[]; gaps=[]
                for draw in range(DRAWS):
                    rng=np.random.default_rng([SEED,f,int(scope=='full'),int(cond=='age_matched'),draw])
                    cost=rng.random(ok.shape)
                    cost[~ok]=np.inf
                    _,j=linear_sum_assignment(cost)
                    require(ok[np.arange(len(ix)),j].all() and len(set(j))==len(ix),'DONOR_CONSTRAINT')
                    maps.append(ix[j]); gaps.append(np.abs(age[ix]-age[ix[j]]))
                maps=np.asarray(maps,dtype=np.int32)
                p=a.work/f'map_{f}_{scope}_{cond}.npz'
                archive(p,recipients=ix,donors=maps)
                report.append(dict(fold=f,support=scope,condition=cond,unique_maps=len(np.unique(maps,axis=0)),mean_gap_hours=float(np.mean(gaps)),gap_quantiles_hours=np.quantile(gaps,[0,.25,.5,.75,.95,1]).tolist(),sha256=sha(p)))
    return dict(status='PASS',assignments_per_condition=DRAWS,records=report)

def prepare_inputs(a,replay):
    # Search exact input names, authenticate bytes before installing or importing.
    candidates={name:(key,h) for key,(name,h) in replay.FILES.items()}
    cache=a.work/'evidence'
    cache.mkdir(parents=True,exist_ok=True)
    needed={}
    for name,(key,h) in candidates.items():
        dst=cache/name
        setattr(a,key,str(dst))
        if dst.exists() and sha(dst)==h:continue
        needed[name]=h
    for root in (HERE/'source',a.dl,a.repo/'p4e1'):
        if not needed:break
        for folder,dirs,files in os.walk(root):
            dirs[:]=[d for d in dirs if d not in ('.git','.venv','generated','__pycache__') and Path(folder,d)!=a.work]
            for name in set(files)&needed.keys():
                p=Path(folder,name)
                if sha(p)==needed[name]:
                    atomic(cache/name,lambda f:f.write(p.read_bytes()))
                    del needed[name]
    for pattern in ('*P10*MASTER*.zip','*ULTRA_CONTEXT_TRANSFER_EVIDENCE*.zip','*P11E*SOURCE*EXPORT*.zip','*P10B*EVIDENCE*.zip'):
        if not needed:break
        for p in a.dl.rglob(pattern):
            with zipfile.ZipFile(p) as z:
                for item in z.infolist():
                    name=Path(item.filename.replace(chr(92),'/')).name
                    if name in needed and item.file_size<64<<20:
                        data=z.read(item)
                        if hashlib.sha256(data).hexdigest()==needed[name]:
                            atomic(cache/name,lambda f:f.write(data))
                            del needed[name]
    require(not needed,'MISSING_PINNED_FILES '+', '.join(sorted(needed)))

def replay_stage(a,score):
    import replay
    import torch
    sys.path.insert(0,str(a.repo))
    from p5.calibration import PlattCalibrator
    prepare_inputs(a,replay)
    z=pooled(a)
    complete=read(a.outer/'evaluation.complete.json')
    # Some original JSON exports differ from their local marker only in serialization.
    candidates=[a.outer/'evaluation.complete.json',*a.dl.rglob('task1_p4e7b_outer_evaluation_v1.json')]
    trusted=next((p for p in candidates if sha(p)==REFERENCE),None)
    if trusted is None:
        for p in a.dl.rglob('*P10*MASTER*.zip'):
            with zipfile.ZipFile(p) as zipf:
                for item in zipf.infolist():
                    if item.filename.endswith('task1_p4e7b_outer_evaluation_v1.json'):
                        data=zipf.read(item)
                        if hashlib.sha256(data).hexdigest()==REFERENCE:
                            trusted=a.work/'evidence'/'reference_outer.json'
                            atomic(trusted,lambda f:f.write(data))
    require(trusted is not None and read(trusted)==complete,'REFERENCE_OUTER_AGGREGATE_BINDING')
    rows={(r['fold'],r['seed']):r for r in complete['runs']}
    report=[]
    def callback(f,s,arr,payload,models,head,records,fusion,api):
        path=a.outer/f'fold{f}_seed{s}.npz'
        require(sha(path)==rows[f,s]['prediction_payload_sha256'],'REFERENCE_CONTEXT_HASH')
        saved=arrays(path)
        require(set(saved)==set(payload),'PREDICTION_SCHEMA')
        for k in payload:
            require(np.array_equal(saved[k],payload[k]),'OWN_PARITY_'+k)
        require(np.array_equal(arr['stay_id'],z['stay_id'][z['fold']==f]),'MAP_RECIPIENT_ORDER')
        report.append(dict(fold=f,seed=s,rows=len(arr['label']),exact_own_prediction_parity=True))
        if not score:return
        for scope in ('primary','full'):
            for cond in ('random','age_matched'):
                path=a.work/f'map_{f}_{scope}_{cond}.npz'
                mr=next(r for r in read(a.results/'maps.json')['records'] if (r['fold'],r['support'],r['condition'])==(f,scope,cond))
                require(sha(path)==mr['sha256'],'MAP_HASH')
                shard=a.work/f'scores_{f}_{s}_{scope}_{cond}.npz'
                receipt=shard.with_suffix('.json')
                identity={'map_sha256':mr['sha256'],'reference':rows[f,s]['prediction_payload_sha256'],'implementation':implementation()}
                if receipt.exists():
                    old=read(receipt)
                    require(old['identity']==identity and sha(shard)==old['sha256'],'SCORE_SHARD_CONFLICT')
                    continue
                maps=arrays(path);ix=maps['recipients'];base={k:v[ix] for k,v in arr.items()}
                probs=[]; mechanisms=[]
                for donor in [ix,*maps['donors']]:
                    b={**base,'cxr':arr['cxr'][donor],'cxr_prediction_entropy':arr['cxr_prediction_entropy'][donor]}
                    pred=[payload['calibrated__ehr'][ix],payload['calibrated__cxr'][donor]]
                    for model in MODELS[2:]:
                        inputs=fusion.features(api,model,b)
                        raw=replay.fusion_logits(models[model],inputs)
                        rec=records[model]
                        calibrator=PlattCalibrator(rec['slope'],rec['intercept'],rec['metadata'],rec['optimization'])
                        pred.append(calibrator.predict_proba(raw))
                        if model=='safe_trcg':
                            mechanisms.append(instrument(models[model],inputs,raw))
                    probs.append(np.stack(pred))
                require(np.allclose(probs[0],np.stack([saved['calibrated__'+k][ix] for k in MODELS]),atol=1e-6,rtol=0),'SUBSET_FORWARD_PARITY')
                archive(shard,p=np.asarray(probs),mechanism=np.asarray(mechanisms),ix=ix,age=base['cxr_age'],coverage=1-base['ehr_quality'][:,1])
                save(receipt,dict(identity=identity,sha256=sha(shard)))
    replay.run(a,callback)
    require([(r['fold'],r['seed']) for r in report]==GRID,'CONTEXT_GRID')
    return dict(status='PASS',contexts=report)

def instrument(model,inputs,raw):
    import torch
    out=[]
    with torch.inference_mode():
        for i in range(0,len(raw),128):
            b={k:torch.as_tensor(v[i:i+128],dtype=torch.float32) for k,v in inputs.items()}
            y=model(b);delta=y['delta'];eff=y['effective'];base=y['ehr_logits']
            rebuilt=model.ehr_head(b['ehr_at_48']+eff[:,None]*delta).reshape(-1)
            require(torch.allclose(rebuilt,y['logits'],atol=1e-6,rtol=0) and np.array_equal(y['logits'].numpy(),raw[i:i+128]),'INSTRUMENTATION_PARITY')
            require(torch.allclose(eff,y['gamma']*y['r_cxr']*b['anchor_valid'].reshape(-1)),'EFFECTIVE_GATE')
            correction=y['logits']-base
            require(torch.all(correction[b['anchor_valid'].reshape(-1)==0]==0),'ANCHOR_FALLBACK')
            norm=delta.norm(dim=1)
            out.append(torch.stack((y['gamma'],y['r_cxr'],torch.sigmoid(model.ehr_reliability(b['ehr_quality'])).reshape(-1),eff,norm,eff*norm,correction,correction.abs()),dim=1).numpy())
    return np.concatenate(out)

def implementation():
    return hashlib.sha256(''.join(sha(HERE/k) for k in ('stages.py','analysis.py','replay.py','reference_runs.json')).encode()).hexdigest()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('feasibility','parity','maps','score','p12','p13','p14','p15','report'))
    parser.add_argument('--repo',required=True,type=Path)
    parser.add_argument('--downloads',required=True,type=Path)
    a=parser.parse_args()
    a.repo=a.repo.resolve(strict=True);a.dl=a.downloads.resolve(strict=True)
    a.base=a.repo/'p4e1/generated/corrected-availability-v1'
    a.outer=a.base/'stage4-outer-evaluation-v1'
    a.work=a.repo/'p4e1/generated/p12-p15-draft-v1'
    a.results=a.dl/'TRCG_Phase3_Results'/'P12_P15_DRAFT_V1'
    a.work.mkdir(parents=True,exist_ok=True)
    import analysis
    dependencies={'feasibility':[],'parity':['feasibility'],'maps':['parity'],'score':['maps'],'p12':['score'],'p13':['score'],'p14':[],'p15':['score'],'report':['p12','p13','p15']}
    lock=a.work/'runner.lock'
    with lock.open('x') as f:f.write(str(os.getpid()))
    try:
        def verify_stage(stage):
            path=a.results/(stage+'.json')
            r=read(path)
            require(r['status']=='PASS' and r['implementation']==implementation(),'PREREQUISITE_'+stage)
            require(r['input_reports']=={dep:verify_stage(dep) for dep in dependencies[stage]},'UPSTREAM_CHANGED_'+stage)
            return sha(path)
        bindings={}
        for stage in dependencies[a.stage]:
            bindings[stage]=verify_stage(stage)
        if a.stage in ('p12','p13','p15'):
            for name,h in read(a.results/'score.json')['shards'].items():
                require(sha(a.work/name)==h,'SCORE_SHARD_HASH')
        if a.stage=='report':
            p14path=a.work/'p14_internal.json'
            analysis.draft_report(a)
            result={'status':'DEVELOPMENT_DRAFT','evidence':bindings,'p14_internal_status':read(p14path)['status'] if p14path.exists() else 'PENDING','historical_analysis':'pending separate input and calibration binding','clinical_training':False}
        else:
            run={'feasibility':feasibility,'parity':lambda a:replay_stage(a,False),'maps':create_maps,'score':lambda a:replay_stage(a,True),'p12':analysis.p12,'p13':analysis.p13,'p14':analysis.p14,'p15':analysis.p15}
            result=run[a.stage](a)
            if a.stage=='score':
                result['shards']={}
                for f,s in GRID:
                    for scope in ('primary','full'):
                        for cond in ('random','age_matched'):
                            p=a.work/f'scores_{f}_{s}_{scope}_{cond}.npz'
                            result['shards'][p.name]=sha(p)
        result.update(stage=a.stage,implementation=implementation(),input_reports=bindings)
        dst=a.work/'p14_internal.json' if a.stage=='p14' else a.results/(a.stage+'.json')
        save(dst,result)
        print(a.stage,result['status'])
        print('Internal result retained locally' if a.stage=='p14' else str(dst))
        if result['status'] not in ('PASS','INTERNAL_DESCRIPTIVE_COMPLETE','DEVELOPMENT_DRAFT'):sys.exit(2)
    finally:lock.unlink()

if __name__=='__main__':
    try:main()
    except Exception as exc:
        # Never print raw data values embedded in library exceptions.
        import traceback
        msg=str(exc)
        tag=msg if type(exc) is ValueError and (msg.split(' ')[0].isupper() or msg.isidentifier()) else type(exc).__name__
        print('STOPPED',sys.argv[1],tag,[(Path(f.filename).name,f.lineno) for f in traceback.extract_tb(exc.__traceback__)[-3:]])
        sys.exit(1)
