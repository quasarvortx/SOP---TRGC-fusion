#!/usr/bin/env python3
"""P7B7B historical test inference only. Frozen nine-context models and sealed validation calibrators. No image decoding, model selection, fitting or performance evaluation.
"""
from __future__ import annotations
import argparse, copy, hashlib, importlib.util, json, os, sys, tempfile, traceback, sqlite3
from pathlib import Path
from contextlib import closing
from fractions import Fraction
from collections import Counter
from types import SimpleNamespace
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

STAGE='setup'
GRID=[(f,s) for f in (2,3,4) for s in (42,43,44)]
MODELS=('ehr','cxr','frozen_mlp','safe_trcg','p4_null_w','p4_a_w','p5_null_u','attention','medfuse_style')
ALL=MODELS+('late_fusion',)
FIELDS=('times','values','categories','mask','delta')
SCALES=('raw','context_calibrated','final_calibrated')
OUTER='TRCG_P4E7B_OUTER_EVALUATION_V1.py'
B3='TRCG_P7B3_HISTORICAL_EHR_TENSOR_RUNNER_V1.py'
B4='TRCG_P7B4_HISTORICAL_VALIDATION_CXR_RUNNER_V1.py'
PFILE='TRCG_P7B_HISTORICAL_PAIRED_PROTOCOL_PENDING_V1.json'
EFILE='task1_p7b2_historical_episodes_v1.json'
TFILE='task1_p7b3_historical_ehr_tensors_v1.json'
CFILE='task1_p7b7a_historical_test_cxr_v1.json'
CVFILE='task1_p7b7a_windows_verification_v1.json'
CAFILE='TRCG_P7B7A_TEST_CXR_AUTHORIZATION_V1.json'
EXTRA_PINS={'TRCG_P7B5_HISTORICAL_VALIDATION_INFERENCE_RUNNER_V1.py': 'b0243bf43272808374e2067636fc76888e855e6345b52614177eb9d6de23dfdd', 'TRCG_P7B7A_HISTORICAL_TEST_CXR_RUNNER_V1.py': '916a9d61ae9bc1358f6cb27a74c37cf47ed3e4cd25c52954b00b6032aeb61a3f', 'TRCG_P7B6_HISTORICAL_VALIDATION_SEAL_RUNNER_V1.py': 'e21db987222318afb789387cbb7d3f224c5d03b05ab0da6e3e3215e6402a9225', 'task1_p7b6_historical_validation_seal_v1.json': '1dc13390bbb10b5faa1beb72dc37d83637c215959a64019b8833c9d4e593c5fe', 'task1_p7b6_windows_verification_v1.json': 'c8a1d5e35830ccd06cbd412265c82342e10b7852f9f259a10624d54b48884dcc', 'task1_p7b5_historical_validation_inference_v1.json': 'cc0547b9323141c8946eacc516dfcfce7524901ed5fd404ba31c00def0045a82', 'task1_p7b5_windows_verification_v1.json': '9643b6ee36f63a946919f57cad50dd35cc0e074b53c060a848df39e1a3766ee6', 'task1_p7b7a_historical_test_cxr_v1.json': '7a58cacdd338f68d03ce554ab20c94231031ae20cf63b5501bb586d03513d6b5', 'task1_p7b7a_windows_verification_v1.json': '2e13f7734e20a43c8ae1c2964197aeacf9b07b9167999712b3f4a48a505aad44', 'TRCG_P7B7A_TEST_CXR_AUTHORIZATION_V1.json': '60d09dfd412e8e20854bae4be0c2e52aac557bc0fe321687aaf0613c47b20073', 'TRCG_P7B5_VALIDATION_INFERENCE_AUTHORIZATION_V1.json': '63b6c90140501e03d297a3e9d5a26d535c2202a72dd13adf21c79f857e54d5b2', 'TRCG_P7B6_VALIDATION_SEAL_AUTHORIZATION_V1.json': '3814d762f04a21c40a9184177a9326156e6356195e5af0b79247e892cfc94441'}
B5='TRCG_P7B5_HISTORICAL_VALIDATION_INFERENCE_RUNNER_V1.py'
A7='TRCG_P7B7A_HISTORICAL_TEST_CXR_RUNNER_V1.py'
SEAL_FILE='task1_p7b6_historical_validation_seal_v1.json'
VAL_FILE='task1_p7b5_historical_validation_inference_v1.json'
VAL_VER='task1_p7b5_windows_verification_v1.json'
VAL_AUTH="TRCG_P7B5_VALIDATION_INFERENCE_AUTHORIZATION_V1.json"
B6='TRCG_P7B6_HISTORICAL_VALIDATION_SEAL_RUNNER_V1.py'
PROTOCOL="4ad291da9fb4293a50acbb02f524f663e2c5e669dd6d026cf781c32ac403eae6"
EPISODES="e1fca8afcbd37ef311d48eb7f075548fc352182ce6e661c9f8cbd37f356546b4"
TENSORS="a5dc5b0d7685ba398c324d8fca8e7907adb78bd2f99db9791afff8d24e1abe1b"
CXR=EXTRA_PINS[CFILE]
SEAL_HASH=EXTRA_PINS[SEAL_FILE]
SEAL_CANON="5f75caacf2cc9f25ce9ecc4e3928fd23d492229e86ae22a4039918ee28d7383a"

def need(ok,gate):
    if not ok: raise RuntimeError(gate)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def canon(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def pin(p,h):need(Path(p).is_file() and not Path(p).is_symlink() and sha(p)==h,'pin:'+Path(p).name)
def load(n,p):
    spec=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(spec);sys.modules[n]=m;spec.loader.exec_module(m);return m
def write(p,o):
    with Path(p).open('x',encoding='utf-8',newline='\n') as f:json.dump(o,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def grid(rows):
    m={(r['fold'],r['seed']):r for r in rows};need(len(rows)==len(m)==9 and set(m)==set(GRID),'context_grid');return m
def identity(rows):return {k:np.asarray([r[k] for r in rows],dtype=np.int64 if k=='label' else str) for k in ('stay_id','subject_id','label')}
def scope(rows,n):need(len(rows)==n and len({r['stay_id'] for r in rows})==n and all(r['split']=='test' and type(r['primary']) is bool for r in rows),'test_scope')
def probability(p,n):return p.shape==(n,) and p.dtype==np.float64 and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()

class TestDataset(Dataset):
    def __init__(self,c,rows,b3,t,ref,expected):
        scope(rows,len(rows));need(len(rows)>0 and c.execute('PRAGMA integrity_check').fetchone()==('ok',),'tensor_integrity');self.rows=[];counts=Counter();primary_counts=Counter();chain=hashlib.sha256()
        for i,x in enumerate(c.execute('SELECT * FROM tensors ORDER BY ordinal')):
            need(i<len(rows),'extra_tensor');r=rows[i];need(x[0]==i and tuple(x[1:7])==b3.metadata(r),'tensor_identity');age,valid,n,k,m,l,b,h,a,j,q,qh=x[7:];need(valid in (0,1) and n>0 and k>0 and age==b3.age32(Fraction(r['cxr_elapsed_num'],r['cxr_elapsed_den'])),'tensor_metadata');need(b3.digest(b)==h and b3.digest(q)==qh,'tensor_digest');f=t.unpack_tensor(b,n);need(len(f['times'])==k and q==b3.quality(f,ref),'tensor_quality');anchor=None
            if valid:
                need(m>0 and l>0 and a is not None and b3.digest(a)==j,'anchor_digest');anchor=t.unpack_tensor(a,m);need(len(anchor['times'])==l,'anchor_length')
            else:need(a is None and j is None and m==0,'anchor_null')
            self.rows.append((r['stay_id'],r['subject_id'],r['label'],np.float32(age),f,anchor));chain.update(q);row_counts=dict(stays=1,final_cells=n,final_rows=k,anchor_cells=m,anchor_rows=l,final_payloads=1,anchor_payloads=valid,invalid_anchor_bypasses=1-valid);counts.update(row_counts)
            if r['primary']:primary_counts.update(row_counts)
        need(len(self.rows)==len(rows) and dict(counts)==expected['counts'] and dict(primary_counts)==expected['primary_counts'] and chain.hexdigest()==expected['quality_chain_sha256'],'tensor_inventory');self.anchor_valid=np.asarray([r[-1] is not None for r in self.rows],dtype=np.float32)
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        sid,sub,y,age,f,a=self.rows[i];return {k:torch.as_tensor(f[k],dtype=torch.long if k=='categories' else torch.float32) for k in FIELDS},torch.tensor(float(y)),sid

def visual_payload(path,rows,b4):
    with np.load(path,allow_pickle=False) as z:v=z['cxr'].copy();e=z['cxr_prediction_entropy'].copy()
    b4.verify_rep(path,rows,v,e);return {r['stay_id']:(v[i],e[i]) for i,r in enumerate(rows)}

@torch.inference_mode()
def representations(api,model,ds,visual,device):
    # Numerical body from P4E7B; scope is a distinct historical test adapter.
    need(isinstance(ds,TestDataset) and not model.training and not any(p.requires_grad for p in model.parameters()),'frozen_test_model');need(set(visual)=={r[0] for r in ds.rows},'visual_identity')
    data={k:[] for k in ('ehr_at_48','ehr_at_cxr','cxr','cxr_age','cxr_prediction_entropy','anchor_valid','ehr_quality','label','stay_id','subject_id')}
    def batch(e):
        t={k:torch.as_tensor(e[k],dtype=torch.long if k=='categories' else torch.float32) for k in FIELDS};return api.b1_ehr_collate([(t,torch.tensor(0.),'local')])[0]
    def enc(e):
        b={k:v.to(device) for k,v in batch(e).items()}
        with torch.amp.autocast('cuda',enabled=device.type=='cuda'):z=model.encoder(b)
        v=z.float().cpu().numpy()[0];need(v.shape==(128,) and np.isfinite(v).all(),'ehr_embedding');return v
    for sid,sub,y,age,f,a in ds.rows:
        cxr,entropy=visual[sid];cxr=np.asarray(cxr);entropy=float(entropy);need(cxr.shape==(512,) and cxr.dtype==np.float32 and np.isfinite(cxr).all() and 0<=entropy<=1.000001,'cxr_contract');valid=a is not None
        row={'ehr_at_48':enc(f),'ehr_at_cxr':enc(a) if valid else np.zeros(128,np.float32),'cxr':cxr,'cxr_age':age,'cxr_prediction_entropy':np.float32(entropy),'anchor_valid':np.float32(valid),'ehr_quality':api._ehr_observation_quality(batch(f),0),'label':y,'stay_id':sid,'subject_id':sub}
        for k,v in row.items():data[k].append(v)
    return {k:np.asarray(v) for k,v in data.items()}

@torch.inference_mode()
def ehr_logits(api,model,ds):
    need(isinstance(ds,TestDataset) and not any(p.requires_grad for p in model.parameters()),'frozen_test_ehr');model.cpu().eval();out=[];offset=0
    for e,y,ids in DataLoader(ds,batch_size=16,shuffle=False,collate_fn=api.b1_ehr_collate,num_workers=0):
        n=len(ids);need(list(ids)==[r[0] for r in ds.rows[offset:offset+n]] and np.array_equal(y.numpy(),[r[2] for r in ds.rows[offset:offset+n]]),'ehr_order');z=model(e).float().cpu().numpy().reshape(-1);need(z.shape==(n,) and np.isfinite(z).all(),'ehr_logits');out.append(z);offset+=n
    need(offset==len(ds),'ehr_count');return np.concatenate(out)

def mean_contexts(items,rows,anchor):
    scope(rows,len(rows));need(set(items)==set(GRID),'ensemble_grid');ids=identity(rows);n=len(rows);keys=set(ids)|{'anchor_valid'}|{f'{s}__{k}' for s in SCALES[:2] for k in ALL}
    for x in items.values():
        need(set(x)==keys and all(np.array_equal(x[k],v) for k,v in ids.items()) and np.array_equal(x['anchor_valid'],anchor),'ensemble_identity')
        for s in SCALES[:2]:
            need(all(probability(x[f'{s}__{k}'],n) for k in ALL),'context_probability');need(np.array_equal(x[f'{s}__late_fusion'],(x[f'{s}__ehr']+x[f'{s}__cxr'])/2),'context_late')
    out={**ids,'anchor_valid':anchor.copy()}
    for s in SCALES[:2]:
        for k in MODELS:out[f'{s}__{k}']=np.mean(np.stack([items[f,z][f'{s}__{k}'] for f,z in GRID]),axis=0,dtype=np.float64)
        # The approved late-fusion definition is exact at ensemble scale.
        out[f'{s}__late_fusion']=(out[f'{s}__ehr']+out[f'{s}__cxr'])/2
    return out

def logit(p):
    q=np.clip(np.asarray(p,dtype=np.float64),1e-6,1-1e-6);return np.log(q)-np.log1p(-q)

def apply_final(out,records):
    from p5.hashing import verify_record_seal
    from p5.calibration import PlattCalibrator
    need(set(records)==set(MODELS),'final_calibrator_inventory')
    n=len(out['label'])
    for k in MODELS:
        rec=records[k];verify_record_seal(rec,label='sealed_final_calibrator');need(np.isfinite(rec['slope']) and rec['slope']>=1e-8 and np.isfinite(rec['intercept']),'final_calibrator_parameters');p=out[f'raw__{k}'];need(probability(p,n),'raw_ensemble_probability');q=PlattCalibrator(rec['slope'],rec['intercept'],rec['metadata'],rec['optimization']).predict_proba(logit(p));need(probability(q,n),'final_probability');out[f'final_calibrated__{k}']=q
    out['final_calibrated__late_fusion']=(out['final_calibrated__ehr']+out['final_calibrated__cxr'])/2

def reject(fn):
    try:fn()
    except (RuntimeError,ValueError,FileExistsError):return
    raise RuntimeError('synthetic_negative_accepted')

def synthetic(outer,b3,b4,t,ref,api,device):
    from p5.hashing import seal_record,verify_record_seal
    from scipy.special import expit
    torch.manual_seed(42);rng=np.random.default_rng(54);checks={};rows=[dict(stay_id=str(i+1),subject_id=str(i//2+100),label=int(i in (1,4,6,9)),split='test',primary=(i!=1),cxr_elapsed_num=43200,cxr_elapsed_den=1,image_sha256='a'*64) for i in range(12)];n=len(rows)
    def event(i,k):
        ts=np.arange(1,k+1,dtype=np.float32);v=np.zeros((k,17),np.float32);m=v.copy();v[:,8]=i+np.arange(k);m[:,8]=1;return dict(times=ts,normalized_time=ts/np.float32(48),values=v,categories=np.zeros((k,17),np.int64),mask=m,delta=np.zeros_like(v))
    with tempfile.TemporaryDirectory() as td:
        base=Path(td);db=base/'fixture.sqlite3';counts=Counter();primary_counts=Counter();chain=hashlib.sha256()
        with closing(sqlite3.connect(db)) as c:
            c.execute(b3.SCHEMA)
            for i,r in enumerate(rows):
                f=event(i,2);a=event(i,1);fb,fh=t.pack_tensor(f,2);valid=int(i!=0);ab,ah=t.pack_tensor(a,1) if valid else (None,None);q=b3.quality(f,ref);chain.update(q);c.execute('INSERT INTO tensors VALUES('+','.join(['?']*19)+')',(i,*b3.metadata(r),b3.age32(Fraction(43200)),valid,2,2,valid,valid,fb,fh,ab,ah,q,b3.digest(q)));rc=dict(stays=1,final_cells=2,final_rows=2,anchor_cells=valid,anchor_rows=valid,final_payloads=1,anchor_payloads=valid,invalid_anchor_bypasses=1-valid);counts.update(rc)
                if r['primary']:primary_counts.update(rc)
            c.commit();expected={'counts':dict(counts),'primary_counts':dict(primary_counts),'quality_chain_sha256':chain.hexdigest()};ds=TestDataset(c,rows,b3,t,ref,expected);reject(lambda:TestDataset(c,[{**rows[0],'split':'val'}]+rows[1:],b3,t,ref,expected));reject(lambda:TestDataset(c,rows[::-1],b3,t,ref,expected));checks['test_only_and_identity']=True;reject(lambda:TestDataset(c,rows,b3,t,ref,{**expected,'primary_counts':dict(counts)}));checks['primary_subset_inventory']=True;c.execute("UPDATE tensors SET ehr48_sha='bad' WHERE ordinal=0");reject(lambda:TestDataset(c,rows,b3,t,ref,expected));checks['tensor_payload_integrity']=True
        model=api.EHRMortality({}).to(device).requires_grad_(False).eval();head=torch.nn.Linear(512,1).eval();v=rng.normal(size=(n,512)).astype(np.float32)
        with torch.inference_mode():p=torch.sigmoid(head(torch.tensor(v))).reshape(-1).clamp(1e-7,1-1e-7);e=(-(p*p.log()+(1-p)*(1-p).log())/np.log(2)).numpy()
        path=base/'cxr.npz';b4.save_rep(path,rows,v,e);visual=visual_payload(path,rows,b4);reject(lambda:visual_payload(path,[{**rows[0],'subject_id':'999'}]+rows[1:],b4));checks['cxr_payload_identity']=True
        arr=representations(api,model,ds,visual,device);need(not arr['ehr_at_cxr'][0].any() and arr['anchor_valid'].sum()==n-1,'zero_embedding');checks['invalid_anchor_zero_embedding']=True
        # Compare to original numerical adapter on entirely synthetic rows.
        proxy=SimpleNamespace(role='outer_evaluation',rows=ds.rows);orig=outer.representations(api,model,proxy,visual,device);need(all(np.array_equal(arr[k],orig[k]) for k in arr),'representation_parity');checks['original_representation_parity']=True
        z=ehr_logits(api,model,ds) # original batching compared through actual synthetic dataset
        ds.role='outer_evaluation';need(np.array_equal(z,outer.ehr_logits(api,model,ds)),'ehr_parity');del ds.role;checks['original_ehr_logits_parity']=True
        cz,err=outer.cxr_logits(head,arr);need(err<=5e-5 and len(cz)==n,'cxr_entropy');checks['original_cxr_entropy_control']=True
        logs={k:rng.normal(size=n) for k in MODELS};logs['ehr']=z;logs['cxr']=cz;rec={k:seal_record({'slope':.8,'intercept':-1.1,'metadata':{},'optimization':{}}) for k in MODELS};raw,cal=outer.probabilities(logs,rec);need(all(np.array_equal(cal[k],expit(.8*np.asarray(logs[k],dtype=float)-1.1)) for k in MODELS),'context_platt');checks['frozen_context_platt']=True
        items={}
        for i,key in enumerate(GRID):
            x={**identity(rows),'anchor_valid':ds.anchor_valid.copy()}
            for s,vals in [('raw',raw),('context_calibrated',cal)]:
                for k in MODELS:x[f'{s}__{k}']=vals[k]*(1-i*.01)
                x[f'{s}__late_fusion']=(x[f'{s}__ehr']+x[f'{s}__cxr'])/2
            items[key]=x
        mean=mean_contexts(items,rows,ds.anchor_valid);need(np.array_equal(mean['raw__ehr'],np.mean(np.stack([items[k]['raw__ehr'] for k in GRID]),axis=0)),'mean_probability');bad=copy.deepcopy(items);bad[GRID[-1]]['stay_id']=bad[GRID[-1]]['stay_id'][::-1];reject(lambda:mean_contexts(bad,rows,ds.anchor_valid));checks['nine_context_probability_mean']=True
        records={k:seal_record({'slope':.8,'intercept':-1.1,'metadata':{},'optimization':{}}) for k in MODELS};apply_final(mean,records);need(all(np.array_equal(mean[f'final_calibrated__{k}'],expit(.8*logit(mean[f'raw__{k}'])-1.1)) for k in MODELS),'frozen_final_application');checks['sealed_final_application']=True
        bad=copy.deepcopy(records);bad['ehr']['slope']=0.;reject(lambda:apply_final(mean,bad));checks['invalid_calibrator_rejected']=True
        need(all(np.array_equal(mean[f'{s}__late_fusion'],(mean[f'{s}__ehr']+mean[f'{s}__cxr'])/2) for s in SCALES),'late_math');checks['late_fusion_three_scales']=True
        need(np.isfinite(logit(np.array([0.,1.]))).all(),'clip');checks['finite_clipped_logit']=True
        mean['primary_member']=np.asarray([r['primary'] for r in rows],dtype=np.bool_);pp=base/'prediction.npz';outer.save_private(pp,mean);reject(lambda:outer.save_private(pp,mean));checks['private_roundtrip_no_overwrite']=True
    return checks

def clinical(d,u,b3,b4,outer,ref,device,a):
    global STAGE
    from p5.production_runtime import require_context
    from p4.v2_artifacts import load_completed_checkpoint
    from src.models.trcg_encoders import CXRMortality
    from p5.hashing import seal_record,verify_record_seal,ordered_string_hash
    import shutil
    root=u.repo/'p4e1/generated/historical-paired-evaluation-v1';epdir=root/'episodes-v1';tdir=root/'tensors-v1';cdir=root/'cxr-representations-v1'/'test';dest=root/'test-inference-v1';partial=root/'test-inference-v1.partial';b3.safe_dirs(u.repo,[root,epdir,tdir,cdir,epdir/'test',tdir/'test',dest,partial]);need(not dest.exists() and not partial.exists() and not (root/'test-evaluation-v1').exists() and not (root/'test-evaluation-v1.partial').exists(),'destination_or_test_exists')
    need(shutil.disk_usage(root).free>=2*(1<<30),'disk_space');STAGE='test_manifest';pins=u.pins
    for path,q in ((epdir/'completion.json',u.ep),(tdir/'completion.json',u.tr),(cdir/'completion.json',u.testcr)):
        need(read(path)==q,'upstream_completion_marker');pins[path]=sha(path)
    mp=epdir/'test'/'manifest.json';pins[mp]=u.ep['splits']['test']['manifest_file_sha256'];pin(mp,pins[mp]);rows=b3.manifest(read(mp),'test',u.ep);scope(rows,1227);need(not set(r['subject_id'] for r in rows)&u.forbidden,'development_test_overlap');vr=b3.manifest(read(epdir/'val/manifest.json'),'val',u.ep);need(not set(r['subject_id'] for r in rows)&set(r['subject_id'] for r in vr),'validation_test_overlap');need(b3.population([r for r in rows if r['primary']])==u.testcr['test_primary_population'],'primary_population');membership=u.testcr['test_membership_sha256'];need(canon(rows)==membership and canon(sorted((r['stay_id'],r['image_sha256']) for r in rows))==u.testcr['test_image_chain_sha256'],'test_identity')
    # The authorized test stores are authenticated before forward passes.
    for f in (2,3,4):
        q=u.tr['splits']['test'][str(f)];folder=tdir/'test'/f'fold{f}';b3.safe_dirs(u.repo,[folder]);db=folder/'tensors.sqlite3';bp=folder/'binding.json';pins[db]=q['database_sha256'];pins[bp]=q['binding_file_sha256'];pin(db,pins[db]);pin(bp,pins[bp]);need(db.stat().st_size==q['database_bytes'],'tensor_size');b=read(bp);need(b['split']=='test' and b['fold']==f and b['protocol_sha256']==PROTOCOL and b['episode_result_sha256']==EPISODES and b['episode_manifest_seal_sha256']==u.ep['splits']['test']['manifest_seal_sha256'] and b['episode_database_sha256']==u.ep['splits']['test']['database_sha256'] and b['tensor_cache']=={k:v for k,v in q.items() if k!='binding_file_sha256'} and b['contexts']==[v for v in u.tr['bindings'] if v['fold']==f],'tensor_store_binding')
    for f,s in GRID:
        q=u.testcm[f,s];folder=cdir/f'fold{f}'/f'seed{s}';b3.safe_dirs(u.repo,[folder]);bp=folder/'binding.json';rp=folder/'representations.npz';pins[bp]=q['binding_file_sha256'];pins[rp]=q['representation_sha256'];pin(bp,pins[bp]);pin(rp,pins[rp]);need(rp.stat().st_size==q['representation_bytes'],'cxr_size');b=read(bp);verify_record_seal(b,label='test_cxr_binding');need(b['split']=='test' and b['artifact_type']=='TRCG_P7B7A_TEST_CXR_CONTEXT_V1' and b['protocol_sha256']==PROTOCOL and b['tensor_result_sha256']==TENSORS and b['episode_result_sha256']==EPISODES and b['test_membership_sha256']==membership and b['test_primary_membership_sha256']==u.testcr['test_primary_membership_sha256'] and b['validation_seal_result_sha256']==SEAL_HASH and b['validation_seal_sha256']==SEAL_CANON and b['context']=={k:v for k,v in q.items() if k!='binding_file_sha256'},'cxr_store_binding')
    # Preflight every test cache identity before any model forward pass.
    for f in (2,3,4):
        with closing(b3.ro(tdir/'test'/f'fold{f}'/'tensors.sqlite3')) as c:
            need(c.execute('SELECT stay_id,subject_id,label,primary_member,cxr_elapsed_num,cxr_elapsed_den FROM tensors ORDER BY ordinal').fetchall()==[b3.metadata(r) for r in rows],'test_tensor_identity')
    partial.mkdir();items={};runs=[];anchor=None
    for f,s in GRID:
        STAGE=f'test_f{f}_s{s}';key=(f,s);sub=Path(f'fold{f}/seed{s}');tr,cr=u.tm[key],u.rm[key];p1,env=u.prior[key];p2=u.trained[key];rt,ctx,compat,meta=u.contexts[key]
        with closing(b3.ro(tdir/'test'/f'fold{f}'/'tensors.sqlite3')) as c:ds=TestDataset(c,rows,b3,u.g,ref,u.tr['splits']['test'][str(f)])
        need(int(ds.anchor_valid.sum())==1210 and int(ds.anchor_valid[np.asarray([r['primary'] for r in rows])].sum())==1209,'valid_anchor_count');anchor=ds.anchor_valid.copy() if anchor is None else anchor;need(np.array_equal(anchor,ds.anchor_valid),'anchor_fold_identity');visual=visual_payload(cdir/sub/'representations.npz',rows,b4)
        contract={'scientific_schedule_sha256':u.s1.SCHEDULE,'integration_preflight_sha256':u.s1.PREFLIGHT,'runner_sha256':u.fusion.STAGE1,'fold':f,'seed':s,'binding':u.pm[key],'tensor_database_sha256':tr['fold_tensor_database_sha256'],'fit_monitor_cxr_sha256':{k:cr['roles'][k]['cxr_representation_sha256'] for k in ('fit','monitor')},'environment':env,'roles':['fit','monitor'],'original_protocol_sha256':u.schedule['parent_approved_file_sha256']}
        u.api.configure_reproducibility(s,device=device);ehr=u.api.EHRMortality(u.vocab[key]).to(device);al=u.api.AlignmentProjectors();cxr=CXRMortality(None);stage1=u.base/'stage1-training-v1'/sub
        outer.load_best(u.s1,stage1/'ehr',p1['ehr'],ehr,{**contract,'stage':'ehr','recipe':u.schedule['original_recipes_scalar_subset']['ehr_encoder']},pins)
        ac=outer.load_best(u.s1,stage1/'alignment',p1['alignment'],al,{**contract,'stage':'alignment','recipe':u.schedule['original_recipes_scalar_subset']['temporal_alignment'],'ehr_best_sha256':p1['ehr']['best_sha256']},pins);rh=ac['representation_hashes'];need(set(rh)=={'fit','monitor'},'training_representation_contract');cp=load_completed_checkpoint(compat,component='cxr_encoder',model=cxr,supervised=True);need(b4.provenance(cp)==u.testcm[key]['imagenet_source_sha256'],'serialized_cxr_provenance');cxr.requires_grad_(False).eval();arr=representations(u.api,ehr,ds,visual,device);u.fusion.verify_arrays(arr);need(all(np.array_equal(arr[k],v) for k,v in identity(rows).items()) and np.array_equal(arr['anchor_valid'],anchor),'representation_identity');logs={'ehr':ehr_logits(u.api,ehr,ds)};logs['cxr'],error=outer.cxr_logits(cxr.head,arr)
        dep={'ehr_head_state':u.s1.state_cpu(ehr.head),'cxr_head_state':u.s1.state_cpu(cxr.head),'alignment_state':u.s1.state_cpu(al),'ehr_head':copy.deepcopy(ehr.head).cpu(),'alignment':copy.deepcopy(al).cpu(),'clinical_dim':10,'quality_dim':10}
        for name in u.fusion.MODELS:
            m=u.fusion.build_model(u.fapi,name,s,dep,torch.device('cpu'));q=p2['models'][name];required={'runner_sha256':outer.FILES['fusion_source'][1],'stage1_runner_sha256':u.fusion.STAGE1,'scientific_schedule_sha256':u.s1.SCHEDULE,'stage1_aggregate_sha256s':[u.fusion.PILOT,u.fusion.REMAINING],'fold':f,'seed':s,'model':name,'recipe':u.schedule['original_recipes_scalar_subset'][name],'stage1_ehr_sha256':p1['ehr']['best_sha256'],'stage1_alignment_sha256':p1['alignment']['best_sha256'],'cxr_checkpoint_sha256':cr['cxr_checkpoint_sha256'],'representation_hashes':rh,'roles':['fit','monitor']};outer.load_best(u.s1,u.base/'stage2-fusion-v1'/sub/name,q,m,required,pins);logs[name]=outer.fusion_logits(m,u.fusion.features(u.fapi,name,arr));del m
        need(set(logs)==set(MODELS) and all(v.shape==(1227,) and np.isfinite(v).all() for v in logs.values()),'logit_inventory');raw,cal=outer.probabilities(logs,u.bundles[key]);payload={**identity(rows),'anchor_valid':anchor.copy()}
        for scale,values in [('raw',raw),('context_calibrated',cal)]:
            for k,v in values.items():payload[f'{scale}__{k}']=v
        path=partial/f'fold{f}_seed{s}.npz';h=outer.save_private(path,payload);pins[path]=h;items[key]=payload;runs.append({'fold':f,'seed':s,'stays':1227,'subjects':1114,'deaths':176,'valid_anchors':1210,'prediction_payload_sha256':h,'prediction_payload_bytes':path.stat().st_size,'cxr_entropy_max_abs_error':error,'base_model_count':9,'derived_model_count':1,'calibrator_bundle_sha256':u.tr['bindings'][GRID.index(key)]['calibrator_bundle_sha256']});print(f'P7B7B_TEST_CONTEXT_COMPLETE fold={f} seed={s}',file=sys.stderr,flush=True);del arr,ds,visual,logs,ehr,al,cxr,dep;torch.cuda.empty_cache()
    STAGE='test_ensemble_application';mean=mean_contexts(items,rows,anchor);apply_final(mean,u.bundle['calibrators']);mean['primary_member']=np.asarray([r['primary'] for r in rows],dtype=np.bool_)
    path=partial/'test_ensemble.npz';ensemble_hash=outer.save_private(path,mean);pins[path]=ensemble_hash
    STAGE='final_integrity';[pin(k,h) for k,h in pins.items()];need(all(require_context(rt).metadata==meta for rt,ctx,compat,meta in u.contexts.values()),'development_context_changed');u.old.verify_protected(u.repo)
    need(not dest.exists() and not (root/'test-evaluation-v1').exists() and not (root/'test-evaluation-v1.partial').exists(),'destination_exists')
    report={'artifact_type':'TRCG_P7B7B_HISTORICAL_TEST_INFERENCE_V1','status':'TEST_INFERENCE_COMPLETE','source_sha256':sha(__file__),'protocol_sha256':PROTOCOL,'episode_result_sha256':EPISODES,'tensor_result_sha256':TENSORS,'test_cxr_result_sha256':CXR,'validation_seal_result_sha256':SEAL_HASH,'validation_seal_sha256':SEAL_CANON,'validation_completion_file_sha256':u.seal['completion_file_sha256'],'final_calibrator_bundle_sha256':u.seal['final_calibrator_bundle_sha256'],'final_calibrator_seals':u.seal['final_calibrator_seals'],'verification_sha256':sha(a.verification),'authorization_sha256':sha(a.authorization),'test_population':u.testcr['test_population'],'test_primary_population':u.testcr['test_primary_population'],'test_membership_sha256':membership,'test_primary_membership_sha256':u.testcr['test_primary_membership_sha256'],'test_manifest_file_sha256':pins[mp],'test_contexts':9,'logical_context_stays':11043,'base_model_context_stay_predictions':99387,'derived_late_context_stay_predictions':11043,'logical_model_family_stay_predictions':110430,'invalid_anchor_context_bypasses':153,'final_calibrators_applied':9,'new_calibration_fits':0,'scales':list(SCALES),'model_families':list(ALL),'runs':runs,'test_ensemble_payload_sha256':ensemble_hash,'test_ensemble_payload_bytes':path.stat().st_size,'aggregate_only':True,'original_p5_protected_pins_verified':True,'no_image_decode_training_preprocessor_fit_calibration_fit_model_selection_or_performance_evaluation':True,'test_performance_evaluations':0,'statistics_pending':True}
    write(partial/'completion.json',report);os.rename(partial,dest);return report

def auth(ver):
    return dict(artifact_type='TRCG_P7B7B_TEST_INFERENCE_AUTHORIZATION_V1',runner_sha256=sha(__file__),protocol_sha256=PROTOCOL,tensor_result_sha256=TENSORS,test_cxr_result_sha256=CXR,validation_seal_result_sha256=SEAL_HASH,validation_seal_sha256=SEAL_CANON,verification_sha256=sha(ver),test_payload_access=True,test_inference=True,model_deserialization=True,final_calibrator_application=True,image_decode=False,training=False,preprocessor_fit=False,calibration_fit=False,model_selection=False,test_evaluation=False)

def sealed_inputs(d,u,a7,b6):
    # P7B7A's original seal verification predated test representations; here
    # their presence is mandatory. Retain all other seal and path checks.
    r=read(d/SEAL_FILE);v=read(d/a7.SEAL_VER);vr=read(d/VAL_FILE);pins=u.pins
    need(v['status']=='PASS' and len(v['checks'])==13 and all(x is True for x in v['checks'].values()) and v['protocol_sha256']==PROTOCOL and v['source_sha256']==EXTRA_PINS[B6] and v['validation_result_sha256']==EXTRA_PINS[VAL_FILE],'seal_verification')
    need(read(d/a7.SEAL_AUTH)==b6.auth(d/a7.SEAL_VER),'seal_authorization')
    need(r['verification_sha256']==EXTRA_PINS[a7.SEAL_VER] and r['authorization_sha256']==EXTRA_PINS[a7.SEAL_AUTH] and r['source_sha256']==EXTRA_PINS[B6] and r['protocol_sha256']==PROTOCOL and r['validation_result_sha256']==EXTRA_PINS[VAL_FILE] and r['seal_sha256']==SEAL_CANON and r['completion_file_sha256']==a7.SEAL_COMPLETION,'seal_binding')
    need(r['final_calibrator_records_verified']==9 and r['context_prediction_payloads_verified']==9 and r['ensemble_probability_vectors_verified']==30 and r['maximum_objective_abs_error']<=1e-12 and r['original_p5_protected_pins_verified'] is True,'seal_counts')
    need(all(r[k]==vr[k] for k in ('final_calibrator_bundle_sha256','final_calibrator_bundle_seal_sha256','validation_membership_sha256','validation_subject_sha256','validation_ensemble_payload_sha256','validation_population')) and r['final_calibrator_seals']=={k:q['seal_sha256'] for k,q in vr['final_calibrators'].items()},'seal_calibrator_binding')
    root=u.repo/'p4e1/generated/historical-paired-evaluation-v1';marker=root/'validation-seal-v1/completion.json';pin(marker,a7.SEAL_COMPLETION);a7.check_seal_record(r,read(marker));pins[marker]=a7.SEAL_COMPLETION
    need(len(r['local_artifact_sha256'])==40,'validation_inventory')
    for rel,h in r['local_artifact_sha256'].items():
        path=root/rel;need(path.resolve()==path and path.is_relative_to(root) and 'test' not in Path(rel).parts,'validation_inventory_path');pin(path,h);pins[path]=h
    for rel in ('cxr-representations-v1/test.partial','test-inference-v1','test-inference-v1.partial','test-evaluation-v1','test-evaluation-v1.partial'):
        need(not (root/rel).exists(),'test_output_exists')
    bp=root/'validation-inference-v1/final_calibrators.json';pin(bp,r['final_calibrator_bundle_sha256']);bundle=read(bp);b6.verify_seal(bundle)
    need(bundle['seal_sha256']==r['final_calibrator_bundle_seal_sha256'] and bundle['artifact_type']=='TRCG_P7B5_HISTORICAL_VALIDATION_FINAL_CALIBRATORS_V1' and bundle['protocol_sha256']==PROTOCOL and bundle['runner_sha256']==EXTRA_PINS[B5] and bundle['ensemble_bindings']==u.bindings and bundle['no_test_access'] is True and bundle['no_model_selection'] is True and bundle['p7b6_final_seal_pending'] is True and set(bundle['calibrators'])==set(MODELS),'frozen_bundle_contract')
    for k in ('validation_membership_sha256','validation_manifest_file_sha256','validation_subject_sha256','validation_population','validation_ensemble_payload_sha256'):need(bundle[k]==r[k],'bundle_population')
    need(bundle['context_payloads']==vr['runs'],'bundle_contexts')
    for k,rec in bundle['calibrators'].items():
        b6.verify_seal(rec);md=rec['metadata'];summary=vr['final_calibrators'][k];need(rec['seal_sha256']==r['final_calibrator_seals'][k] and summary=={'slope':rec['slope'],'intercept':rec['intercept'],'optimization':rec['optimization'],'seal_sha256':rec['seal_sha256'],'ensemble_binding_sha256':md['ensemble_binding_sha256'],'raw_ensemble_probability_sha256':md['raw_ensemble_probability_sha256']},'sealed_calibrator_summary');need(md['ensemble_binding_sha256']==canon(u.bindings[k]) and md['fit_role']=='historical_validation' and md['historical_validation_accessed'] is True and md['historical_test_accessed'] is False and md['sample_weighting']=='equal_total_weight_per_subject' and md['input_transform']=='logit_of_raw_probability_mean_clipped_1e-6' and md['validation_membership_sha256']==r['validation_membership_sha256'] and md['validation_model_selection'] is False and md['development_calibrators_refit'] is False and rec['optimization']['converged'] is True and rec['slope']>=1e-8,'sealed_calibrator_scope')
    u.seal=r;u.bundle=bundle

def test_cxr_gate(d,u,a7):
    r=read(d/CFILE);v=read(d/CVFILE);need(v['status']=='PASS' and len(v['checks'])==16 and all(x is True for x in v['checks'].values()) and v['no_clinical_image_decode_or_checkpoint_deserialization_or_inference'] is True,'test_cxr_verification');need(read(d/CAFILE)==a7.auth(d/CVFILE),'test_cxr_authorization')
    for k,val in dict(source_sha256=EXTRA_PINS[A7],protocol_sha256=PROTOCOL,tensor_result_sha256=TENSORS,validation_seal_result_sha256=SEAL_HASH,validation_seal_sha256=SEAL_CANON).items():need(r[k]==v[k]==val,'test_cxr_binding')
    need(r['status']=='TEST_CXR_COMPLETE' and r['verification_sha256']==EXTRA_PINS[CVFILE] and r['authorization_sha256']==EXTRA_PINS[CAFILE] and r['episode_result_sha256']==EPISODES and r['validation_completion_file_sha256']==u.seal['completion_file_sha256'] and r['environment']==v['environment'],'test_cxr_completion')
    need(all(r[k]==n for k,n in dict(control_rows=81,control_joint_exact_rows=81,serialized_imagenet_provenance_verified=9,test_contexts=9,test_embedding_rows=11043,test_entropy_rows=11043,test_image_context_decodes=11043,test_classifier_evaluation_rows=0).items()) and r['aggregate_only'] is True and r['original_p5_protected_pins_verified'] is True and r['no_validation_image_decode_training_calibration_fit_model_selection_or_test_classifier_evaluation'] is True,'test_cxr_counts')
    need(r['test_population']==u.ep['population']['test_union']==u.tr['population']['test_union'] and r['test_primary_population']==u.ep['population']['test_conservative_primary']==u.tr['population']['test_conservative_primary'] and r['test_membership_sha256']==u.ep['membership_sha256']['test_union']==u.tr['membership_sha256']['test_union'] and r['test_primary_membership_sha256']==u.ep['membership_sha256']['test_conservative_primary']==u.tr['membership_sha256']['test_conservative_primary'],'test_membership')
    cm=grid(r['runs']);need(all(cm[k]['controls']==u.cm[k]['controls'] and cm[k]['cxr_checkpoint_sha256']==u.cm[k]['cxr_checkpoint_sha256'] and cm[k]['imagenet_source_sha256']==u.cm[k]['imagenet_source_sha256'] and cm[k]['stays']==cm[k]['embedding_rows']==cm[k]['entropy_rows']==1227 and cm[k]['test_image_chain_sha256']==r['test_image_chain_sha256'] for k in GRID),'test_cxr_grid');u.testcr=r;u.testcm=cm

def main():
    global STAGE
    p=argparse.ArgumentParser(allow_abbrev=False);p.add_argument('--inputs',type=Path,required=True);p.add_argument('--repo',type=Path,required=True);m=p.add_mutually_exclusive_group(required=True);m.add_argument('--local-synthetic',action='store_true');m.add_argument('--self-test',action='store_true');m.add_argument('--execute-test',action='store_true');p.add_argument('--verification',type=Path);p.add_argument('--authorization',type=Path);p.add_argument('--approve-local-test-inference',action='store_true');a=p.parse_args();d=a.inputs.resolve(strict=True);repo=a.repo.resolve(strict=True);a.repo=repo;sys.dont_write_bytecode=True;sys.path.insert(0,str(repo));torch.set_num_threads(1)
    for k in (B5,A7):pin(d/k,EXTRA_PINS[k])
    b5=load('_p7b7b_b5',d/B5);a7=load('_p7b7b_a7',d/A7)
    for k in (OUTER,B3,B4,'TRCG_P4E4B2B_EHR_TENSOR_GENERATOR_V1.py'):pin(d/k,b5.PINS[k])
    for k,h in b5.REPO_PINS.items():pin(repo/k,h)
    outer=load('_p7b7b_outer',d/OUTER);b3=load('_p7b7b_b3',d/B3);b4=load('_p7b7b_b4',d/B4);t=load('_p7b7b_t',d/'TRCG_P4E4B2B_EHR_TENSOR_GENERATOR_V1.py');ref=b3.quality_ref(repo/'p4/v2_pipeline.py');from src.models.trcg_encoders import EHRMortality
    api=SimpleNamespace(EHRMortality=EHRMortality,b1_ehr_collate=ref.collate,_ehr_observation_quality=ref)
    if a.local_synthetic:
        STAGE='local_synthetic';checks=synthetic(outer,b3,a7,t,ref,api,torch.device('cpu'));print(json.dumps({'status':'PASS','checks':checks,'source_sha256':sha(__file__)},sort_keys=True));return
    STAGE='upstream_metadata';[pin(d/k,h) for k,h in EXTRA_PINS.items()];b6=load('_p7b7b_b6',d/B6);u=b5.upstream(d,a,outer,b3,b4);u.pins.update({d/k:h for k,h in EXTRA_PINS.items()});sealed_inputs(d,u,a7,b6);test_cxr_gate(d,u,a7)
    need(torch.cuda.is_available() and torch.get_autocast_dtype('cuda')==torch.float16,'cuda_fp16_required');device=torch.device('cuda:0');STAGE='windows_synthetic';checks=synthetic(outer,b3,a7,t,ref,u.api,device);checks['all_nine_original_model_paths']=outer.synthetic(u.api,u.core,u.g,u.fusion,u.fapi,device,u.old.metric_values)==outer.CHECKS;need(checks['all_nine_original_model_paths'],'original_model_synthetic');checks.update(frozen_checkpoint_calibrator_grid=True,upstream_protocol_and_protected_pins=True,cuda_fp16_available=True,sealed_validation_artifacts=True,test_cxr_aggregate_and_authorization=True);env=u.s1.environment(device);import scipy;env['scipy']=scipy.__version__;ver={'artifact_type':'TRCG_P7B7B_WINDOWS_VERIFICATION_V1','status':'PASS','source_sha256':sha(__file__),'protocol_sha256':PROTOCOL,'tensor_result_sha256':TENSORS,'test_cxr_result_sha256':CXR,'validation_seal_result_sha256':SEAL_HASH,'validation_seal_sha256':SEAL_CANON,'checks':checks,'environment':env,'no_test_payload_decode_checkpoint_deserialization_or_model_execution':True,'original_p5_protected_pins_verified':True};[pin(k,h) for k,h in u.pins.items()];u.old.verify_protected(u.repo)
    if a.self_test:print(json.dumps(ver,sort_keys=True,indent=2,allow_nan=False));return
    STAGE='authorization';need(a.approve_local_test_inference and a.verification and a.authorization,'authorization_required');need(read(a.verification)==ver and read(a.authorization)==auth(a.verification),'authorization_binding');u.pins[a.verification]=sha(a.verification);u.pins[a.authorization]=sha(a.authorization);result=clinical(d,u,b3,a7,outer,ref,device,a);print(json.dumps(result,sort_keys=True,indent=2,allow_nan=False))

if __name__=='__main__':
    try:main()
    except Exception as e:
        msg=str(e);safe=type(e) in (RuntimeError,ValueError) and len(msg)<100 and all(c.isalnum() or c in '_.:-' for c in msg);print(json.dumps({'status':'STOPPED','stage':STAGE,'exception':type(e).__name__,'gate':msg if safe else None,'frames':[{'file':Path(f.filename).name,'function':f.name,'line':f.lineno} for f in traceback.extract_tb(e.__traceback__)][-6:]}),file=sys.stderr);sys.exit(1)
