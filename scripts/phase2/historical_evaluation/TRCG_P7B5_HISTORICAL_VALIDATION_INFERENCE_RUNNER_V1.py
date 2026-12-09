#!/usr/bin/env python3
"""P7B5 historical validation only. Frozen models; nine final ensemble Platt fits.
No test payload access, image decoding, training or final test authorization.
P7B6 independently seals the resulting validation artifacts.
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
CFILE='task1_p7b4_historical_validation_cxr_v1.json'
CVFILE='task1_p7b4_windows_verification_v1.json'
CAFILE='TRCG_P7B4_VALIDATION_CXR_AUTHORIZATION_V1.json'
PINS={'TRCG_P4E7B_OUTER_EVALUATION_V1.py': '91ba9f21ae6ce042647119d870008b695f8028784fc9549cc37009233a94ca0b', 'TRCG_P4E7A_CALIBRATION_RUNNER_V1.py': '9c34f80020a99363eeab85db0d487ae7a6c1edbacb8f0fc226bcf3d6eb5a38ef', 'TRCG_P7B3_HISTORICAL_EHR_TENSOR_RUNNER_V1.py': '77cc78c33ab4c2ddf61e68b008848d337aa7c8f1aab3beeaf08bd94264b7252c', 'TRCG_P7B4_HISTORICAL_VALIDATION_CXR_RUNNER_V1.py': '6d42e75213567a5a543f3fc2ab6cba5370e65d197564ee001ae75b3e20ef54f9', 'task1_p7b4_historical_validation_cxr_v1.json': '4755454b588ed4dcac5907726ae4fd27da18f62c8b0f5b32e19b88bff3a0f63f', 'task1_p7b4_windows_verification_v1.json': '7229b3dd2701c8ab7e9c38a1c5cdd6139470cc499af488814d1721778e5488fe', 'task1_p7b3_historical_ehr_tensors_v1.json': 'a5dc5b0d7685ba398c324d8fca8e7907adb78bd2f99db9791afff8d24e1abe1b', 'task1_p7b3_windows_verification_v1.json': '6c47649acaf2cf5d97c71b05f91f156716a3cff2ba7bb14b54bc15faaba894bd', 'task1_p7b2_historical_episodes_v1.json': 'e1fca8afcbd37ef311d48eb7f075548fc352182ce6e661c9f8cbd37f356546b4', 'TRCG_P7B_HISTORICAL_PAIRED_PROTOCOL_PENDING_V1.json': '4ad291da9fb4293a50acbb02f524f663e2c5e669dd6d026cf781c32ac403eae6', 'TRCG_P4E4B2B_EHR_TENSOR_GENERATOR_V1.py': 'b3de1d9a847b7120834bbef03b127710c2fd7df86f032651f625c472a1ff62bb', 'TRCG_P7B4_VALIDATION_CXR_AUTHORIZATION_V1.json': '3553ccb7d2c9ac40fa8532e9e118e7c1cf293133fb9dc564d7fa4e3b680306ab', 'TRCG_P7B3_TENSOR_AUTHORIZATION_V1.json': '8ac02cdd24af9b472d2e10039c56196300d2d1e17383ae64e543791ee931d869'}
REPO_PINS={'p5/calibration.py': 'b68688f2821ff900eededf5902cda8557aaf77f7bea99cbdea846bd98026dea1', 'p5/hashing.py': '080ec14407ac83770dcee640b7954e06399b0cc41dfefbb7e22d6aa1ffa6f9c9', 'p4/v2_pipeline.py': 'eb7038e7a15fd307936f5c364504df9a5aaee5eb10b0bb495b7188f3d9d3b86b'}
PINS['task1_p7b1_historical_metadata_preflight_v2.json']='9b6616ac8a179dc4d480c02f1a8633e3ae62dc0e4085ed0e65e8ad17360e98de'
REPO_PINS['src/models/trcg_encoders.py']='b76d7182c3a383a1751b4c7a94cb914b6afc8f6a3c28fd021fc5068c660045e2'
PROTOCOL=PINS[PFILE]; EPISODES=PINS[EFILE]; TENSORS=PINS[TFILE]; CXR=PINS[CFILE]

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
def scope(rows,n):need(len(rows)==n and len({r['stay_id'] for r in rows})==n and all(r['split']=='val' and r['primary'] is True for r in rows),'validation_scope')
def probability(p,n):return p.shape==(n,) and p.dtype==np.float64 and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()

class ValidationDataset(Dataset):
    def __init__(self,c,rows,b3,t,ref,expected):
        scope(rows,len(rows));need(len(rows)>0 and c.execute('PRAGMA integrity_check').fetchone()==('ok',),'tensor_integrity');self.rows=[];counts=Counter();chain=hashlib.sha256()
        for i,x in enumerate(c.execute('SELECT * FROM tensors ORDER BY ordinal')):
            need(i<len(rows),'extra_tensor');r=rows[i];need(x[0]==i and tuple(x[1:7])==b3.metadata(r),'tensor_identity');age,valid,n,k,m,l,b,h,a,j,q,qh=x[7:];need(valid in (0,1) and n>0 and k>0 and age==b3.age32(Fraction(r['cxr_elapsed_num'],r['cxr_elapsed_den'])),'tensor_metadata');need(b3.digest(b)==h and b3.digest(q)==qh,'tensor_digest');f=t.unpack_tensor(b,n);need(len(f['times'])==k and q==b3.quality(f,ref),'tensor_quality');anchor=None
            if valid:
                need(m>0 and l>0 and a is not None and b3.digest(a)==j,'anchor_digest');anchor=t.unpack_tensor(a,m);need(len(anchor['times'])==l,'anchor_length')
            else:need(a is None and j is None and m==0,'anchor_null')
            self.rows.append((r['stay_id'],r['subject_id'],r['label'],np.float32(age),f,anchor));chain.update(q);counts.update(dict(stays=1,final_cells=n,final_rows=k,anchor_cells=m,anchor_rows=l,final_payloads=1,anchor_payloads=valid,invalid_anchor_bypasses=1-valid))
        need(len(self.rows)==len(rows) and dict(counts)==expected['counts']==expected['primary_counts'] and chain.hexdigest()==expected['quality_chain_sha256'],'tensor_inventory');self.anchor_valid=np.asarray([r[-1] is not None for r in self.rows],dtype=np.float32)
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        sid,sub,y,age,f,a=self.rows[i];return {k:torch.as_tensor(f[k],dtype=torch.long if k=='categories' else torch.float32) for k in FIELDS},torch.tensor(float(y)),sid

def visual_payload(path,rows,b4):
    with np.load(path,allow_pickle=False) as z:v=z['cxr'].copy();e=z['cxr_prediction_entropy'].copy()
    b4.verify_rep(path,rows,v,e);return {r['stay_id']:(v[i],e[i]) for i,r in enumerate(rows)}

@torch.inference_mode()
def representations(api,model,ds,visual,device):
    # Numerical body from P4E7B; scope is a distinct historical validation adapter.
    need(isinstance(ds,ValidationDataset) and not model.training and not any(p.requires_grad for p in model.parameters()),'frozen_validation_model');need(set(visual)=={r[0] for r in ds.rows},'visual_identity')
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
    need(isinstance(ds,ValidationDataset) and not any(p.requires_grad for p in model.parameters()),'frozen_validation_ehr');model.cpu().eval();out=[];offset=0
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

def fit_final(out,rows,forbidden,bindings,membership,manifest_hash):
    from p5.calibration import fit_positive_slope_platt,PlattCalibrator
    from p5.hashing import ordered_string_hash,seal_record,verify_record_seal
    scope(rows,len(rows));ids=identity(rows);n=len(rows);need(all(np.array_equal(out[k],v) for k,v in ids.items()) and canon(rows)==membership and not set(ids['subject_id'])&set(forbidden),'calibration_scope');need(set(bindings)==set(MODELS),'calibration_model_inventory')
    records={}
    for k in MODELS:
        p=out[f'raw__{k}'];need(probability(p,n),'raw_ensemble_probability');z=logit(p);ensemble_hash=canon(bindings[k]);need(len(bindings[k])==9 and [(x['fold'],x['seed']) for x in bindings[k]]==GRID,'ensemble_binding')
        # Historical validation is the only authorized calibration role here.
        # Original fitter is used unchanged; its development-only metadata is
        # corrected and resealed before persistence, not misrepresented as P5.
        fit=fit_positive_slope_platt(z,ids['label'],ids['subject_id'],ids['stay_id'],roles=np.full(n,'calibration'),expected_calibration_subject_hash=ordered_string_hash(ids['subject_id']),forbidden_subject_ids=forbidden,raw_checkpoint_sha256=ensemble_hash,role_manifest_sha256=manifest_hash,split_fingerprint=membership,configuration_sha256=PROTOCOL,code_sha256=sha(__file__),max_iterations=1000,tolerance=1e-12)
        rec=fit.to_record();md=rec['metadata'];md.update(fit_role='historical_validation',optimizer_internal_role_alias='calibration',historical_validation_accessed=True,historical_test_accessed=False,raw_checkpoint_sha256_semantics='canonical_nine_context_ensemble_binding_not_single_checkpoint',ensemble_binding_sha256=ensemble_hash,raw_ensemble_probability_sha256=hashlib.sha256(np.ascontiguousarray(p,dtype='<f8').tobytes()).hexdigest(),input_transform='logit_of_raw_probability_mean_clipped_1e-6',validation_membership_sha256=membership,validation_model_selection=False,development_calibrators_refit=False);rec=seal_record(rec);verify_record_seal(rec,label='historical_validation_final_platt');need(rec['slope']>0 and rec['optimization']['converged'],'platt_fit');q=PlattCalibrator(rec['slope'],rec['intercept'],md,rec['optimization']).predict_proba(z);need(probability(q,n),'final_probability');out[f'final_calibrated__{k}']=q;records[k]=rec
    out['final_calibrated__late_fusion']=(out['final_calibrated__ehr']+out['final_calibrated__cxr'])/2
    return records

def auth(ver):return {'artifact_type':'TRCG_P7B5_VALIDATION_INFERENCE_AUTHORIZATION_V1','runner_sha256':sha(__file__),'protocol_sha256':PROTOCOL,'tensor_result_sha256':TENSORS,'cxr_result_sha256':CXR,'verification_sha256':sha(ver),'validation_inference':True,'model_deserialization':True,'validation_final_ensemble_calibration_fit':True,'test_payload_access':False,'test_inference':False,'image_decode':False,'training':False,'preprocessor_fit':False,'development_calibrator_refit':False,'model_selection':False,'test_evaluation':False}

def reject(fn):
    try:fn()
    except (RuntimeError,ValueError,FileExistsError):return
    raise RuntimeError('synthetic_negative_accepted')

def synthetic(outer,b3,b4,t,ref,api,device):
    from p5.hashing import seal_record,verify_record_seal
    from scipy.special import expit
    torch.manual_seed(42);rng=np.random.default_rng(54);checks={};rows=[dict(stay_id=str(i+1),subject_id=str(i//2+100),label=int(i in (1,4,6,9)),split='val',primary=True,cxr_elapsed_num=43200,cxr_elapsed_den=1,image_sha256='a'*64) for i in range(12)];n=len(rows)
    def event(i,k):
        ts=np.arange(1,k+1,dtype=np.float32);v=np.zeros((k,17),np.float32);m=v.copy();v[:,8]=i+np.arange(k);m[:,8]=1;return dict(times=ts,normalized_time=ts/np.float32(48),values=v,categories=np.zeros((k,17),np.int64),mask=m,delta=np.zeros_like(v))
    with tempfile.TemporaryDirectory() as td:
        base=Path(td);db=base/'fixture.sqlite3';counts=Counter();chain=hashlib.sha256()
        with closing(sqlite3.connect(db)) as c:
            c.execute(b3.SCHEMA)
            for i,r in enumerate(rows):
                f=event(i,2);a=event(i,1);fb,fh=t.pack_tensor(f,2);valid=int(i!=0);ab,ah=t.pack_tensor(a,1) if valid else (None,None);q=b3.quality(f,ref);chain.update(q);c.execute('INSERT INTO tensors VALUES('+','.join(['?']*19)+')',(i,*b3.metadata(r),b3.age32(Fraction(43200)),valid,2,2,valid,valid,fb,fh,ab,ah,q,b3.digest(q)));counts.update(dict(stays=1,final_cells=2,final_rows=2,anchor_cells=valid,anchor_rows=valid,final_payloads=1,anchor_payloads=valid,invalid_anchor_bypasses=1-valid))
            c.commit();expected={'counts':dict(counts),'primary_counts':dict(counts),'quality_chain_sha256':chain.hexdigest()};ds=ValidationDataset(c,rows,b3,t,ref,expected);reject(lambda:ValidationDataset(c,[{**rows[0],'split':'test'}]+rows[1:],b3,t,ref,expected));reject(lambda:ValidationDataset(c,rows[::-1],b3,t,ref,expected));checks['validation_only_and_identity']=True;c.execute("UPDATE tensors SET ehr48_sha='bad' WHERE ordinal=0");reject(lambda:ValidationDataset(c,rows,b3,t,ref,expected));checks['tensor_payload_integrity']=True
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
        bindings={k:[dict(fold=f,seed=s,checkpoint_sha256='a'*64) for f,s in GRID] for k in MODELS};reject(lambda:fit_final(mean,rows,{rows[0]['subject_id']},bindings,canon(rows),'a'*64));records=fit_final(mean,rows,set(),bindings,canon(rows),'a'*64);need(set(records)==set(MODELS) and all(v['metadata']['historical_validation_accessed'] and not v['metadata']['historical_test_accessed'] and v['metadata']['sample_weighting']=='equal_total_weight_per_subject' and v['optimization']['converged'] for v in records.values()),'final_fit');[verify_record_seal(r,label='fixture') for r in records.values()];checks['nine_final_platt_fits_and_scope']=True
        need(all(np.array_equal(mean[f'{s}__late_fusion'],(mean[f'{s}__ehr']+mean[f'{s}__cxr'])/2) for s in SCALES),'late_math');checks['late_fusion_three_scales']=True
        need(np.isfinite(logit(np.array([0.,1.]))).all(),'clip');checks['finite_clipped_logit']=True
        pp=base/'prediction.npz';outer.save_private(pp,mean);reject(lambda:outer.save_private(pp,mean));checks['private_roundtrip_no_overwrite']=True
    return checks

def upstream(d,a,outer,b3,b4):
    global STAGE
    STAGE='upstream_metadata';pins={d/k:h for k,h in PINS.items()};[pin(k,h) for k,h in pins.items()];cfg=read(d/PFILE);need(cfg['executable'] is False and not any(cfg['authorization'].values()),'nonexecutable_protocol');pins.update({d/k:h for k,h in cfg['evidence_sha256'].items()});[pin(k,h) for k,h in pins.items()]
    ep,tr,cr,cv=map(read,(d/EFILE,d/TFILE,d/CFILE,d/CVFILE));need(ep['status']=='EPISODES_COMPLETE' and ep['empty_48h_count']==0 and tr['status']=='TENSORS_COMPLETE' and cr['status']=='VALIDATION_CXR_COMPLETE' and cv['status']=='PASS' and len(cv['checks'])==12 and all(x is True for x in cv['checks'].values()),'completed_upstream');need(cr['verification_sha256']==PINS[CVFILE] and cr['authorization_sha256']==PINS[CAFILE] and cr['source_sha256']==PINS[B4] and cr['tensor_result_sha256']==TENSORS and cr['episode_result_sha256']==EPISODES and cr['protocol_sha256']==PROTOCOL and read(d/CAFILE)==b4.auth(d/CVFILE),'cxr_authorization_binding');need(cr['validation_population']==tr['population']['validation']==ep['population']['validation']=={'stays':487,'subjects':417,'deaths':70} and cr['validation_membership_sha256']==tr['membership_sha256']['validation']==ep['membership_sha256']['validation'],'validation_population');need(cr['control_rows']==cr['control_joint_exact_rows']==81 and cr['validation_embedding_rows']==cr['validation_entropy_rows']==4383 and cr['serialized_imagenet_provenance_verified']==9 and cr['test_image_decodes']==cr['test_inference_rows']==0 and cr['no_test_payload_access_training_calibration_or_evaluation'] is True,'cxr_completion');need(read(d/'TRCG_P7B3_TENSOR_AUTHORIZATION_V1.json')==b3.auth_expected(d/'task1_p7b3_windows_verification_v1.json'),'tensor_authorization');preflight_result=read(d/'task1_p7b1_historical_metadata_preflight_v2.json');need(preflight_result['status']=='PASS' and all(ep[k]==preflight_result[k] for k in ('population','membership_sha256','image_identity_chain_sha256')),'preflight_membership');preflight=grid(preflight_result['runs']);fg=grid(cfg['frozen_grid']);cm=grid(cr['runs']);need(all(cm[k]['cxr_checkpoint_sha256']==fg[k]['models']['cxr']['checkpoint_sha256'] for k in GRID),'frozen_cxr_grid')
    for key,(name,h) in outer.FILES.items():p=d/name;pin(p,h);pins[p]=h;setattr(a,key,str(p))
    s1=load('_p7b5_stage1',a.stage1_source);fusion=s1.load('_p7b5_fusion',a.fusion_source);repo,more,schedule,pf,core,g,old,j,api=s1.verified_inputs(a);pins.update(more);pins.update({repo/k:h for k,h in REPO_PINS.items()});[pin(k,h) for k,h in pins.items()];prior=fusion.inventory(read(a.pilot_result),read(a.remaining_result),pf,s1);trained=outer.fusion_inventory(fusion,a,s1,prior);fapi=fusion.import_fusion_api();cal=read(a.calibration_result);calv=read(a.calibration_verification);need(cal['status']=='CALIBRATION_COMPLETE' and cal['completed_calibration_fits']==81 and cal['completed_contexts']==9 and calv['status']=='PASS' and cal['verification_sha256']==outer.CAL_VERIFY and cal['source_sha256']==outer.CAL_SOURCE and cal['historical_holdout_episodes_not_read'] and cal['no_outer_payload_access_or_evaluation'],'development_calibration_complete');cal=grid(cal['runs']);tm=grid(read(a.tensor_result)['runs']);rm=grid(read(a.context_result)['runs']);pm=grid(pf['runs']);tb=grid(tr['bindings']);base=repo/'p4e1/generated/corrected-availability-v1';bundles={};vocab={};contexts={};bindings={k:[] for k in MODELS}
    from p5.hashing import verify_record_seal,canonical_hash
    from p5.production_runtime import build_authorized_runtime,require_context
    from p5.production_execution import _compat_context,_verify_upstream_wrapper
    from p4.v2_artifacts import stage_paths
    import pandas as pd
    old.verify_protected(repo);manifest,ledger,ledger_sha,p1,_=old.official_preflight(repo,repo/'p1r/artifacts');source=pd.read_csv(p1.source_manifest_path,dtype={'stay_id':str,'subject_id':str});source=source.loc[source.split.eq('train')].reset_index(drop=True);need(len(source)==4908 and source.stay_id.is_unique and source.subject_id.nunique()==4406 and int(source.label.sum())==736,'development_population');forbidden=set(source.subject_id)
    # Hash checkpoint bytes and bind their completion contracts before clinical forward passes.
    for f,s in GRID:
        key=(f,s);sub=Path(f'fold{f}/seed{s}');dev=tm[key];r=rm[key];p,_=prior[key];p2=trained[key];q=cal[key];frozen=fg[key];ck={'ehr':p['ehr']['best_sha256'],'cxr':r['cxr_checkpoint_sha256'],**{k:v['best_sha256'] for k,v in p2['models'].items()}};need(set(ck)==set(MODELS) and all(ck[k]==frozen['models'][k]['checkpoint_sha256'] for k in MODELS),'approved_checkpoint_inventory');need(tb[key]['ehr_checkpoint_sha256']==ck['ehr'] and q['calibrator_bundle_sha256']==frozen['calibrator_bundle_sha256']==tb[key]['calibrator_bundle_sha256'],'approved_context_binding')
        path=base/'stage3-calibration-v1'/sub/'calibrators.json';pins[path]=q['calibrator_bundle_sha256'];pin(path,pins[path]);bundles[key]=outer.check_bundle(read(path),q,dev,r,ck,verify_record_seal);need(all(bundles[key][k]['seal_sha256']==frozen['models'][k]['calibrator_seal_sha256'] for k in MODELS),'approved_calibrator_seals')
        pre=base/'ehr-tensors-v1'/sub/'ehr_preprocessor.json';pins[pre]=dev['preprocessor_file_sha256'];pin(pre,pins[pre]);fit=read(pre);need(pins[pre]==tb[key]['preprocessor_sha256'] and fit['fit_roles']==['fit'] and fit['monitor_or_development_used'] is False and fit['split_fingerprint']==tb[key]['corrected_split_fingerprint'] and canon(g.effective(fit))==tb[key]['effective_transform_sha256'],'frozen_preprocessor');vocab[key]=fit['categorical_vocab'];need(read(pre.parent/'binding.json')==dev,'development_tensor_binding');pins[pre.parent/'binding.json']=sha(pre.parent/'binding.json')
        rt=build_authorized_runtime(manifest,ledger,ledger_sha,preflight=p1,outer_fold=f,seed=s);ctx=require_context(rt);compat=_compat_context(ctx);pins[ctx.role_manifest_path]=dev['original_role_manifest_sha256'];pin(ctx.role_manifest_path,pins[ctx.role_manifest_path]);need(pins[ctx.role_manifest_path]==tb[key]['role_manifest_sha256'] and ctx.split_fingerprint==dev['original_split_fingerprint'],'development_role_binding');frame=pd.read_csv(ctx.role_manifest_path,dtype={'stay_id':str,'subject_id':str});need(all(np.array_equal(frame[k].astype(str),source[k].astype(str)) for k in ('stay_id','subject_id','label','cxr_path')) and frame.groupby('subject_id').role.nunique().max()==1,'development_identity');need(canonical_hash(frame[['stay_id','subject_id','label','role','cxr_path']].astype(str).to_dict('records'))==dev['ordered_role_identity_sha256'],'development_role_hash');need(all(v['metadata']['calibration_subject_hash']==ctx.metadata['role_subject_hashes']['calibration'] for v in bundles[key].values()),'calibrator_subject_binding');_verify_upstream_wrapper(rt,ctx,compat,'cxr_encoder');cp=stage_paths(compat,'cxr_encoder')
        for path,h in ((cp.best,ck['cxr']),(cp.complete,r['cxr_checkpoint_completion_sha256']),(cp.root/'p5.complete.json',r['cxr_checkpoint_wrapper_sha256'])):pins[path]=h;pin(path,h)
        for name,qq in [('ehr',p['ehr']),('alignment',p['alignment']),*p2['models'].items()]:
            path=base/('stage1-training-v1' if name in ('ehr','alignment') else 'stage2-fusion-v1')/sub/name;marker=read(path/'complete.json');need(marker['status']=='COMPLETE' and canon(marker['contract'])==qq['contract_sha256'] and all(marker[k]==qq[k] for k in ('contract_sha256','best_sha256','best_epoch','epochs_completed')),'checkpoint_metadata');pins[path/'complete.json']=sha(path/'complete.json');pins[path/'best.pt']=qq['best_sha256'];pin(path/'best.pt',qq['best_sha256'])
        need(p['alignment']['best_sha256']==preflight[key]['alignment_sha256'],'alignment_pin');contexts[key]=(rt,ctx,compat,ctx.metadata)
        for k in MODELS:bindings[k].append({'fold':f,'seed':s,'checkpoint_sha256':ck[k],'alignment_sha256':p['alignment']['best_sha256'],'preprocessor_sha256':tb[key]['preprocessor_sha256'],'development_calibrator_seal_sha256':bundles[key][k]['seal_sha256'],'validation_cxr_sha256':cm[key]['representation_sha256'],'validation_tensor_database_sha256':tr['splits']['val'][str(f)]['database_sha256']})
    [pin(k,h) for k,h in pins.items()];old.verify_protected(repo)
    return SimpleNamespace(repo=repo,pins=pins,ep=ep,tr=tr,cr=cr,cm=cm,tm=tm,rm=rm,pm=pm,base=base,s1=s1,fusion=fusion,fapi=fapi,core=core,g=g,old=old,api=api,schedule=schedule,prior=prior,trained=trained,bundles=bundles,vocab=vocab,contexts=contexts,bindings=bindings,forbidden=forbidden)

def clinical(d,u,b3,b4,outer,ref,device,a):
    global STAGE
    from p5.production_runtime import require_context
    from p4.v2_artifacts import load_completed_checkpoint
    from src.models.trcg_encoders import CXRMortality
    from p5.hashing import seal_record,verify_record_seal,ordered_string_hash
    import shutil
    root=u.repo/'p4e1/generated/historical-paired-evaluation-v1';epdir=root/'episodes-v1';tdir=root/'tensors-v1';cdir=root/'cxr-representations-v1'/'val';dest=root/'validation-inference-v1';partial=root/'validation-inference-v1.partial';b3.safe_dirs(u.repo,[root,epdir,tdir,cdir,epdir/'val',tdir/'val',dest,partial]);need(not dest.exists() and not partial.exists() and not (cdir.parent/'test').exists() and not (cdir.parent/'test.partial').exists(),'destination_or_test_exists')
    need(shutil.disk_usage(root).free>=2*(1<<30),'disk_space');STAGE='validation_manifest';pins=u.pins
    for path,q in ((epdir/'completion.json',u.ep),(tdir/'completion.json',u.tr),(cdir/'completion.json',u.cr)):
        need(read(path)==q,'upstream_completion_marker');pins[path]=sha(path)
    mp=epdir/'val'/'manifest.json';pins[mp]=u.ep['splits']['val']['manifest_file_sha256'];pin(mp,pins[mp]);rows=b3.manifest(read(mp),'val',u.ep);scope(rows,487);need(not set(r['subject_id'] for r in rows)&u.forbidden,'development_validation_overlap');membership=u.cr['validation_membership_sha256'];need(canon(rows)==membership and canon(sorted((r['stay_id'],r['image_sha256']) for r in rows))==u.cr['validation_image_chain_sha256'],'validation_identity')
    # No historical test database, representation or manifest is opened or hashed.
    for f in (2,3,4):
        q=u.tr['splits']['val'][str(f)];folder=tdir/'val'/f'fold{f}';b3.safe_dirs(u.repo,[folder]);db=folder/'tensors.sqlite3';bp=folder/'binding.json';pins[db]=q['database_sha256'];pins[bp]=q['binding_file_sha256'];pin(db,pins[db]);pin(bp,pins[bp]);need(db.stat().st_size==q['database_bytes'],'tensor_size');b=read(bp);need(b['split']=='val' and b['fold']==f and b['protocol_sha256']==PROTOCOL and b['episode_result_sha256']==EPISODES and b['episode_manifest_seal_sha256']==u.ep['splits']['val']['manifest_seal_sha256'] and b['episode_database_sha256']==u.ep['splits']['val']['database_sha256'] and b['tensor_cache']=={k:v for k,v in q.items() if k!='binding_file_sha256'} and b['contexts']==[v for v in u.tr['bindings'] if v['fold']==f],'tensor_store_binding')
    for f,s in GRID:
        q=u.cm[f,s];folder=cdir/f'fold{f}'/f'seed{s}';b3.safe_dirs(u.repo,[folder]);bp=folder/'binding.json';rp=folder/'representations.npz';pins[bp]=q['binding_file_sha256'];pins[rp]=q['representation_sha256'];pin(bp,pins[bp]);pin(rp,pins[rp]);need(rp.stat().st_size==q['representation_bytes'],'cxr_size');b=read(bp);verify_record_seal(b,label='validation_cxr_binding');need(b['split']=='val' and b['artifact_type']=='TRCG_P7B4_VALIDATION_CXR_CONTEXT_V1' and b['protocol_sha256']==PROTOCOL and b['tensor_result_sha256']==TENSORS and b['episode_result_sha256']==EPISODES and b['validation_membership_sha256']==membership and b['context']=={k:v for k,v in q.items() if k!='binding_file_sha256'},'cxr_store_binding')
    # Preflight every validation cache identity before any model forward pass.
    for f in (2,3,4):
        with closing(b3.ro(tdir/'val'/f'fold{f}'/'tensors.sqlite3')) as c:
            need(c.execute('SELECT stay_id,subject_id,label,primary_member,cxr_elapsed_num,cxr_elapsed_den FROM tensors ORDER BY ordinal').fetchall()==[b3.metadata(r) for r in rows],'validation_tensor_identity')
    partial.mkdir();items={};runs=[];anchor=None
    for f,s in GRID:
        STAGE=f'validation_f{f}_s{s}';key=(f,s);sub=Path(f'fold{f}/seed{s}');tr,cr=u.tm[key],u.rm[key];p1,env=u.prior[key];p2=u.trained[key];rt,ctx,compat,meta=u.contexts[key]
        with closing(b3.ro(tdir/'val'/f'fold{f}'/'tensors.sqlite3')) as c:ds=ValidationDataset(c,rows,b3,u.g,ref,u.tr['splits']['val'][str(f)])
        need(int(ds.anchor_valid.sum())==480,'valid_anchor_count');anchor=ds.anchor_valid.copy() if anchor is None else anchor;need(np.array_equal(anchor,ds.anchor_valid),'anchor_fold_identity');visual=visual_payload(cdir/sub/'representations.npz',rows,b4)
        contract={'scientific_schedule_sha256':u.s1.SCHEDULE,'integration_preflight_sha256':u.s1.PREFLIGHT,'runner_sha256':u.fusion.STAGE1,'fold':f,'seed':s,'binding':u.pm[key],'tensor_database_sha256':tr['fold_tensor_database_sha256'],'fit_monitor_cxr_sha256':{k:cr['roles'][k]['cxr_representation_sha256'] for k in ('fit','monitor')},'environment':env,'roles':['fit','monitor'],'original_protocol_sha256':u.schedule['parent_approved_file_sha256']}
        u.api.configure_reproducibility(s,device=device);ehr=u.api.EHRMortality(u.vocab[key]).to(device);al=u.api.AlignmentProjectors();cxr=CXRMortality(None);stage1=u.base/'stage1-training-v1'/sub
        outer.load_best(u.s1,stage1/'ehr',p1['ehr'],ehr,{**contract,'stage':'ehr','recipe':u.schedule['original_recipes_scalar_subset']['ehr_encoder']},pins)
        ac=outer.load_best(u.s1,stage1/'alignment',p1['alignment'],al,{**contract,'stage':'alignment','recipe':u.schedule['original_recipes_scalar_subset']['temporal_alignment'],'ehr_best_sha256':p1['ehr']['best_sha256']},pins);rh=ac['representation_hashes'];need(set(rh)=={'fit','monitor'},'training_representation_contract');cp=load_completed_checkpoint(compat,component='cxr_encoder',model=cxr,supervised=True);need(b4.provenance(cp)==u.cm[key]['imagenet_source_sha256'],'serialized_cxr_provenance');cxr.requires_grad_(False).eval();arr=representations(u.api,ehr,ds,visual,device);u.fusion.verify_arrays(arr);need(all(np.array_equal(arr[k],v) for k,v in identity(rows).items()) and np.array_equal(arr['anchor_valid'],anchor),'representation_identity');logs={'ehr':ehr_logits(u.api,ehr,ds)};logs['cxr'],error=outer.cxr_logits(cxr.head,arr)
        dep={'ehr_head_state':u.s1.state_cpu(ehr.head),'cxr_head_state':u.s1.state_cpu(cxr.head),'alignment_state':u.s1.state_cpu(al),'ehr_head':copy.deepcopy(ehr.head).cpu(),'alignment':copy.deepcopy(al).cpu(),'clinical_dim':10,'quality_dim':10}
        for name in u.fusion.MODELS:
            m=u.fusion.build_model(u.fapi,name,s,dep,torch.device('cpu'));q=p2['models'][name];required={'runner_sha256':outer.FILES['fusion_source'][1],'stage1_runner_sha256':u.fusion.STAGE1,'scientific_schedule_sha256':u.s1.SCHEDULE,'stage1_aggregate_sha256s':[u.fusion.PILOT,u.fusion.REMAINING],'fold':f,'seed':s,'model':name,'recipe':u.schedule['original_recipes_scalar_subset'][name],'stage1_ehr_sha256':p1['ehr']['best_sha256'],'stage1_alignment_sha256':p1['alignment']['best_sha256'],'cxr_checkpoint_sha256':cr['cxr_checkpoint_sha256'],'representation_hashes':rh,'roles':['fit','monitor']};outer.load_best(u.s1,u.base/'stage2-fusion-v1'/sub/name,q,m,required,pins);logs[name]=outer.fusion_logits(m,u.fusion.features(u.fapi,name,arr));del m
        need(set(logs)==set(MODELS) and all(v.shape==(487,) and np.isfinite(v).all() for v in logs.values()),'logit_inventory');raw,cal=outer.probabilities(logs,u.bundles[key]);payload={**identity(rows),'anchor_valid':anchor.copy()}
        for scale,values in [('raw',raw),('context_calibrated',cal)]:
            for k,v in values.items():payload[f'{scale}__{k}']=v
        path=partial/f'fold{f}_seed{s}.npz';h=outer.save_private(path,payload);pins[path]=h;items[key]=payload;runs.append({'fold':f,'seed':s,'stays':487,'subjects':417,'deaths':70,'valid_anchors':480,'prediction_payload_sha256':h,'prediction_payload_bytes':path.stat().st_size,'cxr_entropy_max_abs_error':error,'base_model_count':9,'derived_model_count':1,'calibrator_bundle_sha256':u.tr['bindings'][GRID.index(key)]['calibrator_bundle_sha256']});print(f'P7B5_VALIDATION_CONTEXT_COMPLETE fold={f} seed={s}',file=sys.stderr,flush=True);del arr,ds,visual,logs,ehr,al,cxr,dep;torch.cuda.empty_cache()
    STAGE='validation_ensemble_calibration';need(len(items)==9,'context_count');mean=mean_contexts(items,rows,anchor);records=fit_final(mean,rows,u.forbidden,u.bindings,membership,pins[mp]);path=partial/'validation_ensemble.npz';ensemble_hash=outer.save_private(path,mean);pins[path]=ensemble_hash;bundle=seal_record({'artifact_type':'TRCG_P7B5_HISTORICAL_VALIDATION_FINAL_CALIBRATORS_V1','protocol_sha256':PROTOCOL,'runner_sha256':sha(__file__),'validation_membership_sha256':membership,'validation_manifest_file_sha256':pins[mp],'validation_subject_sha256':ordered_string_hash(mean['subject_id']),'validation_population':u.cr['validation_population'],'validation_ensemble_payload_sha256':ensemble_hash,'context_payloads':runs,'ensemble_bindings':u.bindings,'calibrators':records,'no_test_access':True,'no_model_selection':True,'p7b6_final_seal_pending':True});verify_record_seal(bundle,label='historical_validation_bundle');bp=partial/'final_calibrators.json';write(bp,bundle);pins[bp]=sha(bp)
    STAGE='final_integrity';[pin(k,h) for k,h in pins.items()];need(all(require_context(rt).metadata==meta for rt,ctx,compat,meta in u.contexts.values()),'development_context_changed');u.old.verify_protected(u.repo);need(not dest.exists() and not (cdir.parent/'test').exists() and not (cdir.parent/'test.partial').exists(),'test_or_destination_exists');summary={k:{'slope':v['slope'],'intercept':v['intercept'],'seal_sha256':v['seal_sha256'],'ensemble_binding_sha256':v['metadata']['ensemble_binding_sha256'],'raw_ensemble_probability_sha256':v['metadata']['raw_ensemble_probability_sha256'],'optimization':v['optimization']} for k,v in records.items()};report={'artifact_type':'TRCG_P7B5_HISTORICAL_VALIDATION_INFERENCE_V1','status':'VALIDATION_INFERENCE_CALIBRATION_COMPLETE','source_sha256':sha(__file__),'protocol_sha256':PROTOCOL,'episode_result_sha256':EPISODES,'tensor_result_sha256':TENSORS,'cxr_result_sha256':CXR,'verification_sha256':sha(a.verification),'authorization_sha256':sha(a.authorization),'validation_population':u.cr['validation_population'],'validation_membership_sha256':membership,'validation_manifest_file_sha256':pins[mp],'validation_subject_sha256':bundle['validation_subject_sha256'],'validation_contexts':9,'logical_context_stays':4383,'base_model_context_stay_predictions':39447,'derived_late_context_stay_predictions':4383,'logical_model_family_stay_predictions':43830,'invalid_anchor_context_bypasses':63,'final_calibration_fits':9,'scales':list(SCALES),'model_families':list(ALL),'runs':runs,'final_calibrators':summary,'final_calibrator_bundle_sha256':pins[bp],'final_calibrator_bundle_seal_sha256':bundle['seal_sha256'],'validation_ensemble_payload_sha256':ensemble_hash,'validation_ensemble_payload_bytes':path.stat().st_size,'aggregate_only':True,'original_p5_protected_pins_verified':True,'no_test_payload_access_image_decode_training_preprocessor_fit_development_calibrator_refit_or_model_selection':True,'test_inference_rows':0,'p7b6_final_seal_pending':True};write(partial/'completion.json',report);os.rename(partial,dest);return report

def main():
    global STAGE
    p=argparse.ArgumentParser(allow_abbrev=False);p.add_argument('--inputs',type=Path,required=True);p.add_argument('--repo',type=Path,required=True);m=p.add_mutually_exclusive_group(required=True);m.add_argument('--local-synthetic',action='store_true');m.add_argument('--self-test',action='store_true');m.add_argument('--execute-validation',action='store_true');p.add_argument('--verification',type=Path);p.add_argument('--authorization',type=Path);p.add_argument('--approve-local-validation-inference',action='store_true');a=p.parse_args();d=a.inputs.resolve(strict=True);repo=a.repo.resolve(strict=True);sys.dont_write_bytecode=True;sys.path.insert(0,str(repo));torch.set_num_threads(1)
    for k in (OUTER,B3,B4,'TRCG_P4E4B2B_EHR_TENSOR_GENERATOR_V1.py'):pin(d/k,PINS[k]);
    for k,h in REPO_PINS.items():pin(repo/k,h)
    outer=load('_p7b5_outer',d/OUTER);b3=load('_p7b5_b3',d/B3);b4=load('_p7b5_b4',d/B4);t=load('_p7b5_t',d/'TRCG_P4E4B2B_EHR_TENSOR_GENERATOR_V1.py');ref=b3.quality_ref(repo/'p4/v2_pipeline.py');pin(repo/'src/models/trcg_encoders.py','b76d7182c3a383a1751b4c7a94cb914b6afc8f6a3c28fd021fc5068c660045e2');from src.models.trcg_encoders import EHRMortality
    api=SimpleNamespace(EHRMortality=EHRMortality,b1_ehr_collate=ref.collate,_ehr_observation_quality=ref)
    if a.local_synthetic:
        STAGE='local_synthetic';checks=synthetic(outer,b3,b4,t,ref,api,torch.device('cpu'));print(json.dumps({'status':'PASS','checks':checks,'source_sha256':sha(__file__)},sort_keys=True));return
    u=upstream(d,a,outer,b3,b4);need(torch.cuda.is_available() and torch.get_autocast_dtype('cuda')==torch.float16,'cuda_fp16_required');device=torch.device('cuda:0');STAGE='windows_synthetic';checks=synthetic(outer,b3,b4,t,ref,u.api,device);checks['all_nine_original_model_paths']=outer.synthetic(u.api,u.core,u.g,u.fusion,u.fapi,device,u.old.metric_values)==outer.CHECKS;need(checks['all_nine_original_model_paths'],'original_model_synthetic');checks.update(frozen_checkpoint_calibrator_grid=True,upstream_protocol_and_protected_pins=True,cuda_fp16_available=True);env=u.s1.environment(device);import scipy;env['scipy']=scipy.__version__;ver={'artifact_type':'TRCG_P7B5_WINDOWS_VERIFICATION_V1','status':'PASS','source_sha256':sha(__file__),'protocol_sha256':PROTOCOL,'tensor_result_sha256':TENSORS,'cxr_result_sha256':CXR,'checks':checks,'environment':env,'no_clinical_payload_decode_checkpoint_deserialization_or_model_execution':True,'original_p5_protected_pins_verified':True};[pin(k,h) for k,h in u.pins.items()];u.old.verify_protected(u.repo)
    if a.self_test:print(json.dumps(ver,sort_keys=True,indent=2,allow_nan=False));return
    STAGE='authorization';need(a.approve_local_validation_inference and a.verification and a.authorization,'authorization_required');need(read(a.verification)==ver and read(a.authorization)==auth(a.verification),'authorization_binding');u.pins[a.verification]=sha(a.verification);u.pins[a.authorization]=sha(a.authorization);result=clinical(d,u,b3,b4,outer,ref,device,a);print(json.dumps(result,sort_keys=True,indent=2,allow_nan=False))

if __name__=='__main__':
    try:main()
    except Exception as e:
        msg=str(e);safe=type(e) in (RuntimeError,ValueError) and len(msg)<100 and all(c.isalnum() or c in '_.:-' for c in msg);print(json.dumps({'status':'STOPPED','stage':STAGE,'exception':type(e).__name__,'gate':msg if safe else None,'frames':[{'file':Path(f.filename).name,'function':f.name,'line':f.lineno} for f in traceback.extract_tb(e.__traceback__)][-6:]}),file=sys.stderr);sys.exit(1)
