#!/usr/bin/env python3
"""P7B3: historical paired EHR tensors only. Synthetic verification then local authorization.
All clinical payloads private; no image decode, inference, fitting or raw event scan.
"""
from __future__ import annotations
import argparse, ast, hashlib, importlib.util, json, os, shutil, sqlite3, sys, tempfile, traceback
from collections import Counter
from contextlib import closing
from fractions import Fraction
from pathlib import Path
from typing import Mapping, Sequence
import numpy as np
import pandas as pd
import torch

PROTOCOL='4ad291da9fb4293a50acbb02f524f663e2c5e669dd6d026cf781c32ac403eae6'
PREFLIGHT='9b6616ac8a179dc4d480c02f1a8633e3ae62dc0e4085ed0e65e8ad17360e98de'
EPISODES='e1fca8afcbd37ef311d48eb7f075548fc352182ce6e661c9f8cbd37f356546b4'
EP_VER='c1dd363a99e02f000e13727a31734833e341df47309545004e99332c6882c368'
EP_AUTH='c1f4e2eb6b2d3eef8df90832f98c74006d5637806d1726f18dd9326764d11ee6'
EP_RUNNER='0946f323167643670b3f9b8977e7d22dc9f0b143369e5bb54a82474aab2c5563'
PROTOCOL_FILE='TRCG_P7B_HISTORICAL_PAIRED_PROTOCOL_PENDING_V1.json'
EP_FILE='task1_p7b2_historical_episodes_v1.json'
EP_VER_FILE='task1_p7b2_windows_verification_v1.json'
EP_AUTH_FILE='TRCG_P7B2_EPISODE_AUTHORIZATION_V1.json'
PINS={PROTOCOL_FILE:PROTOCOL,'task1_p7b1_historical_metadata_preflight_v2.json':PREFLIGHT,EP_FILE:EPISODES,EP_VER_FILE:EP_VER,EP_AUTH_FILE:EP_AUTH,'TRCG_P7B2_HISTORICAL_EPISODE_RUNNER_V1.py':EP_RUNNER,'TRCG_P7B1_HISTORICAL_METADATA_PREFLIGHT_V2.py':'3e8bf6b0a33cfa5721e62ffb363793443c9a11b3fdeb58be0c2b404b5dc2fba2','TRCG_P6B1_READINESS_RECONCILIATION_V1.py':'71e4c68c021786baee96cfbc4347b93c9adae4120431cc57a0ddd83d50d6c024','TRCG_PHASE2_TASK4_STATISTICS_CALIBRATION_V1.py':'9d8e7d86620ca982e91662a9929e045e38fd9b121198223dc0e9156bf38fee5f','task1_p4e4b2b_ehr_tensors_v1.json':'2a369f5a8899fd05fc2a488a00c41bcec69a629082afa89f81d69c4bb609f8ff'}
EHR='f2cbfdfdba4874deefee71863db008f55b2f207d6663434de18bdb4886b218af'
QUALITY='eb7038e7a15fd307936f5c364504df9a5aaee5eb10b0bb495b7188f3d9d3b86b'
GRID=[(f,s) for f in (2,3,4) for s in (42,43,44)]
GROUP={'val':'validation','test':'test_union'}
STAGE='setup'
SCHEMA='''CREATE TABLE tensors(ordinal INTEGER PRIMARY KEY,stay_id TEXT UNIQUE NOT NULL,subject_id TEXT NOT NULL,label INTEGER NOT NULL CHECK(label IN (0,1)),primary_member INTEGER NOT NULL CHECK(primary_member IN (0,1)),cxr_elapsed_num TEXT NOT NULL,cxr_elapsed_den TEXT NOT NULL,cxr_age REAL NOT NULL,anchor_valid INTEGER NOT NULL CHECK(anchor_valid IN (0,1)),final_cells INTEGER NOT NULL CHECK(final_cells>0),final_rows INTEGER NOT NULL CHECK(final_rows>0),anchor_cells INTEGER NOT NULL,anchor_rows INTEGER NOT NULL,ehr48 BLOB NOT NULL,ehr48_sha TEXT NOT NULL,ehrcxr BLOB,ehrcxr_sha TEXT,ehr_quality BLOB NOT NULL,ehr_quality_sha TEXT NOT NULL,CHECK((anchor_valid=0 AND anchor_cells=0 AND ehrcxr IS NULL AND ehrcxr_sha IS NULL) OR (anchor_valid=1 AND anchor_cells>0 AND anchor_rows>0 AND ehrcxr IS NOT NULL AND ehrcxr_sha IS NOT NULL)))'''
def need(ok,gate):
    if not ok:raise RuntimeError(gate)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def digest(b):return hashlib.sha256(b).hexdigest()
def canon(o):return digest(json.dumps(o,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def pin(p,h):need(Path(p).is_file() and not Path(p).is_symlink() and sha(p)==h,'pin:'+Path(p).name)
def write(p,o):
    with Path(p).open('x',encoding='utf-8',newline='\n') as f:json.dump(o,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);sys.modules[n]=m;s.loader.exec_module(m);return m
def ro(p):
    need(not any(Path(str(p)+s).exists() for s in ('-wal','-shm','-journal')),'sqlite_sidecar');c=sqlite3.connect(Path(p).resolve(strict=True).as_uri()+'?mode=ro&immutable=1',uri=True);c.execute('PRAGMA query_only=ON');return c
def safe_dirs(root,paths):
    for p in paths:need(p.resolve().is_relative_to(root) and not p.is_symlink() and not getattr(p,'is_junction',lambda:False)(),'unsafe_path')
def quality_ref(p):
    # Load only the two pinned pure tensor functions, never the model module.
    pin(p,QUALITY);tree=ast.parse(p.read_text(encoding='utf-8-sig'));names={'_ehr_observation_quality','b1_ehr_collate'};nodes=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in names];need(len(nodes)==2 and all(not x.decorator_list for x in nodes),'quality_source');ns={'np':np,'torch':torch,'Mapping':Mapping,'Sequence':Sequence};exec(compile(ast.Module(body=nodes,type_ignores=[]),'<pinned_quality>','exec'),ns);ref=ns['_ehr_observation_quality'];ref.collate=ns['b1_ehr_collate'];return ref
def quality(a,ref):
    mask=a['mask'];times=a['times'];n=len(times)
    q=ref({'lengths':torch.tensor([n]),'mask':torch.from_numpy(mask[None]),'times':torch.from_numpy(times[None])},0)
    need(q.dtype==np.float32 and q.shape==(5,) and np.isfinite(q).all() and (q>=0).all() and (q[1:]<=1.000001).all(),'quality_contract');return q.astype('<f4',copy=False).tobytes()
def age32(elapsed):
    # Round exact rational age to nearest float32; tie to even, avoiding double rounding.
    x=48-elapsed/3600;need(0<=x<=48,'elapsed_range');q=np.float32(float(x));choices=[q,np.nextafter(q,np.float32(-np.inf)),np.nextafter(q,np.float32(np.inf))];return float(min(choices,key=lambda z:(abs(Fraction(float(z))-x),int(z.view(np.uint32))&1)))
def population(rows):return {'stays':len(rows),'subjects':len({r['subject_id'] for r in rows}),'deaths':sum(r['label'] for r in rows)}
def manifest(m,split,r):
    need(m['artifact_type']=='TRCG_P7B2_PRIVATE_SPLIT_MANIFEST_V1' and m['split']==split and m['protocol_sha256']==PROTOCOL and m['preflight_sha256']==PREFLIGHT,'manifest_binding');need(m['seal_sha256']==canon({k:v for k,v in m.items() if k!='seal_sha256'})==r['splits'][split]['manifest_seal_sha256'],'manifest_seal');rows=m['rows'];need(rows==sorted(rows,key=lambda x:x['stay_id']) and len({x['stay_id'] for x in rows})==len(rows),'manifest_order');need(all(x['split']==split and type(x['primary']) is bool and type(x['label']) is int and x['label'] in (0,1) and all(isinstance(x[k],str) and x[k].isdigit() for k in ('stay_id','subject_id','hadm_id')) for x in rows),'manifest_row');g=GROUP[split];need(canon(rows)==r['membership_sha256'][g] and population(rows)==r['population'][g],'membership');primary=[x for x in rows if x['primary']]
    if split=='test':need(canon(primary)==r['membership_sha256']['test_conservative_primary'] and population(primary)==r['population']['test_conservative_primary'],'primary_membership')
    else:need(len(primary)==len(rows),'validation_membership')
    return rows

def metadata(r):return (r['stay_id'],r['subject_id'],r['label'],int(r['primary']),str(r['cxr_elapsed_num']),str(r['cxr_elapsed_den']))
def read_views(c,r,ep,t,ehr):
    x=c.execute('SELECT * FROM episodes WHERE stay_id=?',(r['stay_id'],)).fetchone();need(x is not None and tuple(x[:6])==metadata(r),'episode_identity');anchor,final,b,q,h,j=x[6:];need(anchor in (0,1) and final==1,'empty_final_or_invalid_flag');need(digest(b)==h and digest(q)==j,'episode_payload_hash');el=Fraction(r['cxr_elapsed_num'],r['cxr_elapsed_den']);need(0<=el<=172800,'elapsed_range');f=ep.unpack_frame(b);a=ep.unpack_frame(q);n,k=t.validate_frame(f,48,True,ehr.VARIABLES,ehr.clean_episode);m,l=t.validate_frame(a,el/3600,bool(anchor),ehr.VARIABLES,ehr.clean_episode);return el,anchor,f,a,(n,k,m,l)
def encode(r,frame,fit,n,k,el,t,ehr):
    sid=r['stay_id'];row=pd.Series({**r,'ehr_path':sid,'cxr_hour':float(el/3600),'cxr_age':age32(el)})
    def loader(key):need(key==sid,'loader_scope');return frame
    event=ehr.build_stay(row,fit,episode_loader=loader);need((event['stay_id'],event['subject_id'],event['label'])==(int(sid),int(r['subject_id']),r['label']) and len(event['times'])==k,'builder_identity_or_length');return t.pack_tensor(event,n)
def check_cache(path,rows,expected,t,ref):
    total=Counter();primary=Counter();chain=hashlib.sha256()
    with closing(ro(path)) as c:
        need(c.execute('PRAGMA integrity_check').fetchone()==('ok',) and c.execute('SELECT COUNT(*) FROM tensors').fetchone()==(len(rows),),'tensor_inventory')
        for i,x in enumerate(c.execute('SELECT * FROM tensors ORDER BY ordinal')):
            r=rows[i];need(x[0]==i and tuple(x[1:7])==metadata(r),'tensor_identity');age,anchor,n,k,m,l,b,h,a,j,q,qh=x[7:];el=Fraction(r['cxr_elapsed_num'],r['cxr_elapsed_den']);need(age==age32(el) and (anchor,n,k,m,l)==expected[r['stay_id']],'tensor_metadata');need(digest(b)==h and digest(q)==qh,'tensor_payload_hash');f=t.unpack_tensor(b,n);need(len(f['times'])==k and q==quality(f,ref),'quality_or_final_length')
            if anchor:need(a is not None and digest(a)==j and len(t.unpack_tensor(a,m)['times'])==l,'anchor_payload')
            else:need(a is None and j is None and m==0,'anchor_null')
            v={'stays':1,'final_cells':n,'final_rows':k,'anchor_cells':m,'anchor_rows':l,'final_payloads':1,'anchor_payloads':anchor,'invalid_anchor_bypasses':1-anchor};total.update(v)
            if r['primary']:primary.update(v)
            chain.update(q)
    return {'counts':dict(total),'primary_counts':dict(primary),'quality_chain_sha256':chain.hexdigest(),'database_sha256':sha(path),'database_bytes':path.stat().st_size}
def build_cache(path,source,rows,fit,ep,t,ehr,ref):
    expected={}
    with closing(ro(source)) as src,closing(sqlite3.connect(path)) as out:
        need(src.execute('PRAGMA integrity_check').fetchone()==('ok',) and src.execute('SELECT COUNT(*) FROM episodes').fetchone()==(len(rows),),'episode_inventory');out.execute(SCHEMA)
        for i,r in enumerate(rows):
            el,v,f,a,(n,k,m,l)=read_views(src,r,ep,t,ehr);b,h=encode(r,f,fit,n,k,el,t,ehr);q=j=None
            if v:q,j=encode(r,a,fit,m,l,el,t,ehr)
            quality_blob=quality(t.unpack_tensor(b,n),ref);out.execute('INSERT INTO tensors VALUES('+','.join(['?']*19)+')',(i,*metadata(r),age32(el),v,n,k,m,l,b,h,q,j,quality_blob,digest(quality_blob)));expected[r['stay_id']]=(v,n,k,m,l)
        out.commit()
    return check_cache(path,rows,expected,t,ref)
def reject(fn,gate):
    try:fn()
    except RuntimeError as e:need(str(e)==gate,'unexpected_negative_gate');return
    raise RuntimeError('negative_gate_failed')
def synthetic(ep,t,ehr,ref,b2):
    def frame(pairs):return pd.DataFrame([{**{v:np.nan for v in ehr.VARIABLES},'Hours':h,'Heart Rate':y} for h,y in pairs],columns=['Hours',*ehr.VARIABLES])
    f=frame([(0.,80.),(2.,100.),(48.,90.)]);a=frame([(0.,80.),(2.,95.)]);empty=f.iloc[:0].copy();fit=ehr.fit_preprocessor(pd.DataFrame([{'stay_id':'10','split':'train','ehr_path':'fixture'}]),episode_loader=lambda _:f);rows=[dict(stay_id='10',subject_id='1',hadm_id='11',label=0,primary=True,split='val',cxr_elapsed_num=72000000001,cxr_elapsed_den=10000000,cxr_path='fixture'),dict(stay_id='20',subject_id='2',hadm_id='22',label=1,primary=True,split='val',cxr_elapsed_num=0,cxr_elapsed_den=1,cxr_path='fixture')];checks={}
    with tempfile.TemporaryDirectory() as tmp:
        src=Path(tmp)/'episodes.sqlite3';out=Path(tmp)/'tensors.sqlite3'
        with closing(sqlite3.connect(src)) as c:
            c.execute(b2.SCHEMA)
            for r,fr,v in zip(rows,(a,empty),(1,0)):
                b=ep.pack_frame(f);q=ep.pack_frame(fr);c.execute('INSERT INTO episodes VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',(*metadata(r),v,1,b,q,digest(b),digest(q)))
            c.commit()
        report=build_cache(out,src,rows,fit,ep,t,ehr,ref);need(report['counts']=={'stays':2,'final_cells':6,'final_rows':6,'anchor_cells':2,'anchor_rows':2,'final_payloads':2,'anchor_payloads':1,'invalid_anchor_bypasses':1},'fixture_counts');checks['two_view_storage_and_null_bypass']=True
        with closing(ro(out)) as c:
            for r,fr,x in zip(rows,(a,empty),c.execute('SELECT ehr48,ehrcxr,ehr_quality FROM tensors ORDER BY ordinal')):
                el=Fraction(r['cxr_elapsed_num'],r['cxr_elapsed_den']);row=pd.Series({**r,'ehr_path':'fixture','cxr_hour':float(el/3600),'cxr_age':age32(el)});orig=ehr.build_stay(row,fit,episode_loader=lambda _:f);z=t.unpack_tensor(x[0],3);need(all(np.array_equal(np.asarray(orig[k]),z[k]) for k in t.FIELDS),'original_final_parity')
                if len(fr):
                    orig=ehr.build_stay(row,fit,episode_loader=lambda _:fr);z=t.unpack_tensor(x[1],2);need(all(np.array_equal(np.asarray(orig[k]),z[k]) for k in t.FIELDS),'original_anchor_parity')
                else:need(x[1] is None,'invalid_anchor_payload')
                arrays=t.unpack_tensor(x[0],3);sample={k:torch.as_tensor(arrays[k]) for k in ('times','values','categories','mask','delta')};batch=ref.collate([(sample,torch.tensor(0.),'fixture')])[0];need(x[2]==ref(batch,0).astype('<f4',copy=False).tobytes(),'quality_parity')
        checks['original_six_array_parity']=True;checks['original_quality_parity']=True
        with closing(sqlite3.connect(src)) as c:c.execute('UPDATE episodes SET final_valid=0 WHERE stay_id=\'10\'');c.commit()
        with closing(ro(src)) as c:reject(lambda:read_views(c,rows[0],ep,t,ehr),'empty_final_or_invalid_flag')
        checks['empty_final_rejected']=True
        with closing(sqlite3.connect(src)) as c:c.execute('UPDATE episodes SET final_valid=1,ehr48_sha=\'bad\' WHERE stay_id=\'10\'');c.commit()
        with closing(ro(src)) as c:reject(lambda:read_views(c,rows[0],ep,t,ehr),'episode_payload_hash');reject(lambda:read_views(c,{**rows[0],'subject_id':'99'},ep,t,ehr),'episode_identity')
        checks['corrupt_episode_rejected']=True;checks['identity_mismatch_rejected']=True
        with closing(sqlite3.connect(out)) as c:c.execute("UPDATE tensors SET ehr48_sha='bad' WHERE ordinal=0");c.commit()
        reject(lambda:check_cache(out,rows,{'10':(1,3,3,2,2),'20':(0,3,3,0,0)},t,ref),'tensor_payload_hash');checks['corrupt_tensor_rejected']=True
    need(age32(Fraction(0))==48 and age32(Fraction(172800))==0 and age32(Fraction(72000000001,10000000))==46,'age_fixture');checks['rational_age_float32']=True
    need(t.effective({**fit,'split_fingerprint':'a','preprocessing_hash':'b'})==t.effective({**fit,'split_fingerprint':'c','preprocessing_hash':'d'}) and t.effective(fit)!=t.effective({**fit,'numeric_stats':{}}),'transform_fixture');checks['effective_transform_sharing_guard']=True
    # Manifest isolation and seal tested with synthetic digest bindings only.
    m=b2.sealed(rows,'val');r={'splits':{'val':{'manifest_seal_sha256':m['seal_sha256']}},'membership_sha256':{'validation':canon(rows)},'population':{'validation':population(rows)}};need(manifest(m,'val',r)==rows,'manifest_fixture');reject(lambda:manifest(m,'test',r),'manifest_binding');reject(lambda:manifest({**m,'seal_sha256':'bad'},'val',r),'manifest_seal');checks['manifest_seal_and_split_isolation']=True
    test=[{**x,'split':'test','primary':i==0} for i,x in enumerate(rows)];tm=b2.sealed(test,'test');tr={'splits':{'test':{'manifest_seal_sha256':tm['seal_sha256']}},'membership_sha256':{'test_union':canon(test),'test_conservative_primary':canon(test[:1])},'population':{'test_union':population(test),'test_conservative_primary':population(test[:1])}};need(manifest(tm,'test',tr)==test,'test_primary_fixture');reject(lambda:manifest(tm,'test',{**tr,'membership_sha256':{**tr['membership_sha256'],'test_conservative_primary':'bad'}}),'primary_membership');checks['primary_subset_binding']=True
    return checks

def auth_expected(ver):return {'artifact_type':'TRCG_P7B3_TENSOR_AUTHORIZATION_V1','runner_sha256':sha(__file__),'protocol_sha256':PROTOCOL,'episode_result_sha256':EPISODES,'verification_sha256':sha(ver),'tensor_generation':True,'raw_event_scan':False,'image_decode':False,'model_deserialization':False,'model_inference':False,'training':False,'preprocessor_fit':False,'calibration_fit':False,'evaluation':False}
def main():
    global STAGE
    p=argparse.ArgumentParser(allow_abbrev=False);p.add_argument('--repo',type=Path,required=True);p.add_argument('--inputs',type=Path,required=True);m=p.add_mutually_exclusive_group(required=True);m.add_argument('--self-test',action='store_true');m.add_argument('--execute-tensors',action='store_true');p.add_argument('--approve-local-tensor-generation',action='store_true');p.add_argument('--verification',type=Path);p.add_argument('--authorization',type=Path);a=p.parse_args();need(a.execute_tensors or not any((a.approve_local_tensor_generation,a.verification,a.authorization)),'synthetic_scope');sys.dont_write_bytecode=True
    repo=a.repo.resolve(strict=True);d=a.inputs.resolve(strict=True);pins={d/k:h for k,h in PINS.items()};pins.update({repo/'p1r/ehr.py':EHR,repo/'p4/v2_pipeline.py':QUALITY});[pin(k,h) for k,h in pins.items()];cfg=read(d/PROTOCOL_FILE);need(not cfg['executable'] and not any(cfg['authorization'].values()),'protocol_scope');pins.update({d/k:h for k,h in cfg['evidence_sha256'].items()});[pin(k,h) for k,h in pins.items()]
    r=read(d/EP_FILE);pre=read(d/'task1_p7b1_historical_metadata_preflight_v2.json');ver=read(d/EP_VER_FILE);need(r['status']=='EPISODES_COMPLETE' and r['empty_48h_count']==0 and not r['blocked_tensor_generation'] and r['raw_episode_roundtrips']==3428 and r['verification_sha256']==EP_VER and r['authorization_sha256']==EP_AUTH and r['source_sha256']==EP_RUNNER and r['protocol_sha256']==PROTOCOL and r['preflight_sha256']==PREFLIGHT and all(r[k]==pre[k] for k in ('population','membership_sha256','image_identity_chain_sha256')) and all(r[k] for k in ('aggregate_only','private_split_stores','temporary_staging_cleaned','original_p5_protected_pins_verified','no_tensors_image_decode_model_inference_training_calibration_or_evaluation')),'episode_gate');need(ver['status']=='PASS' and len(ver['checks'])==8 and all(ver['checks'].values()),'episode_verification');need(read(d/EP_AUTH_FILE)=={'artifact_type':'TRCG_P7B2_EPISODE_AUTHORIZATION_V1','runner_sha256':EP_RUNNER,'protocol_sha256':PROTOCOL,'preflight_sha256':PREFLIGHT,'verification_sha256':EP_VER,'raw_event_scan':True,'episode_generation':True,'tensor_generation':False,'image_decode':False,'model_inference':False,'training':False,'calibration_fit':False,'evaluation':False},'episode_authorization')
    sys.path.insert(0,str(repo));import p1r.ehr as ehr
    need(Path(ehr.__file__).resolve()==(repo/'p1r/ehr.py').resolve(),'ehr_origin');ep=load('_p7b3_ep',d/'TRCG_P4E4B1_EPISODE_GENERATOR_DRAFT_V1.py');t=load('_p7b3_t',d/'TRCG_P4E4B2B_EHR_TENSOR_GENERATOR_V1.py');b2=load('_p7b3_b2',d/'TRCG_P7B2_HISTORICAL_EPISODE_RUNNER_V1.py');ready=load('_p7b3_ready',d/'TRCG_P6B1_READINESS_RECONCILIATION_V1.py');old=load('_p7b3_old',d/'TRCG_PHASE2_TASK4_STATISTICS_CALIBRATION_V1.py');pins.update({d/k:h for k,h in ready.PINS.items()});[pin(k,h) for k,h in pins.items()];ref=quality_ref(repo/'p4/v2_pipeline.py');old.verify_protected(repo)
    STAGE='frozen_preprocessors';runs=ready.inventory(read(d/'task1_p4e4b2b_ehr_tensors_v1.json')['runs']);pr=ready.inventory(pre['runs']);chains=ready.chain(repo,d);need(chains==read(d/'task1_p6b1_readiness_reconciliation_v1.json')['frozen_chains'] and all(x['pass'] for x in chains),'frozen_ehr_chain');fits={};effective={};bindings=[]
    for f,s in GRID:
        q=runs[f,s];path=repo/'p4e1/generated/corrected-availability-v1/ehr-tensors-v1'/f'fold{f}'/f'seed{s}'/'ehr_preprocessor.json';h=q['preprocessor_file_sha256'];need(h==pr[f,s]['preprocessor_sha256'] and q['original_role_manifest_sha256']==pr[f,s]['role_manifest_sha256'],'preflight_transform_binding');pins[path]=h;pin(path,h);fit=read(path);eff=t.effective(fit);need(canon(eff)==q['effective_transform_sha256'] and fit['fit_split']=='train' and fit['fit_roles']==['fit'] and fit['monitor_or_development_used'] is False and fit['split_fingerprint']==q['corrected_split_fingerprint'] and fit['preprocessing_hash']==q['preprocessing_hash']==canon({k:v for k,v in fit.items() if k!='preprocessing_hash'}),'frozen_transform');
        if f in fits:need(eff==effective[f],'seed_transform_difference')
        else:fits[f]=fit;effective[f]=eff
        bindings.append({'fold':f,'seed':s,'preprocessor_sha256':h,'effective_transform_sha256':canon(eff),'corrected_split_fingerprint':q['corrected_split_fingerprint'],'role_manifest_sha256':q['original_role_manifest_sha256'],'ehr_checkpoint_sha256':chains[len(bindings)]['checks']['checkpoint']['actual'],'calibrator_bundle_sha256':chains[len(bindings)]['checks']['calibrator']['actual']})
    need(len(bindings)==9 and len({canon(x) for x in effective.values()})==3,'fold_transform_inventory');STAGE='synthetic';checks=synthetic(ep,t,ehr,ref,b2);checks.update(nine_frozen_transform_bindings=True,three_exact_seed_sharing_groups=True)
    verification={'artifact_type':'TRCG_P7B3_WINDOWS_VERIFICATION_V1','status':'PASS','source_sha256':sha(__file__),'protocol_sha256':PROTOCOL,'episode_result_sha256':EPISODES,'checks':checks,'bindings':bindings,'runtime':{'python':sys.version.split()[0],'numpy':np.__version__,'pandas':pd.__version__,'torch':torch.__version__},'original_p5_protected_pins_verified':True,'no_clinical_episode_payload_access_or_model_execution':True};[pin(k,h) for k,h in pins.items()];old.verify_protected(repo)
    if a.self_test:print(json.dumps(verification,sort_keys=True,indent=2,allow_nan=False));return
    STAGE='authorization';need(a.approve_local_tensor_generation and a.verification and a.authorization,'authorization_required');need(read(a.verification)==verification and read(a.authorization)==auth_expected(a.verification),'authorization_binding');pins[a.verification]=sha(a.verification);pins[a.authorization]=sha(a.authorization)
    STAGE='episode_inventory';root=repo/'p4e1/generated/historical-paired-evaluation-v1';source=root/'episodes-v1';dest=root/'tensors-v1';partial=root/'tensors-v1.partial';safe_dirs(repo,[root.parent.parent,root.parent,root,source,dest,partial,source/'val',source/'test']);need(not dest.exists() and not partial.exists(),'destination_exists');need(shutil.disk_usage(root).free>=2*(1<<30),'disk_space');need(read(source/'completion.json')==r,'episode_completion_marker');pins[source/'completion.json']=sha(source/'completion.json');rows={}
    for split in GROUP:
        sub=source/split;summary=r['splits'][split];pins[sub/'manifest.json']=summary['manifest_file_sha256'];pins[sub/'episodes.sqlite3']=summary['database_sha256'];pin(sub/'manifest.json',pins[sub/'manifest.json']);pin(sub/'episodes.sqlite3',pins[sub/'episodes.sqlite3']);need((sub/'episodes.sqlite3').stat().st_size==summary['database_bytes'],'episode_db_size');rows[split]=manifest(read(sub/'manifest.json'),split,r)
    need(not ({x['subject_id'] for x in rows['val']}&{x['subject_id'] for x in rows['test']}) and not ({x['stay_id'] for x in rows['val']}&{x['stay_id'] for x in rows['test']}),'split_overlap');need(canon(sorted((x['stay_id'],x['image_sha256']) for rr in rows.values() for x in rr))==r['image_identity_chain_sha256'],'image_identity_chain')
    # Reconcile all source counts in each fold; validation and test never share a DB.
    def expected(k):
        v=r['view_counts'][k];f=v['ehr_at_48h'];a=v['ehr_at_cxr'];n=f['stays'];invalid=a['zero_observed_cells'];return {'stays':n,'final_cells':f['observed_cells'],'final_rows':f['episode_rows'],'anchor_cells':a['observed_cells'],'anchor_rows':a['episode_rows'],'final_payloads':n,'anchor_payloads':n-invalid,'invalid_anchor_bypasses':invalid}
    partial.mkdir();reports={}
    # Deliberately preserve partial directory on failure; never overwrite or delete evidence.
    for split in GROUP:
        sub=partial/split;sub.mkdir();reports[split]={}
        for f in (2,3,4):
            STAGE=f'tensor_{split}_fold{f}';folder=sub/f'fold{f}';folder.mkdir();q=build_cache(folder/'tensors.sqlite3',source/split/'episodes.sqlite3',rows[split],fits[f],ep,t,ehr,ref);need(q['counts']==expected(split) and q['primary_counts']==expected('test_primary' if split=='test' else 'val'),'tensor_aggregate_counts');q['effective_transform_sha256']=canon(effective[f]);reports[split][str(f)]=q;write(folder/'binding.json',{'split':split,'fold':f,'episode_database_sha256':r['splits'][split]['database_sha256'],'episode_manifest_seal_sha256':r['splits'][split]['manifest_seal_sha256'],'protocol_sha256':PROTOCOL,'episode_result_sha256':EPISODES,'tensor_cache':q,'contexts':[b for b in bindings if b['fold']==f]});q['binding_file_sha256']=sha(folder/'binding.json');print(f'P7B3_FOLD_COMPLETE {split} {f}',file=sys.stderr,flush=True)
        need(len({x['quality_chain_sha256'] for x in reports[split].values()})==1,'quality_fold_mismatch')
    STAGE='final_integrity';[pin(k,h) for k,h in pins.items()];need(ready.chain(repo,d)==chains,'frozen_chain_changed');old.verify_protected(repo)
    for split,ff in reports.items():
        for f,q in ff.items():
            pin(partial/split/f'fold{f}'/'tensors.sqlite3',q['database_sha256']);pin(partial/split/f'fold{f}'/'binding.json',q['binding_file_sha256'])
    counts=Counter()
    for ff in reports.values():
        for q in ff.values():counts.update(q['counts'])
    need((counts['final_payloads'],counts['anchor_payloads'],counts['invalid_anchor_bypasses'])==(5142,5070,72),'physical_counts')
    report={'artifact_type':'TRCG_P7B3_HISTORICAL_EHR_TENSORS_V1','status':'TENSORS_COMPLETE','source_sha256':sha(__file__),'protocol_sha256':PROTOCOL,'episode_result_sha256':EPISODES,'verification_sha256':sha(a.verification),'authorization_sha256':sha(a.authorization),'population':r['population'],'membership_sha256':r['membership_sha256'],'image_identity_chain_sha256':r['image_identity_chain_sha256'],'splits':reports,'bindings':bindings,'physical_final_tensors':5142,'physical_anchor_tensors':5070,'physical_invalid_anchor_bypasses':72,'logical_final_tensors':15426,'logical_anchor_tensors':15210,'logical_invalid_anchor_bypasses':216,'private_split_stores':True,'aggregate_only':True,'original_p5_protected_pins_verified':True,'no_raw_scan_image_decode_model_deserialization_inference_training_preprocessor_fit_calibration_or_evaluation':True};write(partial/'completion.json',report);need(not dest.exists(),'destination_exists');os.rename(partial,dest);print(json.dumps(report,sort_keys=True,indent=2,allow_nan=False))
if __name__=='__main__':
    try:main()
    except Exception as e:
        msg=str(e);safe=type(e) is RuntimeError and len(msg)<100 and all(c.isalnum() or c in '_.:-' for c in msg);print(json.dumps({'status':'STOPPED','stage':STAGE,'exception':type(e).__name__,'gate':msg if safe else None,'frames':[{'file':Path(f.filename).name,'function':f.name,'line':f.lineno} for f in traceback.extract_tb(e.__traceback__)][-6:]}),file=sys.stderr);sys.exit(1)
