#!/usr/bin/env python3
"""P6B4B: frozen-transform EHR-only tensor caches. No raw event reads or model execution.
Self-test uses synthetic episodes only. Actual transformation requires local authorization.
All clinical payloads stay local; stdout aggregate only.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, os, shutil, sqlite3, sys, tempfile, traceback
from pathlib import Path
from contextlib import closing
import numpy as np
import pandas as pd

PINS={
'TRCG_P6B4A_EPISODE_GENERATOR_V1.py':'97542b4cc111294167c255ed5c0adc92af10b28565217cb882981aacbaf0314b',
'TRCG_P6B3_EHR_ONLY_ADAPTER_V1.py':'fc244dfd40015f3e5c073d76425cf9d204fcc16d12c6eca8fe769127b43cb754',
'TRCG_P6B2_GENUINE_NO_AP_PROTOCOL_PENDING_V1.json':'1c09c31f654508eea0ac663125f1127d35b7a00ea8be0aa59f98f9e796aff245',
'task1_p6b4a_episodes_v1.json':'71a3e2818bc1429f5f5c787f8c4d3777f75960b44019d690e0a4c5269e034404',
'task1_p6b4a_metadata_preflight_v1.json':'a71a8c7d1f4dd773f42b3fd179e3073452079b91622c4ceb0a990f2e0cc10202',
'task1_p6b3_windows_verification_v1.json':'5bb4376e4ea7ebbc93d053a9c15dba43c032c8745ff906cc92a22197f1956474',
'task1_p6b1_readiness_reconciliation_v1.json':'3ef11c0d426488fb401f0a0333a15961fbad52fb8a8dd59c8b91c59b695d0ab3',
'TRCG_P6B1_READINESS_RECONCILIATION_V1.py':'71e4c68c021786baee96cfbc4347b93c9adae4120431cc57a0ddd83d50d6c024',
'TRCG_P4E4B1_EPISODE_GENERATOR_DRAFT_V1.py':'7adadaa7750429cd3ee788c0d056231722e80edcdfc0a6e092e1de127aa1320a',
'TRCG_P4E4B2B_EHR_TENSOR_GENERATOR_V1.py':'b3de1d9a847b7120834bbef03b127710c2fd7df86f032651f625c472a1ff62bb',
'TRCG_PHASE2_TASK4_STATISTICS_CALIBRATION_V1.py':'9d8e7d86620ca982e91662a9929e045e38fd9b121198223dc0e9156bf38fee5f',
}
EHR='f2cbfdfdba4874deefee71863db008f55b2f207d6663434de18bdb4886b218af'
GRID=[(f,s) for f in (2,3,4) for s in (42,43,44)]
SCHEMA='''CREATE TABLE tensors(ordinal INTEGER PRIMARY KEY,stay_id TEXT UNIQUE NOT NULL,subject_id TEXT NOT NULL,label INTEGER NOT NULL CHECK(label IN (0,1)),primary_member INTEGER NOT NULL CHECK(primary_member IN (0,1)),observed_cells INTEGER NOT NULL CHECK(observed_cells>0),episode_rows INTEGER NOT NULL CHECK(episode_rows>0),ehr48 BLOB NOT NULL,ehr48_sha TEXT NOT NULL)'''
STAGE='setup'
def need(ok,tag):
    if not ok:raise RuntimeError(tag)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def digest(b):return hashlib.sha256(b).hexdigest()
def canon(x):return digest(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
def pin(p,h):need(Path(p).is_file() and not Path(p).is_symlink() and sha(p)==h,'pin:'+Path(p).name)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,x):
    with Path(p).open('x',encoding='utf-8',newline='\n') as f:json.dump(x,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def load(name,p):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
def ro(p):
    need(not any(Path(str(p)+x).exists() for x in ('-wal','-shm','-journal')),'sqlite_sidecar');c=sqlite3.connect(Path(p).resolve(strict=True).as_uri()+'?mode=ro&immutable=1',uri=True);c.execute('PRAGMA query_only=ON');return c
def population(rows):
    need(len({r['stay_id'] for r in rows})==len(rows),'manifest_duplicate')
    need(all(type(r['primary']) is bool and type(r['label']) is int and r['label'] in (0,1) and all(isinstance(r[k],str) and r[k].isdigit() for k in ('stay_id','subject_id','hadm_id')) for r in rows),'manifest_row_schema')
    def one(rs):return {'stays':len(rs),'subjects':len({r['subject_id'] for r in rs}),'deaths':sum(r['label'] for r in rs),'membership_sha256':canon(sorted((r['stay_id'],r['subject_id'],r['label']) for r in rs))}
    return {'primary':one([r for r in rows if r['primary']]),'sensitivity':one(rows)}
def check_manifest(m,expected):
    need(m['artifact_type']=='TRCG_P6B4A_PRIVATE_MANIFEST_V1' and m['seal_sha256']==canon({k:v for k,v in m.items() if k!='seal_sha256'}),'manifest_seal')
    rows=m['rows'];need(rows==sorted(rows,key=lambda r:r['stay_id']),'manifest_order');need(population(rows)==expected==m['population'],'membership');return rows

def read_episode(c,r,ep,t,ehr):
    q=c.execute('SELECT subject_id,label,primary_member,observed_cells,episode_rows,ehr48,ehr48_sha FROM episodes WHERE stay_id=?',(r['stay_id'],)).fetchone()
    need(q is not None,'missing_episode');sub,y,primary,n,k,b,h=q
    need((sub,y,primary)==(r['subject_id'],r['label'],int(r['primary'])),'episode_identity');need(n>0 and k>0,'empty_episode_requires_review');need(digest(b)==h,'episode_payload_hash')
    frame=ep.unpack_frame(b);need(t.validate_frame(frame,48,True,ehr.VARIABLES,ehr.clean_episode)==(n,k),'episode_observations');return frame,n,k

def check_cache(path,rows,counts,t):
    with closing(ro(path)) as c:
        need(c.execute('PRAGMA integrity_check').fetchone()==('ok',),'tensor_integrity');need(c.execute('SELECT COUNT(*) FROM tensors').fetchone()==(len(rows),),'tensor_count')
        for i,q in enumerate(c.execute('SELECT * FROM tensors ORDER BY ordinal')):
            j,sid,sub,y,primary,n,k,b,h=q;r=rows[i];need((j,sid,sub,y,primary,n,k)==(i,r['stay_id'],r['subject_id'],r['label'],int(r['primary']),*counts[sid]),'tensor_identity');need(digest(b)==h,'tensor_payload_hash');a=t.unpack_tensor(b,n);need(len(a['times'])==k,'tensor_length');
    return len(rows)

def build_cache(path,source,rows,fit,ad,ep,t,ehr,fold,progress=True):
    build=ad.tensor_builder(ehr);counts={};cells=length=0
    with closing(ro(source)) as src,closing(sqlite3.connect(path)) as out:
        need(src.execute('SELECT COUNT(*) FROM episodes').fetchone()==(len(rows),),'episode_count');out.execute(SCHEMA)
        for i,r in enumerate(rows):
            f,n,k=read_episode(src,r,ep,t,ehr);sid=r['stay_id'];row=pd.Series({**r,'ehr_path':sid});event=build(row,fit,episode_loader=lambda key:f if key==sid else (_ for _ in ()).throw(RuntimeError('loader_scope')))
            need((event['stay_id'],event['subject_id'],event['label'])==(int(sid),int(r['subject_id']),r['label']),'builder_identity');need(len(event['times'])==k,'tensor_length');b,h=t.pack_tensor(event,n);out.execute('INSERT INTO tensors VALUES(?,?,?,?,?,?,?,?,?)',(i,sid,r['subject_id'],r['label'],int(r['primary']),n,k,b,h));counts[sid]=(n,k);cells+=n;length+=k
            if progress and (i+1)%500==0:print(f'P6B4B_TENSORS fold={fold} stays={i+1}/{len(rows)}',file=sys.stderr,flush=True)
        out.commit()
    verified=check_cache(path,rows,counts,t)
    return {'fold':fold,'stays':len(rows),'verified_payloads':verified,'observed_cells':cells,'episode_rows':length,'database_sha256':sha(path),'database_bytes':path.stat().st_size}

def self_test(ad,ep,t,ehr):
    def reject(fn):
        try:fn()
        except (RuntimeError,ValueError,KeyError):return
        raise RuntimeError('negative_gate_failed')
    rows=[dict(stay_id='100',subject_id='1',hadm_id='10',label=0,primary=True),dict(stay_id='200',subject_id='2',hadm_id='20',label=1,primary=False)]
    frames=[pd.DataFrame([{**{v:np.nan for v in ehr.VARIABLES},'Hours':h,'Heart Rate':float(y)} for h,y in ((1,80),(2,100))]),pd.DataFrame([{**{v:np.nan for v in ehr.VARIABLES},'Hours':h,'Heart Rate':float(y)} for h,y in ((0,90),(48,110))])]
    # Fixture-only training fit; no real preprocessor fitting in execution.
    fit=ehr.fit_preprocessor(pd.DataFrame([dict(stay_id=100,split='train',ehr_path='fixture')]),episode_loader=lambda _:frames[0]);checks={}
    with tempfile.TemporaryDirectory() as tmp:
        src=Path(tmp)/'episodes.sqlite3';out=Path(tmp)/'tensors.sqlite3';m={'artifact_type':'TRCG_P6B4A_PRIVATE_MANIFEST_V1','rows':rows,'population':population(rows)};m['seal_sha256']=canon(m);need(check_manifest(m,population(rows))==rows,'fixture_manifest');reject(lambda:check_manifest({**m,'seal_sha256':'wrong'},population(rows)));checks['manifest_seal_and_membership']=True
        with closing(sqlite3.connect(src)) as c:
            c.execute('CREATE TABLE episodes(stay_id TEXT PRIMARY KEY,subject_id TEXT,label INTEGER,primary_member INTEGER,observed_cells INTEGER,episode_rows INTEGER,ehr48 BLOB,ehr48_sha TEXT)')
            for r,f in zip(rows,frames):
                b=ep.pack_frame(f);c.execute('INSERT INTO episodes VALUES(?,?,?,?,?,?,?,?)',(r['stay_id'],r['subject_id'],r['label'],int(r['primary']),2,2,b,digest(b)))
            c.commit()
        a=build_cache(out,src,rows,fit,ad,ep,t,ehr,0,False);need(a['verified_payloads']==2 and a['observed_cells']==4,'fixture_cache');checks['persisted_tensor_roundtrip']=True
        with closing(ro(out)) as c:
            for r,f,q in zip(rows,frames,c.execute('SELECT ehr48 FROM tensors ORDER BY ordinal')):
                e=ehr.build_stay(pd.Series({**r,'ehr_path':'fixture','cxr_hour':1,'cxr_age':47,'cxr_path':'synthetic_only'}),fit,episode_loader=lambda _:f);v=t.unpack_tensor(q[0],2);need(all(np.array_equal(np.asarray(e[k]),v[k]) for k in t.FIELDS),'fixture_parity')
        checks['original_tensor_array_parity']=True
        with closing(sqlite3.connect(src)) as c:c.execute("UPDATE episodes SET observed_cells=0 WHERE stay_id='100'");c.commit()
        with closing(ro(src)) as c:reject(lambda:read_episode(c,rows[0],ep,t,ehr))
        checks['empty_episode_rejected']=True
        with closing(sqlite3.connect(src)) as c:c.execute("UPDATE episodes SET observed_cells=2,ehr48_sha='bad' WHERE stay_id='100'");c.commit()
        with closing(ro(src)) as c:reject(lambda:read_episode(c,rows[0],ep,t,ehr))
        checks['corrupt_episode_rejected']=True
        with closing(sqlite3.connect(out)) as c:c.execute("UPDATE tensors SET subject_id='9' WHERE ordinal=0");c.commit()
        reject(lambda:check_cache(out,rows,{'100':(2,2),'200':(2,2)},t));checks['identity_mismatch_rejected']=True
    need(t.effective({**fit,'split_fingerprint':'a','preprocessing_hash':'b'})==t.effective({**fit,'split_fingerprint':'c','preprocessing_hash':'d'}),'fixture_share');need(t.effective(fit)!=t.effective({**fit,'numeric_stats':{}}),'fixture_different');checks['effective_transform_sharing_guard']=True
    return checks

def main():
    global STAGE
    p=argparse.ArgumentParser(allow_abbrev=False);p.add_argument('--repo',type=Path,required=True);p.add_argument('--inputs',type=Path,required=True);p.add_argument('--self-test',action='store_true');p.add_argument('--execute-tensors',action='store_true');p.add_argument('--approve-local-tensor-generation',action='store_true');p.add_argument('--verification',type=Path);p.add_argument('--authorization',type=Path);a=p.parse_args();need(a.self_test!=a.execute_tensors,'mode');need(a.execute_tensors or not any((a.verification,a.authorization,a.approve_local_tensor_generation)),'synthetic_scope')
    repo=a.repo.resolve(strict=True);d=a.inputs.resolve(strict=True);pins={d/n:h for n,h in PINS.items()};pins[repo/'p1r/ehr.py']=EHR
    for path,h in pins.items():pin(path,h)
    sys.path.insert(0,str(repo));sys.dont_write_bytecode=True
    config=read(d/'TRCG_P6B2_GENUINE_NO_AP_PROTOCOL_PENDING_V1.json');need(not config['executable'] and not any(config['authorization'].values()),'protocol_scope');protocol= PINS['TRCG_P6B2_GENUINE_NO_AP_PROTOCOL_PENDING_V1.json'];result_hash=PINS['task1_p6b4a_episodes_v1.json'];r=read(d/'task1_p6b4a_episodes_v1.json');pf=read(d/'task1_p6b4a_metadata_preflight_v1.json');v=read(d/'task1_p6b3_windows_verification_v1.json')
    need(r['status']=='EPISODES_COMPLETE' and r['empty_episode_count']==0 and not r['blocked_tensor_generation'] and r['raw_episode_roundtrips']==4040 and r['view_counts']['zero_observed_cells']==0 and r['primary_view_counts']['zero_observed_cells']==0 and r['manifest_seal_sha256']==pf['manifest_seal_sha256'] and r['population']==pf['manifest_audit'] and r['protocol_sha256']==protocol and r['source_sha256']==PINS['TRCG_P6B4A_EPISODE_GENERATOR_V1.py'] and r['preflight_sha256']==PINS['task1_p6b4a_metadata_preflight_v1.json'] and r['verification_sha256']==PINS['task1_p6b3_windows_verification_v1.json'] and r['original_p5_protected_pins_verified'],'episode_result_gate')
    need(v['status']=='PASS' and all(v['checks'].values()) and v['runtime']=={'numpy':np.__version__,'pandas':pd.__version__,'python':sys.version.split()[0]},'runtime_or_verification')
    ready=load('_p6b4b_ready',d/'TRCG_P6B1_READINESS_RECONCILIATION_V1.py');ad=load('_p6b4b_adapter',d/'TRCG_P6B3_EHR_ONLY_ADAPTER_V1.py');ep=load('_p6b4b_episode',d/'TRCG_P4E4B1_EPISODE_GENERATOR_DRAFT_V1.py');t=load('_p6b4b_tensor',d/'TRCG_P4E4B2B_EHR_TENSOR_GENERATOR_V1.py');old=load('_p6b4b_old',d/'TRCG_PHASE2_TASK4_STATISTICS_CALIBRATION_V1.py')
    for n,h in {**ready.PINS,**config['evidence_sha256']}.items():pins[d/n]=h
    for path,h in pins.items():pin(path,h)
    old.verify_protected(repo);r0=read(d/'task1_p6b1_readiness_reconciliation_v1.json');chains=ready.chain(repo,d);need(chains==r0['frozen_chains'] and len(chains)==9 and all(x['pass'] for x in chains),'frozen_chains')
    import p1r.ehr as ehr
    need(Path(ehr.__file__).resolve()==(repo/'p1r/ehr.py').resolve(),'ehr_origin')
    STAGE='frozen_preprocessors';runs=ready.inventory(read(d/'task1_p4e4b2b_ehr_tensors_v1.json')['runs']);fits={};bindings=[];effective={}
    for f,s in GRID:
        q=runs[f,s];base=repo/'p4e1/generated/corrected-availability-v1/ehr-tensors-v1'/f'fold{f}'/f'seed{s}';path=base/'ehr_preprocessor.json';pins[path]=q['preprocessor_file_sha256'];pin(path,pins[path]);fit=read(path);eff=t.effective(fit);h=canon(eff);need(h==q['effective_transform_sha256'] and fit['fit_split']=='train' and fit['preprocessing_hash']==q['preprocessing_hash'] and fit['split_fingerprint']==q['corrected_split_fingerprint'] and fit['fit_roles']==['fit'] and fit['monitor_or_development_used'] is False and canon({k:v for k,v in fit.items() if k!='preprocessing_hash'})==q['preprocessing_hash'],'effective_transform')
        if f in fits:need(eff==effective[f],'seed_transform_difference')
        else:fits[f]=fit;effective[f]=eff
        bindings.append({'fold':f,'seed':s,'preprocessor_sha256':pins[path],'effective_transform_sha256':h,'checkpoint_sha256':chains[len(bindings)]['checks']['checkpoint']['actual'],'calibrator_sha256':chains[len(bindings)]['checks']['calibrator']['actual']})
    need(len({canon(x) for x in effective.values()})==3,'fold_transform_inventory')
    STAGE='synthetic';checks=self_test(ad,ep,t,ehr);checks['nine_frozen_transform_bindings']=True;checks['three_exact_seed_sharing_groups']=True
    verification={'artifact_type':'TRCG_P6B4B_WINDOWS_VERIFICATION_V1','status':'PASS','source_sha256':sha(__file__),'protocol_sha256':protocol,'episode_result_sha256':result_hash,'checks':checks,'bindings':bindings,'original_p5_protected_pins_verified':True,'no_clinical_episode_payload_access_or_model_execution':True,'no_clinical_cache_write':True}
    for path,h in pins.items():pin(path,h)
    old.verify_protected(repo)
    if a.self_test:print(json.dumps(verification,sort_keys=True,indent=2,allow_nan=False));return
    STAGE='authorization';need(a.approve_local_tensor_generation and a.verification and a.authorization,'authorization_required');need(read(a.verification)==verification,'verification_reproduction');auth={'artifact_type':'TRCG_P6B4B_TENSOR_AUTHORIZATION_V1','runner_sha256':sha(__file__),'protocol_sha256':protocol,'episode_result_sha256':result_hash,'verification_sha256':sha(a.verification),'tensor_generation':True,'raw_event_scan':False,'training':False,'model_inference':False,'evaluation':False,'predictive_calibration_refit':False,'paired_historical_holdout_access':False};need(read(a.authorization)==auth,'authorization_contract');pins[a.verification]=sha(a.verification);pins[a.authorization]=sha(a.authorization)
    STAGE='episode_inventory';root=repo/config['output_namespace'];source=root/'episodes-v1';dest=root/'tensors-v1';need(not dest.exists() and not dest.is_symlink() and dest.resolve().is_relative_to(repo) and not any(x.is_symlink() for x in (root,root.parent,root.parent.parent,source)),'destination');need(shutil.disk_usage(root).free>=2*(1<<30),'disk_space');need(read(source/'completion.json')==r,'episode_completion_marker');pins[source/'completion.json']=sha(source/'completion.json');pins[source/'manifest.json']=r['manifest_file_sha256'];pins[source/'episodes.sqlite3']=r['database_sha256']
    for path,h in pins.items():pin(path,h)
    m=read(source/'manifest.json');need(m['seal_sha256']==r['manifest_seal_sha256'] and m['protocol_sha256']==protocol and m['readiness_sha256']==PINS['task1_p6b1_readiness_reconciliation_v1.json'],'manifest_binding');rows=check_manifest(m,{k:config['population'][k] for k in ('primary','sensitivity')});need(len(rows)==4040,'union_count');db=source/'episodes.sqlite3'
    with closing(ro(db)) as c:
        need(c.execute('PRAGMA integrity_check').fetchone()==('ok',),'episode_integrity');need(c.execute('SELECT COUNT(*),SUM(observed_cells),SUM(episode_rows),MIN(observed_cells) FROM episodes').fetchone()[:3]==(4040,r['view_counts']['observed_cells'],r['view_counts']['episode_rows']),'episode_totals');need(c.execute('SELECT COUNT(*) FROM episodes WHERE observed_cells<=0 OR episode_rows<=0').fetchone()==(0,),'empty_episode_requires_review')
    STAGE='tensor_generation';reports=[]
    with tempfile.TemporaryDirectory(prefix='P6B4B_PRIVATE_',dir=root) as td:
        stage=Path(td)
        for f in (2,3,4):
            folder=stage/f'fold{f}';folder.mkdir();q=build_cache(folder/'tensors.sqlite3',db,rows,fits[f],ad,ep,t,ehr,f);need(q['observed_cells']==r['view_counts']['observed_cells'] and q['episode_rows']==r['view_counts']['episode_rows'] and q['verified_payloads']==4040,'tensor_total');q['effective_transform_sha256']=canon(effective[f]);reports.append(q);print(f'P6B4B_FOLD_COMPLETE {f}',file=sys.stderr,flush=True)
        STAGE='final_verify'
        for path,h in pins.items():pin(path,h)
        need(ready.chain(repo,d)==chains,'frozen_chains_changed');old.verify_protected(repo)
        report={'artifact_type':'TRCG_P6B4B_TENSORS_V1','status':'TENSORS_COMPLETE','source_sha256':sha(__file__),'protocol_sha256':protocol,'episode_result_sha256':result_hash,'verification_sha256':sha(a.verification),'authorization_sha256':sha(a.authorization),'manifest_seal_sha256':m['seal_sha256'],'episode_database_sha256':r['database_sha256'],'population':m['population'],'folds':reports,'bindings':bindings,'physical_tensor_payloads':sum(x['verified_payloads'] for x in reports),'logical_model_stay_inputs':len(bindings)*len(rows),'aggregate_only':True,'original_p5_protected_pins_verified':True,'no_raw_scan_training_model_deserialization_inference_evaluation_or_clinical_preprocessor_or_calibration_refit':True,'no_paired_historical_holdout_episode_reads':True,'private_tensor_caches_only':True}
        write(stage/'completion.json',report);need(not dest.exists(),'destination_exists');os.rename(stage,dest)
    print(json.dumps(report,sort_keys=True,indent=2,allow_nan=False))

if __name__=='__main__':
    try:main()
    except Exception as e:
        msg=str(e);safe=type(e) is RuntimeError and len(msg)<100 and all(c.isalnum() or c in '_.:-' for c in msg)
        print(json.dumps({'status':'STOPPED','stage':STAGE,'exception':type(e).__name__,'gate':msg if safe else None,'frames':[{'file':Path(f.filename).name,'line':f.lineno,'function':f.name} for f in traceback.extract_tb(e.__traceback__)][-8:]}),file=sys.stderr);sys.exit(1)
