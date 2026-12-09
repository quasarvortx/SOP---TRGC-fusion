#!/usr/bin/env python3
"""Authenticated P6B4A. Metadata preflight, then separately authorized episode-only
extraction. Never export private manifest, staging, episodes or clinical identifiers.
No tensor generation, weights deserialization, inference, training, or recalibration.
"""
from __future__ import annotations
import argparse,ast,datetime,hashlib,json,os,shutil,sqlite3,sys,tempfile,traceback,zipfile,warnings
from collections import Counter,defaultdict
from contextlib import closing,redirect_stdout,redirect_stderr
from pathlib import Path
import pandas as pd
import numpy as np

ADAPTER='fc244dfd40015f3e5c073d76425cf9d204fcc16d12c6eca8fe769127b43cb754'
PROTOCOL='1c09c31f654508eea0ac663125f1127d35b7a00ea8be0aa59f98f9e796aff245'
VERIFICATION='5bb4376e4ea7ebbc93d053a9c15dba43c032c8745ff906cc92a22197f1956474'
READINESS='3ef11c0d426488fb401f0a0333a15961fbad52fb8a8dd59c8b91c59b695d0ab3'
STAGE='setup'
SCHEMA='''CREATE TABLE episodes(stay_id TEXT PRIMARY KEY,subject_id TEXT NOT NULL,label INTEGER NOT NULL CHECK(label IN (0,1)),primary_member INTEGER NOT NULL CHECK(primary_member IN (0,1)),observed_cells INTEGER NOT NULL CHECK(observed_cells>=0),episode_rows INTEGER NOT NULL CHECK(episode_rows>=0),ehr48 BLOB NOT NULL,ehr48_sha TEXT NOT NULL)'''

def need(ok,tag):
    if not ok:raise RuntimeError(tag)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def pin(p,h):need(Path(p).is_file() and not Path(p).is_symlink() and sha(p)==h,'pin:'+Path(p).name)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def canon(x):return sha_bytes(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
def sha_bytes(b):return hashlib.sha256(b).hexdigest()
def write(p,x):
    with p.open('x',encoding='utf-8',newline='\n') as f:json.dump(x,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def stamp(p):s=p.stat();return (s.st_size,s.st_mtime_ns)
class Sink:
    def write(self,s):return len(s)
    def flush(self):pass

def metadata_projection(adapter,ready):
    # Return already-computed exact set/full inventory, with original aggregate
    # unchanged. No second independent AP parser or new selection rule.
    node=adapter.function_ast(ready.__file__,'population');r=node.body[-1]
    need(isinstance(r,ast.Return) and isinstance(r.value,ast.Dict),'metadata_projection_shape')
    r.value=ast.Tuple(elts=[r.value,ast.Name(id='stays',ctx=ast.Load()),ast.Name(id='ex',ctx=ast.Load()),ast.Call(func=ast.Name(id='set',ctx=ast.Load()),args=[ast.Attribute(value=ast.Name(id='dev',ctx=ast.Load()),attr='subject_id',ctx=ast.Load())],keywords=[])],ctx=ast.Load())
    return adapter.compile_projected(node,vars(ready),'population_with_private_inputs')

def seal_manifest(rows,config):
    m={'artifact_type':'TRCG_P6B4A_PRIVATE_MANIFEST_V1','protocol_sha256':PROTOCOL,'readiness_sha256':READINESS,'population':{k:config['population'][k] for k in ('primary','sensitivity')},'rows':rows}
    return {**m,'seal_sha256':canon(m)}

def insert(c,r,view,episode):
    blob=episode.checked_payload(view);a=view.audit
    c.execute('INSERT INTO episodes VALUES(?,?,?,?,?,?,?,?)',(r['stay_id'],r['subject_id'],r['label'],int(r['primary']),a['observed_cells'],a['episode_rows'],blob,sha_bytes(blob)))

def db_check(c,rows,episode):
    # Verify every private record against the sealed inventory and payload hash.
    expected={r['stay_id']:r for r in rows};seen=set();empty=0
    from p1r.ehr import clean_episode,VARIABLES
    for sid,sub,y,primary,n,k,blob,h in c.execute('SELECT * FROM episodes'):
        r=expected[sid];need(sid not in seen and (sub,y,primary)==(r['subject_id'],r['label'],int(r['primary'])),'episode_identity');seen.add(sid)
        need(sha_bytes(blob)==h,'episode_hash');f=episode.unpack_frame(blob);clean,_=clean_episode(f);need(len(f)==k and int(clean[VARIABLES].notna().to_numpy().sum())==n,'episode_observations');empty+=int(n==0)
    need(seen==set(expected) and c.execute('PRAGMA integrity_check').fetchone()==('ok',),'episode_inventory');return empty

def verify_auth(a,pre,config):
    need(a.authorization is not None and a.approve_local_episode_generation,'execution_not_authorized')
    x=read(a.authorization)
    expected={'artifact_type':'TRCG_P6B4A_EPISODE_AUTHORIZATION_V1','runner_sha256':sha(__file__),'protocol_sha256':PROTOCOL,'verification_sha256':VERIFICATION,'preflight_sha256':sha(a.preflight_result),'manifest_seal_sha256':pre['manifest_seal_sha256'],'raw_event_scan':True,'episode_generation':True,'metadata_manifest_write':True,'tensor_generation':False,'model_inference':False,'training':False,'evaluation':False,'predictive_calibration_refit':False,'paired_historical_holdout_access':False}
    need(x==expected,'authorization_contract')

def storage_test(adapter,episode,av,config):
    from p1r.ehr import VARIABLES
    import datetime as dt
    s=adapter.EHRStay('1','10','100',dt.datetime(2100,1,1));adm={('1','10'):('100',)}
    mapping=pd.DataFrame({'itemid':range(1,18),'variable':VARIABLES,'mimic_label':VARIABLES});item=str(VARIABLES.index('Heart Rate')+1)
    event={'subject_id':'1','hadm_id':'10','stay_id':'100','charttime':'2100-01-01 01:00:00','storetime':'2100-01-01 02:00:00','itemid':item,'value':'80','valuenum':'80','valueuom':''}
    r={'stay_id':'100','subject_id':'1','hadm_id':'10','label':0,'intime':'2100-01-01 00:00:00','primary':True}
    for events in ([('CHARTEVENTS',event)],[]):
        v,_=adapter.view_48h(events,s,adm,mapping,adapter.classifier(av))
        with closing(sqlite3.connect(':memory:')) as c:
            c.execute(SCHEMA);insert(c,r,v,episode);need(db_check(c,[r],episode)==int(not events),'synthetic_storage')
            c.execute("UPDATE episodes SET ehr48_sha='bad'")
            try:db_check(c,[r],episode)
            except RuntimeError as e:need(str(e)=='episode_hash','wrong_negative_gate')
            else:raise RuntimeError('corruption_accepted')
    m=seal_manifest([r],config);need(m['seal_sha256']==canon({k:v for k,v in m.items() if k!='seal_sha256'}),'manifest_seal')
    return {'private_episode_roundtrip':True,'empty_episode_retained':True,'corruption_rejected':True,'manifest_seal':True}

def main():
    global STAGE
    p=argparse.ArgumentParser(allow_abbrev=False)
    for k in ('repo','extractor','inputs','ehr-root','metadata','report-labels','paired-test'):p.add_argument('--'+k,type=Path,required=True)
    for k in ('raw-root','scratch-root','preflight-result','authorization'):p.add_argument('--'+k,type=Path)
    p.add_argument('--preflight',action='store_true');p.add_argument('--execute-episodes',action='store_true');p.add_argument('--approve-local-episode-generation',action='store_true');p.add_argument('--chunk-size',type=int,default=250000);p.add_argument('--max-staging-gib',type=int,default=20);a=p.parse_args()
    need(a.preflight!=a.execute_episodes,'mode');need(a.execute_episodes or not any((a.authorization,a.approve_local_episode_generation,a.raw_root,a.scratch_root,a.preflight_result)),'preflight_scope')
    d=a.inputs.resolve(strict=True);a.repo=a.repo.resolve(strict=True);a.extractor=a.extractor.resolve(strict=True);a.ehr_root=a.ehr_root.resolve(strict=True)
    pins={d/'TRCG_P6B3_EHR_ONLY_ADAPTER_V1.py':ADAPTER,d/'TRCG_P6B2_GENUINE_NO_AP_PROTOCOL_PENDING_V1.json':PROTOCOL,d/'task1_p6b3_windows_verification_v1.json':VERIFICATION,d/'task1_p6b1_readiness_reconciliation_v1.json':READINESS}
    for path,h in pins.items():pin(path,h)
    config=read(d/'TRCG_P6B2_GENUINE_NO_AP_PROTOCOL_PENDING_V1.json');need(not config['executable'] and not any(config['authorization'].values()),'protocol_scope')
    v=read(d/'task1_p6b3_windows_verification_v1.json');need(v['status']=='PASS' and len(v['checks'])==10 and all(v['checks'].values()) and v['source_sha256']==ADAPTER and v['protocol_sha256']==PROTOCOL and v['readiness_sha256']==READINESS and v['no_execution_authorization'],'verification')
    need(v['runtime']=={'numpy':np.__version__,'pandas':pd.__version__,'python':sys.version.split()[0]},'runtime_drift')
    for n,h in config['evidence_sha256'].items():pins[d/n]=h
    for rel,h in config['extraction']['source_pins'].items():
        root,sub=rel.split('/',1);pins[(a.extractor if root=='MedModExtractor' else a.repo)/sub]=h
    for n,h in {'util.py':'825ecad2aab06ce1e5c74eae19d7827ec1012e63a98dcd0e5090d1832a0fcb79','__init__.py':'cc1b2d424a3044e881b703316aae11777630138973d19f282eeed079c16c275b'}.items():pins[a.extractor/'mimic3benchmark'/n]=h
    for path,h in pins.items():pin(path,h)
    # Import only after checking hashes.
    import importlib.util
    sp=importlib.util.spec_from_file_location('_p6b4_adapter',d/'TRCG_P6B3_EHR_ONLY_ADAPTER_V1.py');ad=importlib.util.module_from_spec(sp);sys.modules[sp.name]=ad;sp.loader.exec_module(ad)
    ready=ad.module('_p6b4_ready',d/'TRCG_P6B1_READINESS_RECONCILIATION_V1.py');ad.READINESS=ready
    for n,h in ready.PINS.items():pins[d/n]=h
    pins[a.repo/'p1r/cohort.py']=ad.COHORT_SHA;pins[d/'TRCG_PHASE2_TASK4_STATISTICS_CALIBRATION_V1.py']=ad.STATS_SHA
    for path,h in pins.items():pin(path,h)
    old=ad.module('_p6b4_old',d/'TRCG_PHASE2_TASK4_STATISTICS_CALIBRATION_V1.py');old.verify_protected(a.repo)
    r0=read(d/'task1_p6b1_readiness_reconciliation_v1.json');need(r0['status']=='METADATA_AND_ARTIFACT_CHECKS_COMPLETE' and not r0['blockers'],'readiness')
    chains=ready.chain(a.repo,d);need(chains==r0['frozen_chains'] and all(r['pass'] for r in chains),'frozen_chains')
    ep=ad.module('_p6b4_episode',d/'TRCG_P4E4B1_EPISODE_GENERATOR_DRAFT_V1.py');exact=ad.module('_p6b4_exact',d/'TRCG_P4E4A_CORRECTED_EXTRACTION_AUDIT_V3.py')
    cohort=ad.module('_p6b4_cohort',a.repo/'p1r/cohort.py')
    with tempfile.TemporaryDirectory(prefix='P6B4_R2_SOURCE_') as td:
        with zipfile.ZipFile(d/'TRCG_P4E4_R2_SYNTHETIC_IMPLEMENTATION_V1.zip') as z:
            need(set(z.namelist())==set(ep.DRAFT_PINS),'r2_inventory')
            for n,h in ep.DRAFT_PINS.items():
                b=z.read(n);need(sha_bytes(b)==h,'r2_member');q=Path(td)/n;q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(b)
        sys.path[:0]=[td,str(a.extractor),str(a.repo)];sys.dont_write_bytecode=True
        import p4e1.availability_extraction as av
        import p4e1.corrected_views as cv
        import p4e1.streaming as stream
        import p4e1.legacy_replay as legacy
        import p1r.ehr as ehr
        import mimic3benchmark.preprocessing as prep
        import mimic3benchmark.subject as subject
        import mimic3benchmark.util as util
        for m,q in [(av,Path(td)/'p4e1/availability_extraction.py'),(cv,Path(td)/'p4e1/corrected_views.py'),(stream,Path(td)/'p4e1/streaming.py'),(legacy,Path(td)/'p4e1/legacy_replay.py'),(ehr,a.repo/'p1r/ehr.py'),(prep,a.extractor/'mimic3benchmark/preprocessing.py'),(subject,a.extractor/'mimic3benchmark/subject.py'),(util,a.extractor/'mimic3benchmark/util.py')]:need(Path(m.__file__).resolve()==q.resolve(),'module_origin')
        STAGE='synthetic';checks=storage_test(ad,ep,av,config)
        STAGE='metadata';audit,stays,ap,dev=metadata_projection(ad,ready)(a,exact,cohort);need(audit==r0['metadata_audit'],'metadata_audit_reproduction')
        lf=pd.read_csv(a.ehr_root/'in-hospital-mortality/test_listfile.csv',dtype=str,keep_default_na=False)
        rows,admissions,ma=ad.candidate_manifest(lf,stays,ap,dev,cohort,config['population']);need(ma['excluded_nonexclusive']==audit['outcome_exclusion_reason_counts_nonexclusive'] and ma['ambiguities_nonexclusive']==audit['outcome_ambiguity_counts_nonexclusive'],'outcome_audit')
        manifest=seal_manifest(rows,config)
        mp=a.extractor/'mimic3benchmark/resources/itemid_to_variable_map.csv';pins[mp]=config['extraction']['raw_pins']['itemid_to_variable_map.csv'];pin(mp,pins[mp]);mapping=prep.read_itemid_to_variable_map(mp);need(len(mapping)==114 and set(mapping.variable)==set(ehr.VARIABLES) and mapping.itemid.is_unique,'mapping')
        for path,h in pins.items():pin(path,h)
        old.verify_protected(a.repo)
        pre={'artifact_type':'TRCG_P6B4A_METADATA_PREFLIGHT_V1','status':'PASS','source_sha256':sha(__file__),'protocol_sha256':PROTOCOL,'verification_sha256':VERIFICATION,'readiness_sha256':READINESS,'manifest_seal_sha256':manifest['seal_sha256'],'manifest_audit':ma,'synthetic_checks':checks,'full_inventory_unique_admission_bindings':len(rows),'frozen_chains_verified':len(chains),'aggregate_only':True,'original_p5_protected_pins_verified':True,'no_raw_event_read_manifest_write_or_model_execution':True}
        if a.preflight:print(json.dumps(pre,sort_keys=True,indent=2,allow_nan=False));return
        STAGE='authorization';need(a.preflight_result is not None and read(a.preflight_result)==pre,'preflight_reproduction');verify_auth(a,pre,config);auth_hash=sha(a.authorization);pre_hash=sha(a.preflight_result)
        STAGE='raw_preflight';need(a.raw_root is not None and a.scratch_root is not None,'raw_paths');raw=a.raw_root.resolve(strict=True);scratch=a.scratch_root.resolve(strict=True)
        need(scratch.is_dir() and not any(scratch.iterdir()) and not any(scratch==q or scratch.is_relative_to(q) or q.is_relative_to(scratch) for q in (a.repo,a.extractor,a.ehr_root,raw,d,a.metadata.resolve().parent)),'scratch_scope');need(10000<=a.chunk_size<=1000000 and 1<=a.max_staging_gib<=100,'resource_limits');cap=a.max_staging_gib*(1<<30);need(shutil.disk_usage(scratch).free>=cap+(1<<30),'scratch_space')
        dest=a.repo/config['output_namespace']/'episodes-v1';need(not dest.exists() and not dest.is_symlink() and dest.resolve().is_relative_to(a.repo) and all(not q.is_symlink() for q in (dest.parent,dest.parent.parent,dest.parent.parent.parent)),'destination');dest.parent.mkdir(parents=True,exist_ok=True)
        stamps={};scan={};used=0
        for table,rel,n,h in ep.RAW:
            need(config['extraction']['raw_pins'][rel]==h,'raw_contract');pin(raw/rel,h);stamps[rel]=stamp(raw/rel)
        counts=Counter();primary_counts=Counter();reasons=Counter();cleaning=defaultdict(Counter);recovered=0;items={str(int(x)) for x in mapping.itemid};groups=defaultdict(list)
        for r in rows:groups[r['subject_id']].append(r)
        with tempfile.TemporaryDirectory(prefix='P6B4_PRIVATE_',dir=dest.parent) as priv:
            stage=Path(priv);db=stage/'episodes.sqlite3';write(stage/'manifest.json',manifest);need(read(stage/'manifest.json')==manifest,'manifest_roundtrip')
            with closing(sqlite3.connect(db)) as c:
                c.execute(SCHEMA)
                with tempfile.TemporaryDirectory(prefix='P6B4_SPOOL_',dir=scratch) as temp:
                    spool=Path(temp)
                    for table,rel,n,h in ep.RAW:
                        STAGE='scan_'+table;print('P6B4A_SCAN_START '+table,file=sys.stderr,flush=True)
                        q=stream.stream_table(raw/rel,table,set(groups),items,spool,a.chunk_size,cap-used);used+=q['bytes_written'];need(q['rows_scanned']==n and stamp(raw/rel)==stamps[rel],'raw_scan_inventory');scan[table]={**q,'raw_sha256':h};print('P6B4A_SCAN_DONE '+table,file=sys.stderr,flush=True)
                    STAGE='reconstruct';classify=ad.classifier(av)
                    for i,(sid,rs) in enumerate(sorted(groups.items()),1):
                        f=spool/(sid+'.csv');local=list(stream.read_subject(f)) if f.is_file() else []
                        for r in rs:
                            s=ad.EHRStay(r['subject_id'],r['hadm_id'],r['stay_id'],av.timestamp(r['intime']))
                            with redirect_stdout(Sink()),redirect_stderr(Sink()):view,va=ad.view_48h(local,s,admissions,mapping,classify);insert(c,r,view,ep)
                            a1={k:int(x) for k,x in view.audit.items() if k!='cleaning'};a1['stays']=1;counts.update(a1)
                            if r['primary']:primary_counts.update(a1)
                            reasons.update(va['reasons']);recovered+=va['recovered_lab']
                            for k,x in view.audit['cleaning'].items():cleaning[k].update(x)
                        if i%200==0:print(f'P6B4A_RECONSTRUCT subjects={i}/{len(groups)}',file=sys.stderr,flush=True)
                STAGE='final_verify';need(not any(scratch.iterdir()),'scratch_not_empty');c.commit();empty=db_check(c,rows,ep);need(empty==counts['zero_observed_cells'] and counts['stays']==4040 and primary_counts['stays']==4039,'audit_inventory')
            for table,rel,n,h in ep.RAW:need(stamp(raw/rel)==stamps[rel],'raw_changed');pin(raw/rel,h)
            for path,h in pins.items():pin(path,h)
            # Recheck all eight metadata inputs and frozen bindings after the scan.
            final_audit,_,_,_=metadata_projection(ad,ready)(a,exact,cohort);need(final_audit==audit,'metadata_changed');need(ready.chain(a.repo,d)==chains,'chain_changed');pin(a.authorization,auth_hash);pin(a.preflight_result,pre_hash);old.verify_protected(a.repo)
            report={'artifact_type':'TRCG_P6B4A_EPISODES_V1','status':'EMPTY_EPISODES_REVIEW_REQUIRED' if empty else 'EPISODES_COMPLETE','source_sha256':sha(__file__),'protocol_sha256':PROTOCOL,'verification_sha256':VERIFICATION,'preflight_sha256':sha(a.preflight_result),'authorization_sha256':sha(a.authorization),'manifest_seal_sha256':manifest['seal_sha256'],'manifest_file_sha256':sha(stage/'manifest.json'),'database_sha256':sha(db),'database_bytes':db.stat().st_size,'population':pre['manifest_audit'],'view_counts':dict(counts),'primary_view_counts':dict(primary_counts),'table_scan':scan,'candidate_stay_association_reason_counts':dict(reasons),'recovered_lab_count':recovered,'cleaning_counts_by_variable':{k:dict(x) for k,x in cleaning.items()},'raw_episode_roundtrips':len(rows),'empty_episode_count':empty,'blocked_tensor_generation':bool(empty),'aggregate_only':True,'local_only_database_and_manifest':True,'temporary_staging_cleaned':True,'original_p5_protected_pins_verified':True,'no_paired_historical_holdout_episode_reads':True,'no_tensors_model_deserialization_training_inference_calibration_or_evaluation':True}
            write(stage/'completion.json',report);need(not dest.exists(),'destination_exists');os.rename(stage,dest)
        print(json.dumps(report,sort_keys=True,indent=2,allow_nan=False))

if __name__=='__main__':
    try:warnings.filterwarnings('ignore');main()
    except Exception as e:
        msg=str(e);safe=type(e) is RuntimeError and len(msg)<100 and all(c.isalnum() or c in '_.:-' for c in msg)
        print(json.dumps({'status':'STOPPED','stage':STAGE,'exception':type(e).__name__,'gate':msg if safe else None,'frames':[{'file':Path(f.filename).name,'function':f.name,'line':f.lineno} for f in traceback.extract_tb(e.__traceback__)][-8:]}),file=sys.stderr);sys.exit(1)
