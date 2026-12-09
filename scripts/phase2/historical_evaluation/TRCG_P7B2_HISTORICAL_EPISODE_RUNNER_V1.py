#!/usr/bin/env python3
"""P7B2: approved historical paired two-view R2 extraction. Private split stores.
Synthetic-only verification, or separate explicit local episode authorization.
No tensor generation, image decoding, inference, fitting or evaluation.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, math, os, shutil, sqlite3, subprocess, sys, tempfile, traceback, zipfile
from collections import Counter, defaultdict
from contextlib import ExitStack, closing, redirect_stdout, redirect_stderr
from fractions import Fraction
from pathlib import Path
import pandas as pd
PROTOCOL='4ad291da9fb4293a50acbb02f524f663e2c5e669dd6d026cf781c32ac403eae6'
PREFLIGHT='9b6616ac8a179dc4d480c02f1a8633e3ae62dc0e4085ed0e65e8ad17360e98de'
PREFLIGHT_SOURCE='3e8bf6b0a33cfa5721e62ffb363793443c9a11b3fdeb58be0c2b404b5dc2fba2'
PROTOCOL_FILE='TRCG_P7B_HISTORICAL_PAIRED_PROTOCOL_PENDING_V1.json'
PREFLIGHT_FILE='task1_p7b1_historical_metadata_preflight_v2.json'
PREFLIGHT_SCRIPT='TRCG_P7B1_HISTORICAL_METADATA_PREFLIGHT_V2.py'
STAGE='setup'
CHECKS=('two_independent_views','exact_grid_cutoff','split_isolation','empty_final_retained_and_blocked','invalid_anchor_retained','payload_corruption_rejected','manifest_seal_and_identity','duplicate_stay_rejected')
SCHEMA='''CREATE TABLE episodes(stay_id TEXT PRIMARY KEY,subject_id TEXT NOT NULL,label INTEGER NOT NULL CHECK(label IN (0,1)),primary_member INTEGER NOT NULL CHECK(primary_member IN (0,1)),cxr_elapsed_num TEXT NOT NULL,cxr_elapsed_den TEXT NOT NULL,anchor_valid INTEGER NOT NULL CHECK(anchor_valid IN (0,1)),final_valid INTEGER NOT NULL CHECK(final_valid IN (0,1)),ehr48 BLOB NOT NULL,ehrcxr BLOB NOT NULL,ehr48_sha TEXT NOT NULL,ehrcxr_sha TEXT NOT NULL)'''
def need(ok,tag):
    if not ok: raise RuntimeError(tag)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def digest(b):return hashlib.sha256(b).hexdigest()
def canon(x):return digest(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def pin(p,h):need(Path(p).is_file() and not Path(p).is_symlink() and sha(p)==h,'pin:'+Path(p).name)
def write(p,x):
    with p.open('x',encoding='utf-8',newline='\n') as f:json.dump(x,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);sys.modules[n]=m;s.loader.exec_module(m);return m
def stamp(p):s=p.stat();return s.st_size,s.st_mtime_ns
class Sink:
    def write(self,s):return len(s)
    def flush(self):pass
def sealed(rows,split):
    need(all(r['split']==split for r in rows),'split_manifest');need(len({r['stay_id'] for r in rows})==len(rows),'duplicate_manifest')
    m={'artifact_type':'TRCG_P7B2_PRIVATE_SPLIT_MANIFEST_V1','protocol_sha256':PROTOCOL,'preflight_sha256':PREFLIGHT,'split':split,'rows':sorted(rows,key=lambda r:r['stay_id'])};return {**m,'seal_sha256':canon(m)}
def insert(c,r,v,ep):
    p=ep.checked_payload(v['ehr_at_48h']);q=ep.checked_payload(v['ehr_at_cxr']);c.execute('INSERT INTO episodes VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',(r['stay_id'],r['subject_id'],r['label'],int(r['primary']),str(r['cxr_elapsed_num']),str(r['cxr_elapsed_den']),int(v['audit']['anchor_valid_candidate']),int(not v['audit']['training_blocked_empty_48h']),p,q,digest(p),digest(q)))
def verify_db(c,rows,ep):
    from p1r.ehr import clean_episode,VARIABLES
    expected={r['stay_id']:r for r in rows};seen=set();count=Counter();cells=Counter()
    for sid,sub,y,pr,num,den,anchor,final,p,q,hp,hq in c.execute('SELECT * FROM episodes'):
        need(sid in expected and sid not in seen,'episode_inventory');r=expected[sid];seen.add(sid)
        need((sub,y,pr,num,den)==(r['subject_id'],r['label'],int(r['primary']),str(r['cxr_elapsed_num']),str(r['cxr_elapsed_den'])),'episode_identity')
        for name,b,h,valid in (('ehr_at_48h',p,hp,final),('ehr_at_cxr',q,hq,anchor)):
            need(digest(b)==h,'episode_payload_digest');f=ep.unpack_frame(b);clean,_=clean_episode(f);n=int(clean[VARIABLES].notna().to_numpy().sum());need(bool(n)==bool(valid),'episode_observation_flag');cells[name]+=n
        count.update(stays=1,invalid_anchor_count=1-anchor,empty_48h_count=1-final,raw_episode_roundtrips=2)
    need(seen==set(expected) and c.execute('PRAGMA integrity_check').fetchone()==('ok',),'episode_inventory');return dict(count),dict(cells)
def synthetic(ep,av,cv):
    from p1r.ehr import VARIABLES
    from datetime import datetime
    mapping=pd.DataFrame({'itemid':range(1,18),'variable':VARIABLES,'mimic_label':VARIABLES});s=av.Stay('1','10','100',datetime(2100,1,1),datetime(2100,1,1,12,0,0,123456));adm={('1','10'):('100',)}
    item=str(VARIABLES.index('Heart Rate')+1)
    def row(store,value):return ('CHARTEVENTS',{'subject_id':'1','hadm_id':'10','stay_id':'100','itemid':item,'charttime':'2100-01-01 01:00:00','storetime':store,'value':value,'valuenum':value,'valueuom':''})
    early=row('2100-01-01 12:00:00.123456','80');late=row('2100-01-01 12:00:00.123457','99');too_late=row('2100-01-03 00:00:00.000001','120')
    with redirect_stdout(Sink()),redirect_stderr(Sink()):v=cv.build_corrected_views([early,late,too_late],s,adm,mapping);bad=cv.build_corrected_views([],s,adm,mapping);anchor=cv.build_corrected_views([late],s,adm,mapping)
    need(v['ehr_at_48h'].cleaned['Heart Rate'].tolist()==[99] and v['ehr_at_cxr'].cleaned['Heart Rate'].tolist()==[80],'view_parity');need(v['audit']['reasons']=={'eligible_both':1,'eligible_48h_only':1,'late_storetime':1},'cutoff')
    r={'stay_id':'100','subject_id':'1','label':0,'primary':True,'split':'val','cxr_elapsed_num':432001234567,'cxr_elapsed_den':10000000};m=sealed([r],'val');need(m['seal_sha256']==canon({k:v for k,v in m.items() if k!='seal_sha256'}),'seal');elapsed=Fraction(r['cxr_elapsed_num'],r['cxr_elapsed_den']);need(Fraction(43200123456,1000000)<=elapsed<Fraction(43200123457,1000000),'fractional_grid_equivalence')
    try:sealed([r],'test')
    except RuntimeError as e:need(str(e)=='split_manifest','wrong_gate')
    else:raise RuntimeError('split_accepted')
    for views,empty,invalid in ((v,0,0),(bad,1,1),(anchor,0,1)):
        with closing(sqlite3.connect(':memory:')) as c:
            c.execute(SCHEMA);insert(c,r,views,ep);a,_=verify_db(c,[r],ep);need(a['empty_48h_count']==empty and a['invalid_anchor_count']==invalid and a['raw_episode_roundtrips']==2,'storage_flags')
            try:insert(c,r,views,ep)
            except sqlite3.IntegrityError:pass
            else:raise RuntimeError('duplicate_accepted')
            try:verify_db(c,[{**r,'subject_id':'2'}],ep)
            except RuntimeError as e:need(str(e)=='episode_identity','wrong_gate')
            else:raise RuntimeError('identity_accepted')
            c.execute("UPDATE episodes SET ehr48_sha='bad'")
            try:verify_db(c,[r],ep)
            except RuntimeError as e:need(str(e)=='episode_payload_digest','wrong_gate')
            else:raise RuntimeError('corruption_accepted')
    return {k:True for k in CHECKS}
def auth_expected(a):return {'artifact_type':'TRCG_P7B2_EPISODE_AUTHORIZATION_V1','runner_sha256':sha(__file__),'protocol_sha256':PROTOCOL,'preflight_sha256':PREFLIGHT,'verification_sha256':sha(a.verification),'raw_event_scan':True,'episode_generation':True,'tensor_generation':False,'image_decode':False,'model_inference':False,'training':False,'calibration_fit':False,'evaluation':False}
def main():
    global STAGE
    p=argparse.ArgumentParser(allow_abbrev=False)
    for k in ('repo','extractor','inputs'):p.add_argument('--'+k,type=Path,required=True)
    for k in ('ehr-root','metadata','report-labels','paired-root','raw-root','scratch-root','verification','authorization'):p.add_argument('--'+k,type=Path)
    modes=p.add_mutually_exclusive_group(required=True);modes.add_argument('--self-test',action='store_true');modes.add_argument('--execute-episodes',action='store_true');p.add_argument('--approve-local-episode-generation',action='store_true');a=p.parse_args();sys.dont_write_bytecode=True
    d=a.inputs.resolve(strict=True);repo=a.repo.resolve(strict=True);ext=a.extractor.resolve(strict=True)
    pins={d/PROTOCOL_FILE:PROTOCOL,d/PREFLIGHT_FILE:PREFLIGHT,d/PREFLIGHT_SCRIPT:PREFLIGHT_SOURCE};[pin(f,h) for f,h in pins.items()];cfg=read(d/PROTOCOL_FILE);pre=read(d/PREFLIGHT_FILE);need(pre['status']=='PASS' and pre['protocol_sha256']==PROTOCOL and pre['source_sha256']==PREFLIGHT_SOURCE and pre['population']==cfg['populations_expected_not_yet_authenticated'],'approved_population');need(not cfg['executable'] and not any(cfg['authorization'].values()),'protocol_scope')
    pins.update({d/k:h for k,h in cfg['evidence_sha256'].items()});pins.update({(ext/k.split('/',1)[1] if k.startswith('MedModExtractor/') else repo/k.split('/',1)[1]):h for k,h in cfg['extraction']['source_pins'].items()})
    pins.update({ext/'mimic3benchmark/util.py':'825ecad2aab06ce1e5c74eae19d7827ec1012e63a98dcd0e5090d1832a0fcb79',ext/'mimic3benchmark/__init__.py':'cc1b2d424a3044e881b703316aae11777630138973d19f282eeed079c16c275b'})
    for f,h in pins.items():pin(f,h)
    ep=load('_p7b2_ep',d/'TRCG_P4E4B1_EPISODE_GENERATOR_DRAFT_V1.py');pf=load('_p7b2_pf',d/PREFLIGHT_SCRIPT)
    with tempfile.TemporaryDirectory(prefix='P7B2_SOURCE_') as td:
        r2=Path(td)
        with zipfile.ZipFile(d/'TRCG_P4E4_R2_SYNTHETIC_IMPLEMENTATION_V1.zip') as z:
            need(set(z.namelist())==set(ep.DRAFT_PINS),'r2_inventory')
            for n,h in ep.DRAFT_PINS.items():
                b=z.read(n);need(digest(b)==h,'r2_member');q=r2/n;q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(b)
        sys.path[:0]=[str(r2),str(ext),str(repo)]
        import p4e1.availability_extraction as av,p4e1.corrected_views as cv,p4e1.streaming as stream,p1r.ehr as ehr
        import mimic3benchmark.preprocessing as prep,mimic3benchmark.subject as subject,mimic3benchmark.util as util
        for m,q in [(av,r2/'p4e1/availability_extraction.py'),(cv,r2/'p4e1/corrected_views.py'),(stream,r2/'p4e1/streaming.py'),(ehr,repo/'p1r/ehr.py'),(prep,ext/'mimic3benchmark/preprocessing.py'),(subject,ext/'mimic3benchmark/subject.py'),(util,ext/'mimic3benchmark/util.py')]:need(Path(m.__file__).resolve()==q.resolve(),'module_origin')
        STAGE='synthetic';checks=synthetic(ep,av,cv);ver={'artifact_type':'TRCG_P7B2_WINDOWS_VERIFICATION_V1','status':'PASS','source_sha256':sha(__file__),'protocol_sha256':PROTOCOL,'preflight_sha256':PREFLIGHT,'checks':checks,'no_clinical_payload_access_or_model_execution':True}
        if a.self_test:
            need(not any((a.ehr_root,a.metadata,a.report_labels,a.paired_root,a.raw_root,a.scratch_root,a.verification,a.authorization,a.approve_local_episode_generation)),'self_test_scope');print(json.dumps(ver,sort_keys=True,indent=2));return
        STAGE='authorization';need(a.approve_local_episode_generation and all(x is not None for x in (a.ehr_root,a.metadata,a.report_labels,a.paired_root,a.raw_root,a.scratch_root,a.verification,a.authorization)),'execution_authorization');need(read(a.verification)==ver and read(a.authorization)==auth_expected(a),'authorization_binding');auth_hash=sha(a.authorization);ver_hash=sha(a.verification)
        # Replay full read-only preflight, including all frozen chains. Its aggregate must be identical.
        STAGE='repeat_metadata_preflight';cmd=[sys.executable,'-B',str(d/PREFLIGHT_SCRIPT),'--repo',str(repo),'--extractor',str(ext),'--inputs',str(d),'--ehr-root',str(a.ehr_root),'--metadata',str(a.metadata),'--report-labels',str(a.report_labels),'--paired-root',str(a.paired_root)]
        result=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=False);need(result.returncode==0,'metadata_replay_stopped');need(json.loads(result.stdout.decode('utf-8-sig'))==pre,'metadata_replay_difference')
        # Rebuild private rows using identical V2 functions and compare the already-sealed candidate digests.
        STAGE='private_manifest';[pin(d/k,h) for k,h in pf.EXTRA.items()];ready=load('_p7b2_ready',d/'TRCG_P6B1_READINESS_RECONCILIATION_V1.py');exact=load('_p7b2_exact',d/'TRCG_P4E4A_CORRECTED_EXTRACTION_AUDIT_V3.py');pin(repo/'p1r/cohort.py',ready.COHORT);cohort=load('_p7b2_cohort',repo/'p1r/cohort.py')
        stays=pd.read_csv(a.ehr_root/'root/all_stays.csv',dtype=str,keep_default_na=False);historical=pd.read_csv(repo/'cache/trcg_manifest.csv',dtype={'stay_id':str,'subject_id':str,'study_id':str});saved=pd.read_csv(repo/'p1r/artifacts/cache/trcg_manifest.csv',dtype={'stay_id':str,'subject_id':str,'study_id':str});_,audit,_=cohort.repair_manifest(historical,stays);hold=pd.concat([saved[saved.split.eq('val')],saved[saved.split.eq('test')]],ignore_index=True);anchors,aa=exact.exact_anchors(hold,exact.metadata_rows(a.metadata,set(hold.subject_id)));need(aa==pre['metadata_anchor_audit'],'anchor_audit');reports=set(pd.read_csv(a.report_labels,usecols=['study_id'],dtype=str,keep_default_na=False).study_id)
        rows=pf.build_rows(hold,audit,stays,anchors,reports,exact,sha);groups={'validation':[r for r in rows if r['split']=='val'],'test_union':[r for r in rows if r['split']=='test'],'test_conservative_primary':[r for r in rows if r['split']=='test' and r['primary']]};need({k:pf.membership_digest(v) for k,v in groups.items()}==pre['membership_sha256'] and {k:pf.counts(v) for k,v in groups.items()}==pre['population'],'membership_binding');need(canon(sorted((r['stay_id'],r['image_sha256']) for r in rows))==pre['image_identity_chain_sha256'],'image_chain');pf.isolate(set(saved.loc[saved.split.eq('train'),'subject_id']),{r['subject_id'] for r in groups['validation']},{r['subject_id'] for r in groups['test_union']})
        admissions={k:tuple(f.stay_id) for k,f in stays.groupby(['subject_id','hadm_id'],sort=False)};by_subject=defaultdict(list)
        for r in rows:by_subject[r['subject_id']].append(r)
        mp=ext/'mimic3benchmark/resources/itemid_to_variable_map.csv';pin(mp,cfg['extraction']['raw_pins']['itemid_to_variable_map.csv']);mapping=prep.read_itemid_to_variable_map(mp);need(len(mapping)==114 and mapping.itemid.is_unique and set(mapping.variable)==set(ehr.VARIABLES),'mapping');items={str(int(x)) for x in mapping.itemid}
        STAGE='raw_preflight';raw=a.raw_root.resolve(strict=True);scratch=a.scratch_root.resolve(strict=True);need(scratch.is_dir() and not any(scratch.iterdir()) and not any(scratch==q or scratch.is_relative_to(q) or q.is_relative_to(scratch) for q in (repo,ext,raw,d,a.ehr_root.resolve(),a.metadata.resolve().parent)),'scratch_scope');cap=20*(1<<30);need(shutil.disk_usage(scratch).free>=cap+(1<<30),'scratch_space');dest=repo/'p4e1/generated/historical-paired-evaluation-v1/episodes-v1';need(not dest.exists() and not dest.is_symlink() and dest.resolve().is_relative_to(repo) and all(not q.is_symlink() for q in (dest.parent,dest.parent.parent,dest.parent.parent.parent)),'destination');dest.parent.mkdir(parents=True,exist_ok=True)
        stamps={};scan={};used=0
        for table,rel,n,h in ep.RAW:need(cfg['extraction']['raw_pins'][rel]==h,'raw_contract');pin(raw/rel,h);stamps[rel]=stamp(raw/rel)
        view_counts=defaultdict(Counter);reasons=defaultdict(Counter);recovered=defaultdict(Counter);manifests={'val':sealed(groups['validation'],'val'),'test':sealed(groups['test_union'],'test')};results={}
        with tempfile.TemporaryDirectory(prefix='P7B2_PRIVATE_',dir=dest.parent) as td2:
            stage=Path(td2)
            with ExitStack() as stack:
                con={}
                for split,m in manifests.items():
                    sub=stage/split;sub.mkdir();write(sub/'manifest.json',m);need(read(sub/'manifest.json')==m,'manifest_roundtrip');con[split]=stack.enter_context(closing(sqlite3.connect(sub/'episodes.sqlite3')));con[split].execute(SCHEMA)
                with tempfile.TemporaryDirectory(prefix='P7B2_SPOOL_',dir=scratch) as td3:
                    spool=Path(td3)
                    for table,rel,n,h in ep.RAW:
                        STAGE='scan_'+table;print('P7B2_SCAN_START '+table,file=sys.stderr,flush=True);q=stream.stream_table(raw/rel,table,set(by_subject),items,spool,250000,cap-used);used+=q['bytes_written'];need(q['rows_scanned']==n and stamp(raw/rel)==stamps[rel],'raw_scan_inventory');scan[table]={**q,'raw_sha256':h};print('P7B2_SCAN_DONE '+table,file=sys.stderr,flush=True)
                    STAGE='reconstruction'
                    for i,(sid,rs) in enumerate(sorted(by_subject.items()),1):
                        f=spool/(sid+'.csv');local=list(stream.read_subject(f)) if f.is_file() else []
                        for r in rs:
                            s=av.Stay(sid,r['hadm_id'],r['stay_id'],av.timestamp(r['intime']),av.timestamp(r['cxr_grid_bound']));need(anchors[r['stay_id']].difference_seconds(exact.exact_iso(r['intime']))==Fraction(r['cxr_elapsed_num'],r['cxr_elapsed_den']),'rational_elapsed')
                            with redirect_stdout(Sink()),redirect_stderr(Sink()):v=cv.build_corrected_views(local,s,admissions,mapping);insert(con[r['split']],r,v,ep)
                            keys=[r['split']]+(['test_primary'] if r['split']=='test' and r['primary'] else [])
                            for k in keys:
                                reasons[k].update(v['audit']['reasons']);recovered[k].update(v['audit']['recovered_lab'])
                                for name in ('ehr_at_48h','ehr_at_cxr'):view_counts[(k,name)].update({'stays':1,**{x:int(y) for x,y in v[name].audit.items() if x!='cleaning'}})
                        if i%200==0:print(f'P7B2_RECONSTRUCT subjects={i}/{len(by_subject)}',file=sys.stderr,flush=True)
                STAGE='storage_verify';need(not any(scratch.iterdir()),'scratch_not_empty')
                for split,c in con.items():
                    c.commit();counts,cells=verify_db(c,manifests[split]['rows'],ep);need(counts['stays']==len(manifests[split]['rows']) and counts['empty_48h_count']==view_counts[(split,'ehr_at_48h')]['zero_observed_cells'] and counts['invalid_anchor_count']==view_counts[(split,'ehr_at_cxr')]['zero_observed_cells'],'view_flags');need(all(cells[n]==view_counts[(split,n)]['observed_cells'] for n in cells),'cell_counts');results[split]={**counts,'manifest_seal_sha256':manifests[split]['seal_sha256'],'manifest_file_sha256':sha(stage/split/'manifest.json')}
            for split in results:
                db=stage/split/'episodes.sqlite3';results[split].update(database_sha256=sha(db),database_bytes=db.stat().st_size)
            STAGE='final_integrity'
            for table,rel,n,h in ep.RAW:need(stamp(raw/rel)==stamps[rel],'raw_changed');pin(raw/rel,h)
            for f,h in pins.items():pin(f,h)
            pin(mp,cfg['extraction']['raw_pins']['itemid_to_variable_map.csv']);pin(a.authorization,auth_hash);pin(a.verification,ver_hash)
            result=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=False);need(result.returncode==0 and json.loads(result.stdout.decode('utf-8-sig'))==pre,'post_metadata_replay_difference')
            empty=sum(r['empty_48h_count'] for r in results.values());out={'artifact_type':'TRCG_P7B2_HISTORICAL_EPISODES_V1','status':'EMPTY_EPISODES_REVIEW_REQUIRED' if empty else 'EPISODES_COMPLETE','source_sha256':sha(__file__),'protocol_sha256':PROTOCOL,'preflight_sha256':PREFLIGHT,'verification_sha256':ver_hash,'authorization_sha256':auth_hash,'population':pre['population'],'membership_sha256':pre['membership_sha256'],'image_identity_chain_sha256':pre['image_identity_chain_sha256'],'splits':results,'view_counts':{k:{n:dict(view_counts[(k,n)]) for n in ('ehr_at_48h','ehr_at_cxr')} for k in ('val','test','test_primary')},'candidate_association_reasons':dict(reasons),'recovered_lab_counts':dict(recovered),'table_scan':scan,'empty_48h_count':empty,'blocked_tensor_generation':bool(empty),'raw_episode_roundtrips':sum(r['raw_episode_roundtrips'] for r in results.values()),'aggregate_only':True,'private_split_stores':True,'temporary_staging_cleaned':True,'original_p5_protected_pins_verified':True,'no_tensors_image_decode_model_inference_training_calibration_or_evaluation':True};write(stage/'completion.json',out);need(not dest.exists(),'destination_exists');os.rename(stage,dest)
        print(json.dumps(out,sort_keys=True,indent=2,allow_nan=False))
if __name__=='__main__':
    try:main()
    except Exception as e:
        msg=str(e);safe=type(e) is RuntimeError and len(msg)<100 and all(c.isalnum() or c in '_.:-' for c in msg);print(json.dumps({'status':'STOPPED','stage':STAGE,'exception':type(e).__name__,'gate':msg if safe else None,'frames':[{'file':Path(f.filename).name,'function':f.name,'line':f.lineno} for f in traceback.extract_tb(e.__traceback__)][-6:]}),file=sys.stderr);sys.exit(1)
