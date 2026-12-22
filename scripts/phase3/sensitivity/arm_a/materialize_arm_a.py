"""Arm A: selected-unit repair, fit-only normalization, private dev tensor store.
No raw scans, model training, checkpoint overwrite or holdout materialization.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, os, shutil, sqlite3, sys, time, types
from collections import Counter
from contextlib import closing, contextmanager
from pathlib import Path
import numpy as np
import pandas as pd
import correction_core as cc
import tensor_generator as gen
import tensor_core_v3 as fast

HERE=Path(__file__).resolve().parent
DEV='development_training_population'
FOLDS=(2,3,4)
PRE='9e181de099ead9ae4f429eebca5fe727613dd22c9b2373a16e54ab8e0b0341b5'
IMPACT='674d24bebab0e0965368305734e76f569ab11ef77bdc2ea2d71f5829af6cf5f7'
DRIVER='13eca821ccdb83a5aa9c05e8724271294e373dd5472d67aa066eddb29861f7a0'
PINS='c4ce5bf0e9d979e64da0a63a10d1f57a2dcd0217031e9f10206ded718efd7d5d'
GEN='b3de1d9a847b7120834bbef03b127710c2fd7df86f032651f625c472a1ff62bb'
CORE='03679b3073d57c0c3f217a522c468d2fcbd6d7798a47c3f672e4242bf5fbdf0c'
FIELDS=gen.FIELDS
BATCH=64

def need(ok,tag):
    if not ok: raise RuntimeError(tag)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def canon(x):return fast.canonical_hash(x)
def say(s):print(s,flush=True)
def atomic(p,x):
    p=Path(p);tmp=p.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8') as h:
        json.dump(x,h,sort_keys=True,allow_nan=False,indent=2);h.write('\n');h.flush();os.fsync(h.fileno())
    os.replace(tmp,p)
def load(name,p):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def replace_globals(fn,**replacements):
    # Use pinned original implementation without altering its module or source file.
    return types.FunctionType(fn.__code__,{**fn.__globals__,**replacements},fn.__name__,fn.__defaults__,fn.__closure__)

def repaired(source,raw,changes):
    clean,audit=source.clean_episode(source._window(raw));out=cc.patch_cleaned(clean,changes)
    # Keep the original legacy conversion counters; observed_clean reflects the repaired frame.
    for var in (cc.T,cc.O):audit[var]['observed_clean']=int(out[var].notna().sum())
    return out,audit

def fit_corrected(source,manifest,raw_loader,changes_for,progress=None):
    ids=list(manifest.stay_id.astype(str));need(len(ids)==len(set(ids)) and set(manifest.split)=={'train'},'FIT_MEMBERSHIP')
    seen=[];pending=[]
    def loader(key):
        sid=str(key);need(not pending and len(seen)<len(ids) and sid==ids[len(seen)],'FIT_ORDER');raw=raw_loader(sid);pending.append(sid);return raw
    def cleaner(windowed):
        need(len(pending)==1,'FIT_CLEAN_CALL');sid=pending.pop();clean,audit=repaired(source,windowed,changes_for(sid));seen.append(sid)
        if progress:progress(len(seen),len(ids))
        return clean,audit
    fn=replace_globals(source.fit_preprocessor,clean_episode=cleaner)
    fit=fn(manifest,episode_loader=loader);need(seen==ids and not pending and fit['fit_stays']==len(ids),'FIT_COVERAGE');return fit

def event(source,raw,changes,fit,valid):
    frame,_=repaired(source,raw,changes);cells=int(frame[source.VARIABLES].notna().to_numpy().sum());need(bool(cells)==bool(valid),'UNIT_REPAIR_VALIDITY_CHANGED')
    if not valid:return None,0
    data=fast.fast_build_stay(frame,fit,cc.CanonicalFrameSource(source,frame));gen.validate_tensor(data,cells);return data,cells

def slow_event(source,raw,changes,fit):
    frame,_=repaired(source,raw,changes)
    fn=replace_globals(source.build_stay,_window=lambda x:x,clean_episode=lambda x:(x,{}))
    row=pd.Series(dict(stay_id='1',subject_id='1',label=0,cxr_hour=1.,cxr_age=47.,cxr_path='synthetic',ehr_path='1'))
    return {k:np.asarray(v) for k,v in fn(row,fit,episode_loader=lambda _:frame).items() if k in FIELDS}

def equal(a,b):return all(a[k].dtype==b[k].dtype and a[k].shape==b[k].shape and np.array_equal(a[k],b[k]) for k in FIELDS)

def fit_validate(fit,old):
    need(fit['categorical_vocab']==old['categorical_vocab'] and fit['categorical_variables']==old['categorical_variables'],'VOCAB_CHANGED')
    changed=sorted(k for k,v in fit['numeric_stats'].items() if v!=old['numeric_stats'][k]);need(set(changed)<= {cc.T,cc.O},'UNEXPECTED_NORMALIZATION_CHANGE');return changed

@contextmanager
def lock(root):
    root.mkdir(parents=True,exist_ok=True)
    with (root/'writer.lock').open('a+b') as h:
        h.seek(0,2)
        if h.tell()==0:h.write(b'0');h.flush()
        h.seek(0)
        if os.name=='nt':
            import msvcrt;msvcrt.locking(h.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl;fcntl.flock(h.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:yield
        finally:
            h.seek(0)
            if os.name=='nt':msvcrt.locking(h.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(h.fileno(),fcntl.LOCK_UN)

def initdb(path,binding):
    c=sqlite3.connect(path)
    try:
        c.execute('PRAGMA journal_mode=DELETE');c.execute('PRAGMA synchronous=FULL')
        with c:
            c.execute('CREATE TABLE IF NOT EXISTS materialization_meta (k TEXT PRIMARY KEY,v TEXT NOT NULL)')
            saved=dict(c.execute('SELECT k,v FROM materialization_meta'))
            if not saved:
                c.execute(gen.SCHEMA);c.executemany('INSERT INTO materialization_meta VALUES (?,?)',[('binding',binding),('status','BUILDING')])
            else:need(saved=={'binding':binding,'status':'BUILDING'} or saved=={'binding':binding,'status':'COMPLETE'},'CACHE_BINDING')
        return c
    except BaseException:c.close();raise

def identity(row):return (int(row['ordinal']),str(row['stay_id']),str(row['subject_id']),str(row['role']),int(row['label']))
def verify_db(c,rows,full):
    got=list(c.execute('SELECT ordinal,stay_id,subject_id,role,label FROM tensors ORDER BY ordinal'))
    need(got==[identity(r) for r in rows[:len(got)]] and len(got)<=len(rows),'CACHE_PREFIX')
    if full:
        need(len(got)==len(rows),'CACHE_COUNT');need(c.execute('PRAGMA integrity_check').fetchone()==('ok',),'CACHE_INTEGRITY')
        last=time.monotonic()
        for ordinal,valid,a,ah,b,bh in c.execute('SELECT ordinal,anchor_valid,ehr48,ehr48_sha,ehrcxr,ehrcxr_sha FROM tensors ORDER BY ordinal'):
            need(valid==int(rows[ordinal]['anchor_valid']),'CACHE_ANCHOR')
            for blob,h in [(a,ah)]+([(b,bh)] if valid else []):
                need(hashlib.sha256(blob).hexdigest()==h,'CACHE_PAYLOAD');
                with np.load(__import__('io').BytesIO(blob),allow_pickle=False) as z:gen.validate_tensor({k:z[k] for k in FIELDS},int(z['mask'].sum()))
            if not valid:need(b is None and bh is None,'CACHE_INVALID_ANCHOR')
            if time.monotonic()-last>=30:say(f'P11E_ARM_A_VERIFY stays={ordinal+1}/{len(rows)}');last=time.monotonic()
    return len(got)

def get_raw(a,e,key,digests):
    sid=key[1];col='ehr48' if key[2]=='final' else 'ehrcxr';r=e.execute(f'SELECT {col},{col}_sha FROM episodes WHERE stay_id=?',(sid,)).fetchone()
    need(r is not None and hashlib.sha256(r[0]).hexdigest()==r[1],'EPISODE_HASH')
    if key in digests:need(r[1]==digests[key],'REPAIR_EPISODE_HASH')
    return cc.unpack_frame(r[0])

def main(args):
    cc.pin(HERE/'correction_core.py',CORE);cc.pin(HERE/'tensor_generator.py',GEN);cc.pin(HERE/'tensor_core_v3.py','a983da59cba368a6a8fdb3a97fca0f4f07045b144008826aaa74b473ba8a2482')
    cc.pin(args.audit/'run_audit_v31.py',DRIVER);cc.pin(args.audit/'pins.json',PINS)
    pre=read(cc.pin(args.results/'p11e_correction_core_preflight_v1.json',PRE));impact=read(cc.pin(args.results/'temperature_tensor_impact_aggregate_v31.json',IMPACT))
    need(pre['status']=='PASS' and impact['status']=='COMPLETED' and impact['legacy_parity']['physical_totals']['counts']['samples_changed']==0,'PREVIOUS_GATE')
    policy=cc.pin(args.results/'preprocessing_policy_candidate_aggregate_v1.json',cc.POLICY_SHA);db=cc.pin(args.scratch/'P11D_Policy_V1/PRIVATE_policy_deltas.sqlite3',cc.DELTA_SHA)
    idx,digests,_,_=cc.read_repairs(db);a=load('p11e_v31',args.audit/'run_audit_v31.py').Audit(args.repo)
    need(a.binding==impact['execution_binding_sha256'],'AUDIT_BINDING');need(cc.sha(HERE/'tensor_core_v3.py')==cc.sha(Path(a.core.__file__)),'BUILDER_PIN')
    devkeys={k for k in idx if k[0]==DEV};eligible={(DEV,str(r['stay_id']),v) for r in a.members[2,DEV] for v in ('final','cxr')};need(devkeys<=eligible and sum(len(idx[k]) for k in devkeys)==18492,'DEVELOPMENT_DELTA_COVERAGE')
    root=args.repo/'phase3_p11e_arm_a_v1/private_work';out=args.results/'p11e_arm_a_dev_tensors_aggregate_v1.json'
    binding=canon({'audit':a.binding,'preflight':PRE,'impact':IMPACT,'policy':cc.POLICY_SHA,'delta':cc.DELTA_SHA,'runner':cc.sha(__file__),'builder':cc.sha(HERE/'tensor_core_v3.py'),'core':CORE,'scope':DEV})
    with lock(root):
        # Bounded authentic original-vs-fast checks for each role/view + affected oxygen stay.
        smoke=Counter()
        with closing(cc.ro(a.episodes[DEV])) as e:
            for f in FOLDS:
                rows=a.members[f,DEV];chosen=set()
                for role in a.roles[f].role.unique():
                    rr=[r for r in rows if r['role']==role];chosen.add(str(rr[0]['stay_id']));chosen.add(str(rr[-1]['stay_id']))
                    invalid=next((r for r in rr if not int(r['anchor_valid'])),None)
                    if invalid is not None:chosen.add(str(invalid['stay_id']))
                chosen|={k[1] for k,v in idx.items() if k[0]==DEV and any(x[0]==cc.O for x in v)}
                for view in ('final','cxr'):
                    chosen.add(next(k[1] for k in sorted(devkeys) if k[2]==view and any(x[4] is None for x in idx[k])))
                for r in rows:
                    sid=str(r['stay_id'])
                    if sid not in chosen:continue
                    for view,valid in [('final',1),('cxr',int(r['anchor_valid']))]:
                        k=(DEV,sid,view);raw=get_raw(a,e,k,digests);changes=idx.get(k,[]);candidate,n=event(a.source,raw,changes,a.fits[f],valid)
                        if valid:need(equal(candidate,slow_event(a.source,raw,changes,a.fits[f])),'AUTHENTIC_BUILDER_PARITY')
                        smoke['views']+=1;smoke['invalid_anchors']+=1-valid;smoke['oxygen_cells']+=sum(x[0]==cc.O for x in changes)
        need(smoke['oxygen_cells']==3,'AUTHENTIC_OXYGEN_COVERAGE');say('P11E_ARM_A_SMOKE_PASS views='+str(smoke['views']))
        if args.mode=='smoke':return
        runs=[]
        for f in FOLDS:
            dest=root/f'fold{f}';dest.mkdir(exist_ok=True);fitp=dest/'PRIVATE_fit.json';path=dest/'tensors.sqlite3';marker=dest/'completion.json';rows=a.members[f,DEV]
            fb=canon({'base':binding,'fold':f});start=time.monotonic();last=start
            if fitp.exists():
                saved=read(fitp);need(saved['binding']==fb and canon(saved['fit'])==saved['fit_sha256'],'FIT_CHECKPOINT');fit=saved['fit']
            else:
                with closing(cc.ro(a.episodes[DEV])) as e:
                    def progress(n,total):
                        nonlocal last
                        if time.monotonic()-last>=30:say(f'P11E_ARM_A_REFIT fold={f} stays={n}/{total}');last=time.monotonic()
                    fit=fit_corrected(a.source,fast.fit_only_manifest(a.roles[f]),lambda sid:get_raw(a,e,(DEV,sid,'final'),digests),lambda sid:idx.get((DEV,sid,'final'),[]),progress)
                fit_validate(fit,a.fits[f]);atomic(fitp,{'binding':fb,'fit_sha256':canon(fit),'fit':fit})
            changed=fit_validate(fit,a.fits[f]);need(cc.T in changed,'TEMPERATURE_FIT_UNCHANGED');dbbind=canon({'base':fb,'fit':canon(fit)})
            if marker.exists():
                rec=read(marker);need(rec['binding']==dbbind and cc.sha(path)==rec['database_sha256'] and cc.sha(fitp)==rec['fit_file_sha256'],'COMPLETION_BINDING');runs.append(rec);continue
            # Confirm candidate-refitted parity with the original slow builder before writing a fold.
            with closing(cc.ro(a.episodes[DEV])) as e:
                for view in ('final','cxr'):
                    key=next(k for k in sorted(devkeys) if k[2]==view and any(x[4] is None for x in idx[k]))
                    raw=get_raw(a,e,key,digests);ev,n=event(a.source,raw,idx[key],fit,1);need(equal(ev,slow_event(a.source,raw,idx[key],fit)),'REFITTED_BUILDER_PARITY')
            need(shutil.disk_usage(dest).free>=2*(1<<30)+max(0,a.tensors[f,DEV].stat().st_size-(path.stat().st_size if path.exists() else 0)),'PRIVATE_DISK_SPACE')
            with closing(initdb(path,dbbind)) as c,closing(cc.ro(a.episodes[DEV])) as e,closing(cc.ro(a.tensors[f,DEV])) as t:
                t.row_factory=sqlite3.Row
                n=verify_db(c,rows,False);say(f'P11E_ARM_A_BUILD fold={f} stays={n}/{len(rows)}')
                for lo in range(n,len(rows),BATCH):
                    with c:
                        for r in rows[lo:lo+BATCH]:
                            sid=str(r['stay_id']);blobs=[]
                            for view,valid in [('final',1),('cxr',int(r['anchor_valid']))]:
                                k=(DEV,sid,view);raw=get_raw(a,e,k,digests);ev,cells=event(a.source,raw,idx.get(k,[]),fit,valid);blobs.extend(gen.pack_tensor(ev,cells) if valid else (None,None))
                            old=t.execute('SELECT cxr_elapsed_num,cxr_elapsed_den FROM tensors WHERE stay_id=?',(sid,)).fetchone();need(old is not None,'SOURCE_IDENTITY');c.execute('INSERT INTO tensors VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',(*identity(r),str(old[0]),str(old[1]),int(r['anchor_valid']),*blobs))
                    need(shutil.disk_usage(dest).free>=2*(1<<30),'PRIVATE_DISK_SPACE')
                    if time.monotonic()-last>=30:say(f'P11E_ARM_A_BUILD fold={f} stays={min(lo+BATCH,len(rows))}/{len(rows)}');last=time.monotonic()
                verify_db(c,rows,True)
                with c:c.execute("UPDATE materialization_meta SET v='COMPLETE' WHERE k='status'")
            rec={'fold':f,'binding':dbbind,'database_sha256':cc.sha(path),'fit_file_sha256':cc.sha(fitp),'stays':len(rows),'valid_views':sum(1+int(r['anchor_valid']) for r in rows),'invalid_anchors':sum(1-int(r['anchor_valid']) for r in rows),'changed_normalization_variables':changed,'roles':dict(Counter(r['role'] for r in rows))};atomic(marker,rec);runs.append(rec);say(f'P11E_ARM_A_FOLD_COMPLETE fold={f}')
        a.seal();cc.pin(db,cc.DELTA_SHA);cc.pin(policy,cc.POLICY_SHA)
        need(sum(r['stays'] for r in runs)==14724,'TOTAL_STAYS');result={'status':'COMPLETE','artifact_type':'P11E_ARM_A_DEV_TENSORS_V1','aggregate_only':True,'binding_sha256':binding,'physical_folds':3,'logical_seed_contexts':9,'physical_view_slots':29448,'selected_unit_delta_records_all_scopes':34428,'selected_unit_delta_records_development':sum(len(v) for k,v in idx.items() if k[0]==DEV),'smoke':dict(smoke),'runs':runs,'training':False,'raw_scan':False,'holdout_materialized':False,'limitations':['Development only; historical and no-AP tensors deferred until evaluation.','Post-clean selected-cell corrections only; no upstream discarded-row recovery.','Historical conversion counters retained; corrected observed_clean counts updated.','No model performance results.']};fast.assert_aggregate_safe(result);atomic(out,result);say('UPLOAD: '+str(out))

def selftest():
    import tempfile
    src=load('p11e_synthetic_ehr',cc.pin(HERE/'ehr_reference.py',cc.SOURCE_SHA))
    frame=pd.DataFrame([{**{v:np.nan for v in src.VARIABLES},'Hours':1.,cc.O:1.,cc.T:37.},{**{v:np.nan for v in src.VARIABLES},'Hours':2.,cc.O:95.,cc.T:38.}]);changes=[(cc.O,1.,0,100.,1.),(cc.T,2.,1,38.,None)]
    manifest=pd.DataFrame({'stay_id':['1'],'ehr_path':['1'],'split':['train']})
    old=src.fit_preprocessor(manifest,episode_loader=lambda _:frame);new=fit_corrected(src,manifest,lambda _:frame,lambda _:changes)
    assert new['numeric_stats'][cc.O]['mean']==48. and new['numeric_stats'][cc.T]['count']==1 and fit_validate(new,old)==[cc.O,cc.T]
    assert fit_corrected(src,manifest,lambda _:frame,lambda _:[])==old
    ev,cells=event(src,frame,changes,new,1);assert equal(ev,slow_event(src,frame,changes,new)) and cells==3
    assert event(src,frame.iloc[:0],[],new,0)==(None,0)
    try:event(src,frame,[(cc.O,1.,0,1.,99.)],new,1)
    except RuntimeError:pass
    else:raise AssertionError('legacy mismatch accepted')
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'tensors.sqlite3';rows=[dict(ordinal=0,stay_id='1',subject_id='2',role='fit',label=1,anchor_valid=0)];b,h=gen.pack_tensor(ev,cells)
        with closing(initdb(path,'synthetic')) as c:
            assert verify_db(c,rows,False)==0
            with c:c.execute('INSERT INTO tensors VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',(*identity(rows[0]),'3600','1',0,b,h,None,None))
        with closing(initdb(path,'synthetic')) as c:assert verify_db(c,rows,True)==1
        try:initdb(path,'wrong')
        except RuntimeError:pass
        else:raise AssertionError('bad binding accepted')
    say('P11E_ARM_A_SELF_TEST_PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['smoke','run','self-test'],required=True)
    for n in ('repo','audit','results','scratch'):p.add_argument('--'+n,type=Path)
    a=p.parse_args()
    try:
        selftest()
        if a.mode!='self-test':
            need(all(getattr(a,n) is not None for n in ('repo','audit','results','scratch')),'ARGUMENTS');main(a)
    except KeyboardInterrupt:say('P11E_ARM_A_INTERRUPTED');sys.exit(130)
    except Exception as ex:
        tag=str(ex);say('P11E_ARM_A_FAILED:'+tag if tag.isupper() and tag.replace('_','').isalnum() else 'P11E_ARM_A_FAILED:'+type(ex).__name__);sys.exit(1)
