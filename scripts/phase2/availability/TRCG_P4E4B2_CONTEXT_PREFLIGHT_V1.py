#!/usr/bin/env python3
"""Read-only corrected episode / fit-role preprocessing preflight.
No model execution, persisted tensors, clinical exports, or raw table reads.
Original P5 contexts are read for authenticated role membership only.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, os, sqlite3, sys, traceback
from collections import Counter
from contextlib import closing
from pathlib import Path
from fractions import Fraction
from dataclasses import replace
import numpy as np
import pandas as pd

GEN='7adadaa7750429cd3ee788c0d056231722e80edcdfc0a6e092e1de127aa1320a'
RESULT='925df8280b45b395a18bda8b13a831e0570872f15d0d5022fd51eb0807f122a2'
DB='9fb9ac85b654386fdfab3da2a972eabede139787940918a7cec3ab220231b22a'
STAT='9d8e7d86620ca982e91662a9929e045e38fd9b121198223dc0e9156bf38fee5f'
PRIOR='1baadf838e58fe9a5ac586c384b11a94486f748240397f7641b6e715729e5c54'
EHR='f2cbfdfdba4874deefee71863db008f55b2f207d6663434de18bdb4886b218af'
MANIFEST='13c8ea04c32d6c5f585ddc7004a55ead1f654de91d4328877b16b06c377375cd'
POLICY='d509c1e4068c246520fd173f925b135afa70717ed93f0625c50f70a68e38a604'
ROLES=('fit','monitor','calibration','outer_evaluation')
STAGE='setup'

def need(ok,reason):
    if not ok: raise RuntimeError(reason)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()

def verify(p,h):need(Path(p).is_file() and not Path(p).is_symlink() and sha(p)==h,'pinned_file_mismatch')

def load(name,p):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def readjson(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def open_db(p):
    c=sqlite3.connect(Path(p).resolve(strict=True).as_uri()+'?mode=ro&immutable=1',uri=True)
    c.execute('PRAGMA query_only=ON');return c

class Episodes:
    def __init__(self,c,gen):self.c=c;self.gen=gen
    def frame(self,sid,view):
        need(view in ('48','cxr'),'invalid_view')
        col='ehr48' if view=='48' else 'ehrcxr';hashcol='ehr48_sha' if view=='48' else 'ehrcxr_sha'
        row=self.c.execute(f'SELECT {col},{hashcol} FROM episodes WHERE stay_id=?',(str(sid),)).fetchone()
        need(row is not None,'missing_episode');blob,digest=row
        need(hashlib.sha256(blob).hexdigest()==digest,'episode_payload_hash_mismatch')
        return self.gen.unpack_frame(blob)
    def metadata(self):
        return {r[0]:(r[1],int(r[2]),Fraction(int(r[3]),int(r[4])),int(r[5])) for r in self.c.execute('SELECT stay_id,subject_id,label,cxr_elapsed_num,cxr_elapsed_den,anchor_valid FROM episodes')}

class FitLoader:
    def __init__(self,episodes,allowed):self.episodes=episodes;self.allowed=set(map(str,allowed));self.calls=Counter()
    def __call__(self,key):
        key=str(key);need(key in self.allowed,'nonfit_episode_requested');self.calls[key]+=1
        return self.episodes.frame(key,'48')
    def finish(self):need(self.calls==Counter({k:1 for k in self.allowed}),'fit_loader_scope_or_multiplicity_mismatch')

def validate_frame(frame,limit,valid,variables,clean_episode):
    need(set(frame.columns)=={'Hours',*variables} and frame.columns.is_unique,'raw_schema_mismatch')
    hours=pd.to_numeric(frame.Hours,errors='coerce').to_numpy(dtype=float)
    # These checks are numerical sanity checks on serialized chart-hour coordinates,
    # not a replacement for the exact rational eligibility audit upstream.
    need(np.isfinite(hours).all() and (hours>=0).all() and (hours<=float(limit)+1e-10).all(),'episode_time_outside_bound')
    need(len(set(hours))==len(hours),'corrected_duplicate_hours')
    clean,_=clean_episode(frame);observed=int(clean[variables].notna().sum().sum())
    need(bool(observed)==bool(valid),'anchor_or_final_observation_mismatch')
    return observed,len(frame)

def validate_tensor(event,expected_cells):
    a={k:np.asarray(event[k]) for k in ('times','normalized_time','values','categories','mask','delta')}
    n=len(a['times']);need(n>0,'empty_valid_tensor')
    for k in a:
        need(np.isfinite(a[k]).all(),'nonfinite_tensor')
        need(a[k].shape==((n,) if k in ('times','normalized_time') else (n,17)),'tensor_shape')
        need(a[k].dtype==(np.int64 if k=='categories' else np.float32),'tensor_dtype')
    need((np.diff(a['times'])>=0).all(),'tensor_time_order')
    need(np.array_equal(a['normalized_time'],a['times']/np.float32(48)),'normalized_time')
    need(np.isin(a['mask'],[0,1]).all() and int(a['mask'].sum())==expected_cells,'mask_count')
    need((a['delta']>=0).all() and (a['delta']<=1).all(),'delta_range')
    need((a['categories']>=0).all(),'negative_category')
    need((a['values'][a['mask']==0]==0).all() and (a['categories'][a['mask']==0]==0).all(),'missing_value_encoding')

def build_probe(row,fit,ep,view,valid,expected_cells,build_stay):
    if not valid:
        need(view=='cxr' and expected_cells==0,'invalid_final_view')
        # No fabricated EHR token; no invocation of build_stay or encoder.
        return False
    r=row.copy();r['ehr_path']=str(row['stay_id'])
    e=build_stay(r,fit,episode_loader=lambda key:ep.frame(key,view));validate_tensor(e,expected_cells);return True

def self_test(gen):
    from p1r.ehr import VARIABLES,clean_episode,fit_preprocessor,build_stay
    raw=pd.DataFrame([{**{v:np.nan for v in VARIABLES},'Hours':1.,'Heart Rate':80.},{**{v:np.nan for v in VARIABLES},'Hours':2.,'Heart Rate':100.}]);empty=raw.iloc[:0].copy()
    with closing(sqlite3.connect(':memory:')) as c:
        c.execute(gen.SCHEMA)
        for sid,label,anchor in [('1',0,raw.iloc[:1]),('2',1,empty)]:
            p,q=gen.pack_frame(raw),gen.pack_frame(anchor)
            c.execute('INSERT INTO episodes VALUES(?,?,?,?,?,?,?,?,?,?)',(sid,sid,label,'3600','1',int(len(anchor)>0),p,q,hashlib.sha256(p).hexdigest(),hashlib.sha256(q).hexdigest()))
        ep=Episodes(c,gen);loader=FitLoader(ep,['1']);m=pd.DataFrame({'stay_id':['1','2'],'split':['train','monitor'],'ehr_path':['1','2']});fit=fit_preprocessor(m,episode_loader=loader);loader.finish()
        need(fit['numeric_stats']['Heart Rate']['mean']==90.,'synthetic_fit')
        try:loader('2')
        except RuntimeError:pass
        else:raise AssertionError('nonfit accepted')
        r=pd.Series(dict(stay_id='1',subject_id='1',label=0,cxr_hour=1.,cxr_age=47.,cxr_path='synthetic',ehr_path='1'))
        need(validate_frame(ep.frame('1','48'),48,True,VARIABLES,clean_episode)==(2,2),'synthetic_frame')
        need(build_probe(r,fit,ep,'48',True,2,build_stay),'synthetic_final')
        need(build_probe(r,fit,ep,'cxr',True,1,build_stay),'synthetic_anchor')
        need(validate_frame(ep.frame('2','cxr'),1,False,VARIABLES,clean_episode)==(0,0),'synthetic_empty')
        need(not build_probe(r,fit,ep,'cxr',False,0,build_stay),'synthetic_skip')
        c.execute("UPDATE episodes SET ehr48_sha='wrong' WHERE stay_id='1'")
        try:ep.frame('1','48')
        except RuntimeError:pass
        else:raise AssertionError('bad payload accepted')
    print('P4E4B2_SYNTHETIC_PREFLIGHT: PASS',flush=True)

def main():
    global STAGE
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--repo',required=True);p.add_argument('--generator-source',required=True)
    for x in ('episode-result','task4-source','replay-preflight-source'):p.add_argument('--'+x)
    p.add_argument('--self-test',action='store_true');p.add_argument('--approve-readonly-preprocessing-audit',action='store_true');a=p.parse_args()
    repo=Path(a.repo).resolve(strict=True);sys.path.insert(0,str(repo));sys.dont_write_bytecode=True
    verify(repo/'p1r/ehr.py',EHR);gpath=Path(a.generator_source).resolve(strict=True);verify(gpath,GEN);gen=load('_episode_generator_verified',gpath)
    if a.self_test:self_test(gen);return
    need(a.approve_readonly_preprocessing_audit and all([a.episode_result,a.task4_source,a.replay_preflight_source]),'explicit_audit_approval_required')
    os.chdir(repo)
    resultpath=Path(a.episode_result).resolve(strict=True);statpath=Path(a.task4_source).resolve(strict=True);priorpath=Path(a.replay_preflight_source).resolve(strict=True)
    pins={resultpath:RESULT,statpath:STAT,priorpath:PRIOR,gpath:GEN,repo/'p1r/artifacts/cache/trcg_manifest.csv':MANIFEST}
    for path,digest in pins.items():verify(path,digest)
    prior=load('_prior_verified',priorpath);pins.update({repo/k:v for k,v in prior.SOURCE_PINS.items()})
    for path,digest in pins.items():verify(path,digest)
    old=load('_task4_verified',statpath);old.verify_protected(repo)
    result=readjson(resultpath);need(result['status']=='EPISODES_COMPLETE' and result['audit_exact_reproduction'] and result['database_sha256']==DB and result['policy_sha256']==POLICY,'episode_report_gate')
    root=repo/'p4e1/generated/corrected-availability-v1/episodes-v1';db=root/'episodes.sqlite3'
    need(root.resolve().is_relative_to(repo) and not root.is_symlink(),'private_database_path')
    verify(db,DB);need(db.stat().st_size==result['database_bytes'] and readjson(root/'completion.json')==result,'database_completion_binding')
    need(not any(Path(str(db)+s).exists() for s in ('-wal','-shm','-journal')),'database_sidecar_present')
    from p1r.ehr import VARIABLES,clean_episode,build_stay
    from p5.production_runtime import build_authorized_runtime,require_context
    from p5.production_execution import _compat_context
    from p4.v2_protocol import fit_v2_ehr_preprocessor,validate_v2_preprocessor,canonical_hash
    STAGE='authenticated_roles'
    manifest,ledger,ledger_sha,preflight,sealed=old.official_preflight(repo,repo/'p1r/artifacts')
    source=pd.read_csv(preflight.source_manifest_path,dtype={'stay_id':str,'subject_id':str});source=source.loc[source.split.eq('train')].reset_index(drop=True)
    need(len(source)==4908 and source.stay_id.is_unique and source.subject_id.nunique()==4406 and int(source.label.sum())==736,'source_population')
    runs=[];outer={};checked_contexts=[]
    with closing(open_db(db)) as conn:
        need(conn.execute('PRAGMA integrity_check').fetchone()==('ok',),'sqlite_integrity')
        ep=Episodes(conn,gen);meta=ep.metadata();need(set(meta)==set(source.stay_id),'database_stay_membership')
        STAGE='full_database_readonly_validation';totals=Counter();cell_counts={}
        for i,r in enumerate(source.itertuples(index=False),1):
            sub,y,elapsed,valid=meta[r.stay_id]
            need(sub==r.subject_id and y==int(r.label) and valid in (0,1) and 0<=elapsed<=172800,'database_identity_or_anchor')
            # Old manifest is second-truncated; database stores exact elapsed seconds.
            need(abs(float(elapsed/3600)-float(r.cxr_hour))*3600<=1.000001,'manifest_cxr_time_binding')
            for view,limit,v in [('48',48,True),('cxr',elapsed/3600,bool(valid))]:
                n,rows=validate_frame(ep.frame(r.stay_id,view),limit,v,VARIABLES,clean_episode);cell_counts[(r.stay_id,view)]=n;totals[view+'_cells']+=n;totals[view+'_rows']+=rows;totals['views']+=1
            totals['valid_anchors']+=valid
            if i%1000==0:print(f'P4E4B2_DATABASE_PROGRESS {i}/4908',file=sys.stderr,flush=True)
        need(dict(totals)=={'48_cells':1960074,'48_rows':441495,'cxr_cells':1199137,'cxr_rows':277264,'views':9816,'valid_anchors':4837},'database_aggregate_reconciliation')
        for fold in old.FOLDS:
            for seed in old.SEEDS:
                STAGE=f'fold_{fold}_seed_{seed}';print('P4E4B2_START '+STAGE,file=sys.stderr,flush=True)
                rt=build_authorized_runtime(manifest,ledger,ledger_sha,preflight=preflight,outer_fold=fold,seed=seed);ctx=require_context(rt);compat=_compat_context(ctx)
                role=pd.read_csv(ctx.role_manifest_path,dtype={'stay_id':str,'subject_id':str})
                for k in ('stay_id','subject_id','label','cxr_path'):need(np.array_equal(role[k].astype(str),source[k].astype(str)),'ordered_role_identity_mismatch')
                need(set(role.role)==set(ROLES) and role.groupby('subject_id').role.nunique().max()==1,'role_isolation')
                ids=set(role.loc[role.role.eq('outer_evaluation'),'stay_id']);need(fold not in outer or outer[fold]==ids,'outer_seed_membership');outer[fold]=ids
                fit_ids=set(role.loc[role.role.eq('fit'),'stay_id']);frame=compat.protocol.manifest.copy();need(set(frame.loc[frame.role.eq('fit'),'stay_id'])==fit_ids,'compat_fit_membership');frame['ehr_path']=frame.stay_id.astype(str)
                fp=canonical_hash({'version':'p4e4b2-preflight-v1','original_split':ctx.split_fingerprint,'database':DB,'policy':POLICY,'fold':fold,'seed':seed})
                proto=replace(compat.protocol,manifest=frame,fingerprint=fp,settings={**compat.protocol.settings,'corrected_episode_database_sha256':DB})
                loader=FitLoader(ep,fit_ids);fit=fit_v2_ehr_preprocessor(proto,episode_loader=loader);loader.finish();fit_hash=validate_v2_preprocessor(fit,protocol=proto)
                need(fit['fit_stays']==len(fit_ids),'fit_stay_count')
                probes=Counter();counts={}
                for name in ROLES:
                    rr=role.loc[role.role.eq(name)];counts[name]={'stays':len(rr),'subjects':int(rr.subject_id.nunique()),'deaths':int(rr.label.sum()),'invalid_anchors':sum(1-meta[k][3] for k in rr.stay_id)}
                    # Deterministic coverage of first valid/invalid member in each role.
                    for valid in (1,0):
                        subset=rr.loc[rr.stay_id.map(lambda k:meta[k][3]==valid)]
                        if subset.empty:continue
                        row=subset.iloc[0].copy();sid=row.stay_id;hour=float(meta[sid][2]/3600);row['cxr_hour']=hour;row['cxr_age']=48-hour
                        for view in ('48','cxr'):
                            built=build_probe(row,fit,ep,view,view=='48' or bool(valid),cell_counts[(sid,view)],build_stay)
                            probes['built_tensor_views' if built else 'invalid_anchor_bypasses']+=1
                need(sum(c['stays'] for c in counts.values())==4908 and sum(c['invalid_anchors'] for c in counts.values())==71,'role_count_conservation')
                after=require_context(rt);need(after.metadata==ctx.metadata,'original_context_changed')
                checked_contexts.append(ctx.metadata['role_manifest_sha256'])
                runs.append({'fold':fold,'seed':seed,'original_split_fingerprint':ctx.split_fingerprint,'original_role_manifest_sha256':ctx.metadata['role_manifest_sha256'],'preflight_corrected_split_fingerprint':fp,'in_memory_preprocessing_hash':fit_hash,'fit_loader_exact_scope':True,'roles':counts,'tensor_probes':dict(probes)})
                print('P4E4B2_DONE '+STAGE,file=sys.stderr,flush=True)
    STAGE='final_integrity';union=set().union(*outer.values());need(len(runs)==9 and len(union)==sum(map(len,outer.values()))==2944,'outer_union')
    held=source.loc[source.stay_id.isin(union)];need(held.subject_id.nunique()==2648 and int(held.label.sum())==442,'outer_population')
    verify(db,DB)
    for path,digest in pins.items():verify(path,digest)
    old.verify_protected(repo)
    print(json.dumps({'status':'PASS','artifact_type':'TRCG_P4E4B2_CONTEXT_PREFLIGHT_V1','aggregate_only':True,'source_sha256':sha(Path(__file__).resolve()),'database_sha256':DB,'episode_result_sha256':RESULT,'policy_sha256':POLICY,'database_totals':dict(totals),'runs':runs,'outer_population':{'stays':2944,'subjects':2648,'deaths':442},'original_p5_protected_pins_verified':True,'historical_holdout_episodes_not_read':True,'no_raw_scan_persistent_tensors_or_model_execution':True,'limitations':['Fit-only preprocessing fitted in memory; no transforms or tensors persisted. Tensor probes are deterministic first valid/invalid stay per role, not all transformed stays.','Invalid anchor views bypass tensor construction; zero embedding and model-specific reliability behavior still require integration testing.','Original context reads authenticate roles, not permission to reuse old EHR tensors or alignment. No CXR checkpoint or representation reuse authorized.','Float chart-hour bound check is a serialization sanity check; exact raw eligibility is established by the upstream audit.']},sort_keys=True,indent=2,allow_nan=False))

if __name__=='__main__':
    try:main()
    except Exception as e:
        frames=[{'file':Path(f.filename).name,'function':f.name,'line':f.lineno} for f in traceback.extract_tb(e.__traceback__)[-5:]]
        print(json.dumps({'status':'STOPPED','stage':STAGE,'exception':type(e).__name__,'frames':frames}),file=sys.stderr);sys.exit(1)
