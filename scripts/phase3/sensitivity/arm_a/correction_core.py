#!/usr/bin/env python
"""Local correction primitives + bounded authentic preflight; not a training runner.
Apply unit deltas AFTER historical cleaning, never run heuristic unit conversion twice.
Same-subject off-diagonal contrastive negatives are masked in both directions.
No patient-level output, no raw-table scan, no GPU work.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, math, os, sqlite3, sys, zlib
from collections import Counter, defaultdict
from contextlib import closing, redirect_stdout, redirect_stderr
from pathlib import Path
import io
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

POLICY_SHA='f03d3648e125630c4f9d30aa27ccaea21f4b749d9d3b71edf08445fd998a0dcc'
DELTA_SHA='53c26769e791019ca888bd68113fbbf63c7415e4c6cb731ad0639161c8a53453'
TEMP_SHA='b41aa22b53aecc70c9d04625b32011f4567beb508bcf0a51caf9475624be7623'
SOURCE_SHA='f2cbfdfdba4874deefee71863db008f55b2f207d6663434de18bdb4886b218af'
EPISODES={
 'development_training_population':('corrected-availability-v1/episodes-v1/episodes.sqlite3','9fb9ac85b654386fdfab3da2a972eabede139787940918a7cec3ab220231b22a'),
 'historical_validation':('historical-paired-evaluation-v1/episodes-v1/val/episodes.sqlite3','3adefd42a6341f5b4c755257a4ac0fa4decaa6a34db0469f5b0142debaf8c7a1'),
 'historical_test_union':('historical-paired-evaluation-v1/episodes-v1/test/episodes.sqlite3','4ee69e4d2cc60387009e13804ab81b124f3027bc7eb2ad1c7ae551ece0a45d2e'),
 'genuine_no_ap_union':('genuine-no-ap-evaluation-v1/episodes-v1/episodes.sqlite3','9aba83ccde3880944b4cefeecf590e4f4794ca108dfdbd16e1d7c505c56e74d2')}
T='Temperature'; O='Oxygen saturation'

def need(ok,tag):
    if not ok: raise RuntimeError(tag)
def sha(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def pin(path,h):
    p=Path(path).resolve(strict=True);need(sha(p)==h,'SOURCE_PIN_MISMATCH');return p
def ro(path):
    p=Path(path).resolve(strict=True)
    need(not any(Path(str(p)+x).exists() for x in ('-wal','-shm','-journal')),'SQLITE_SIDECAR')
    c=sqlite3.connect(p.as_uri()+'?mode=ro&immutable=1',uri=True);c.execute('PRAGMA query_only=ON');return c

def scalar(x):
    if pd.isna(x):return None
    x=float(x);need(math.isfinite(x),'NONFINITE_VALUE');return x

def patch_cleaned(frame, changes):
    """changes: (variable,hours,row_index,legacy,candidate); already canonical units.
    Return a copy; preserve time grid and other variables; no imputation/recleaning.
    """
    need(frame.Hours.is_unique,'TIME_GRID_DUPLICATE')
    out=frame.copy(deep=True);seen=set()
    for variable,h,i,legacy,candidate in changes:
        need(variable in (T,O) and variable in out.columns,'UNIT_VARIABLE')
        need(isinstance(i,int) and 0<=i<len(out),'ROW_INDEX')
        need((variable,i) not in seen,'DUPLICATE_PATCH');seen.add((variable,i))
        need(scalar(out.Hours.iloc[i])==scalar(h),'TIME_MISMATCH')
        j=out.columns.get_loc(variable)
        need(scalar(out.iat[i,j])==scalar(legacy),'LEGACY_VALUE_MISMATCH')
        need(legacy is not None and scalar(legacy)!=scalar(candidate),'INVALID_SELECTED_REPAIR')
        out.iat[i,j]=np.nan if candidate is None else float(candidate)
        need(scalar(out.iat[i,j])==scalar(candidate),'PATCH_ASSIGNMENT_MISMATCH')
    return out

class CanonicalFrameSource:
    """Use ONLY with an already-windowed, already-cleaned, patched frame.
    Proxy for a single builder call, not a general-purpose preprocessing object.
    """
    def __init__(self,source,frame): self.source=source;self.frame=frame
    def __getattr__(self,k):return getattr(self.source,k)
    def _window(self,frame):need(frame is self.frame,'PROXY_FRAME_MISMATCH');return frame
    def clean_episode(self,frame):need(frame is self.frame,'PROXY_FRAME_MISMATCH');return frame,{}

def same_subject_masked_loss(logits, subject_ids):
    """Symmetric diagonal-positive contrastive CE on precomputed scaled logits.
    Keep original projections/temperature; use original objective reduction only
    after verifying it is the same symmetric CE. Fail if any row lacks negatives.
    """
    need(logits.ndim==2 and logits.shape[0]==logits.shape[1] and logits.shape[0]>=2,'ALIGNMENT_SHAPE')
    need(logits.is_floating_point() and bool(torch.isfinite(logits).all()),'ALIGNMENT_LOGITS')
    n=logits.shape[0];ids=list(subject_ids);need(len(ids)==n and all(x is not None and str(x).strip() for x in ids),'SUBJECT_MEMBERSHIP')
    encoded={};codes=[]
    for x in ids:
        # Caller must authenticate canonical subject IDs; no float coercion.
        need(isinstance(x,(str,int,np.integer)) and not isinstance(x,bool),'SUBJECT_TYPE')
        x=str(x);codes.append(encoded.setdefault(x,len(encoded)))
    code=torch.tensor(codes,device=logits.device);diag=torch.eye(n,dtype=torch.bool,device=logits.device)
    blocked=code[:,None].eq(code[None,:]) & ~diag
    need(bool((~blocked & ~diag).any(dim=1).all()),'NO_VALID_NEGATIVES')
    masked=logits.masked_fill(blocked,float('-inf'));y=torch.arange(n,device=logits.device)
    return (F.cross_entropy(masked,y)+F.cross_entropy(masked.T,y))/2

def read_repairs(db):
    index=defaultdict(list);digests={};temps=set();counts=Counter()
    with closing(ro(db)) as c:
        need(dict(c.execute('SELECT k,v FROM meta')).get('status')=='COMPLETE','DELTA_INCOMPLETE')
        need(c.execute('PRAGMA quick_check').fetchone()==('ok',),'DELTA_INTEGRITY')
        need(c.execute('SELECT count(*) FROM delta').fetchone()[0]==201320,'TOTAL_DELTA_COUNT')
        need(c.execute('SELECT count(*) FROM completed').fetchone()[0]==17284,'VIEW_COUNT')
        for scope,stay,view,digest,var,h,i,old,new in c.execute("SELECT scope,stay,view,episode_sha,variable,hours,row_index,legacy,candidate FROM delta WHERE policy='selected_unit_repair' ORDER BY scope,stay,view,variable,row_index"):
            need(scope in EPISODES and view in ('final','cxr') and not (scope=='genuine_no_ap_union' and view!='final'),'SCOPE')
            need(var in (T,O) and isinstance(i,int) and i>=0 and scalar(h) is not None and 0<=h<=48 and scalar(old) is not None and scalar(old)!=scalar(new),'UNIT_DELTA_SCHEMA')
            key=(scope,str(stay),view);need(digests.setdefault(key,digest)==digest,'EPISODE_PIN_CONFLICT')
            index[key].append((var,h,i,old,new));counts[var,'removed' if new is None else 'changed']+=1
            if var==T:temps.add((scope,str(stay),view,digest,i,old,new))
    need(counts==Counter({(T,'removed'):207,(T,'changed'):34219,(O,'changed'):2}) and len(temps)==34426,'UNIT_COUNT')
    return index,digests,temps,counts

def unpack_frame(blob):
    special={'none':None,'NA':pd.NA,'NaT':pd.NaT,'nan':float('nan'),'+inf':float('inf'),'-inf':float('-inf')}
    return pd.DataFrame({name:pd.Series([special[x['special']] if isinstance(x,dict) else x for x in values],dtype=dtype) for name,dtype,values in json.loads(zlib.decompress(blob))})

def load_source(p):
    spec=importlib.util.spec_from_file_location('p11e_pinned_ehr',p);need(spec is not None and spec.loader is not None,'SOURCE_LOAD');m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m

def preflight(repo,results,scratch):
    repo=Path(repo);results=Path(results);scratch=Path(scratch)
    out=results/'p11e_correction_core_preflight_v1.json'
    need(not out.exists(),'OUTPUT_EXISTS')
    p=pin(results/'preprocessing_policy_candidate_aggregate_v1.json',POLICY_SHA);a=json.loads(p.read_text());need(a['status']=='COMPLETE' and a['legacy_episode_parity'] is True and a['private_delta_sha256']==DELTA_SHA,'POLICY_GATE')
    db=pin(scratch/'P11D_Policy_V1/PRIVATE_policy_deltas.sqlite3',DELTA_SHA)
    spec=json.loads((repo/'phase3_p11d_execution_v2/specs/tensor_execution_spec_v2.json').read_text(encoding='utf-8-sig'))
    temp=pin(spec['inputs']['temperature_delta']['path'],TEMP_SHA);source=pin(spec['inputs']['ehr_source']['path'],SOURCE_SHA)
    index,digests,temps,counts=read_repairs(db)
    with closing(ro(temp)) as c:
        need(dict(c.execute('SELECT k,v FROM meta')).get('status')=='COMPLETE','OLD_DELTA_INCOMPLETE')
        rows=c.execute('SELECT scope,stay_id,view,episode_sha,row_index,legacy,candidate FROM changes').fetchall()
    old={(s,str(i),v,h,j,a,b) for s,i,v,h,j,a,b in rows}
    need(len(rows)==34426 and old==temps,'TEMPERATURE_DELTA_PARITY')
    # Only bounded authentic row checks: both oxygen cells and one temperature-only
    # example per population/view, with a removal example when available.
    selected={k for k,v in index.items() if any(x[0]==O for x in v)}
    groups=defaultdict(list)
    for k,v in index.items():
        if any(x[0]==T for x in v):groups[k[0],k[2]].append(k)
    need(len(groups)==7,'TEMPERATURE_SCOPE_COVERAGE')
    for keys in groups.values():
        selected.add(next((k for k in keys if any(x[0]==T and x[4] is None for x in index[k])),keys[0]))
    sys.path.insert(0,str(repo));m=load_source(source)
    checked=Counter();files={p:POLICY_SHA,db:DELTA_SHA,temp:TEMP_SHA,source:SOURCE_SHA}
    for scope,(rel,h) in EPISODES.items():
        ep=pin(repo/'p4e1/generated'/rel,h);files[ep]=h
        with closing(ro(ep)) as c:
            for k in sorted(selected):
                if k[0]!=scope:continue
                col='ehr48' if k[2]=='final' else 'ehrcxr';r=c.execute(f'SELECT {col},{col}_sha FROM episodes WHERE stay_id=?',(k[1],)).fetchone()
                need(r is not None and r[1]==digests[k] and hashlib.sha256(r[0]).hexdigest()==r[1],'EPISODE_PIN')
                frame=unpack_frame(r[0]);clean,_=m.clean_episode(m._window(frame));patched=patch_cleaned(clean,index[k]);need(clean.Hours.equals(patched.Hours),'TIME_GRID_CHANGED')
                checked['episode_views']+=1;checked['delta_cells']+=len(index[k]);checked['oxygen_cells']+=sum(x[0]==O for x in index[k]);checked['temperature_cells']+=sum(x[0]==T for x in index[k])
    need(checked['oxygen_cells']==2,'OXYGEN_SMOKE_COVERAGE')
    for path,h in files.items():pin(path,h)
    result={'status':'PASS','artifact_type':'P11E_CORRECTION_CORE_PREFLIGHT_V1','aggregate_only':True,'policy_sha256':POLICY_SHA,'private_delta_sha256':DELTA_SHA,'core_sha256':sha(__file__),'temperature_delta_exact_match_records':34426,'selected_unit_delta_records':34428,'synthetic_tests':'PASS','bounded_authentic_checks':dict(checked),'raw_scan':False,'training':False,'limitations':['Bounded authentic episode checks; no training integration, corrected tensor materialization or model performance evaluation.','Selected-cell repair only; no upstream-discarded temperature/saturation recovery.']}
    tmp=out.with_name(out.name+'.'+str(os.getpid())+'.tmp');tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');os.replace(tmp,out);print('UPLOAD: '+str(out),flush=True)

def selftest():
    def expect(fn,tag):
        try:fn()
        except RuntimeError as e:need(str(e)==tag,'TEST_WRONG_ERROR');return
        raise RuntimeError('TEST_EXPECTED_ERROR')
    frame=pd.DataFrame({'Hours':[0.,1.],T:[37.,36.],O:[100.,99.],'Heart Rate':[80.,90.]})
    d=[(O,0.,0,100.,1.),(T,1.,1,36.,None)];p=patch_cleaned(frame,d)
    need(p[O].iloc[0]==1 and pd.isna(p[T].iloc[1]) and frame[O].iloc[0]==100 and p['Heart Rate'].equals(frame['Heart Rate']),'TEST_PATCH')
    expect(lambda:patch_cleaned(frame,[(O,1.,0,100.,1.)]),'TIME_MISMATCH')
    expect(lambda:patch_cleaned(frame,[(O,0.,0,99.,1.)]),'LEGACY_VALUE_MISMATCH')
    expect(lambda:patch_cleaned(frame,[(O,0.,0,100.,1.)]*2),'DUPLICATE_PATCH')
    proxy=CanonicalFrameSource(object(),p);need(proxy.clean_episode(proxy._window(p))[0] is p,'TEST_PROXY');expect(lambda:proxy._window(frame),'PROXY_FRAME_MISMATCH')
    z=torch.tensor([[2.,10.,0.],[9.,2.,0.],[1.,1.,2.]],requires_grad=True);y=torch.arange(3)
    original=(F.cross_entropy(z,y)+F.cross_entropy(z.T,y))/2
    need(torch.equal(same_subject_masked_loss(z,['a','b','c']),original),'TEST_NO_COLLISION_PARITY')
    actual=same_subject_masked_loss(z,['a','a','b']);ref=z.masked_fill(torch.tensor([[False,True,False],[True,False,False],[False,False,False]]),float('-inf'))
    need(torch.equal(actual,(F.cross_entropy(ref,y)+F.cross_entropy(ref.T,y))/2),'TEST_MASK_VALUE');actual.backward();need(z.grad[0,1]==0 and z.grad[1,0]==0 and bool(torch.isfinite(z.grad).all()),'TEST_MASK_GRADIENT')
    expect(lambda:same_subject_masked_loss(z,['a','a','a']),'NO_VALID_NEGATIVES')
    print('P11E_CORE_SYNTHETIC_PASS',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--self-test',action='store_true');parser.add_argument('--repo',type=Path);parser.add_argument('--results',type=Path);parser.add_argument('--scratch',type=Path);args=parser.parse_args()
    try:
        selftest()
        if not args.self_test:
            need(all((args.repo,args.results,args.scratch)),'ARGUMENTS');preflight(args.repo,args.results,args.scratch)
    except Exception as e:
        tag=str(e);print('P11E_CORE_FAILED:'+ (tag if tag.isupper() and tag.replace('_','').isalnum() else type(e).__name__),flush=True);sys.exit(1)
