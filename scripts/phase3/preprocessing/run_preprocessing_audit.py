"""Local aggregate-only diagnostic. No network, model training or tensor reads.
Original episode DBs are read-only. Temporary raw spool is local-only.
Two separate counterfactuals; not a new clinically validated pipeline.
"""
from __future__ import annotations
import argparse, csv, gzip, hashlib, io, json, math, os, re, shutil, sqlite3, sys, tempfile, warnings, zlib
from collections import Counter, defaultdict
from contextlib import ExitStack, redirect_stdout, redirect_stderr, closing
from datetime import timedelta
from fractions import Fraction
from pathlib import Path
import pandas as pd
import numpy as np
from preflight_reference import PINS, sha, bucket, textopen
from p4e1 import availability_extraction as av
from p4e1 import corrected_views as cv
from p4e1.streaming import FIELDS, read_subject
from p4e1.legacy_replay import FIELDS as PROJECT_FIELDS, _Discard
import no_ap_reference as noap

RAW=(('OUTPUTEVENTS','icu/outputevents.csv.gz',5359395,'67734d621addb1a3abf959e96a6e047bfa073a14a512b942a9434c9dfa018df6'),('CHARTEVENTS','icu/chartevents.csv.gz',432997491,'fd0387653084e5b142756b98b74fdddc2e5e7eb0f496aa8bf5af3d4176e71098'),('LABEVENTS','hosp/labevents.csv.gz',158374764,'2cd5e09b7e48c0189828854221f97e2e8568268eda82157c6933bf8e674d08d5'))
TARGET={'Fraction inspired oxygen':'FIO2','Oxygen saturation':'SPO2','Temperature':'TEMPERATURE'}
SCOPES={
 'development_training_population':('repo/p4e1/generated/corrected-availability-v1/episodes-v1/episodes.sqlite3',4908,True),
 'historical_validation':('repo/p4e1/generated/historical-paired-evaluation-v1/episodes-v1/val/episodes.sqlite3',487,True),
 'historical_test_union':('repo/p4e1/generated/historical-paired-evaluation-v1/episodes-v1/test/episodes.sqlite3',1227,True),
 'genuine_no_ap_union':('repo/p4e1/generated/genuine-no-ap-evaluation-v1/episodes-v1/episodes.sqlite3',4040,False),
}
STAGE='setup'
class Stop(Exception): pass

def need(ok,tag):
    if not ok: raise Stop(tag)
def pin(p,h):need(p.is_file() and sha(p)==h,'PIN_MISMATCH')
def stamp(p):s=p.stat();return s.st_size,s.st_mtime_ns
def progress(s): print(s,file=sys.stderr,flush=True)
def unpack(blob):
    special={'none':None,'NA':pd.NA,'NaT':pd.NaT,'nan':float('nan'),'+inf':float('inf'),'-inf':float('-inf')}
    return pd.DataFrame({n:pd.Series([special[x['special']] if isinstance(x,dict) else x for x in v],dtype=d) for n,d,v in json.loads(zlib.decompress(blob))})
def digest(b):return hashlib.sha256(b).hexdigest()
def safe_connect(path):return sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
def stream_table(path,table,subjects,items,spool,chunk_size,cap):
    """Historical spool order/projection, retaining extra raw valueuom for chart/lab."""
    cols=set(pd.read_csv(path,nrows=0).columns)
    required={'subject_id','hadm_id','charttime','storetime','itemid','value','valueuom'}
    if table!='OUTPUTEVENTS':required.add('valuenum')
    if table!='LABEVENTS':required.add('stay_id')
    need(required<=cols,'RAW_HEADER')
    cols=sorted(required|({'stay_id'}&cols));total=kept=size=0
    for chunk in pd.read_csv(path,usecols=cols,dtype=str,keep_default_na=False,na_filter=False,chunksize=chunk_size,encoding='utf-8'):
        total+=len(chunk);f=chunk.loc[chunk.subject_id.isin(subjects)&chunk.itemid.isin(items)].copy();kept+=len(f)
        f['table']=table
        for k in FIELDS:
            if k not in f:f[k]=''
        for sid,part in f.groupby('subject_id',sort=False):
            need(av.identifier(sid),'SUBJECT_FORMAT')
            dest=spool/(sid+'.csv');b=part[list(FIELDS)].to_csv(index=False,header=not dest.exists(),quoting=csv.QUOTE_MINIMAL,lineterminator='\r\n').encode('utf-8')
            size+=len(b);need(size<=cap,'SCRATCH_CAP')
            with dest.open('ab') as fh:fh.write(b)
        if total//25000000 != (total-len(chunk))//25000000:progress(f'{table} rows scanned: {total:,}')
    return {'rows_scanned':total,'selected_rows':kept,'bytes_written':size}

def dict_units(path,ids):
    out={}
    with textopen(path) as f:
        r=csv.DictReader(f);need('itemid' in (r.fieldnames or []),'DICT_SCHEMA')
        unit=next((x for x in ('unitname','valueuom','unit','units') if x in r.fieldnames),None)
        for row in r:
            k=row['itemid']
            if k in ids:
                need(k not in out,'DICT_DUPLICATE');out[k]=bucket(row.get(unit,'')) if unit else 'NO_UNIT_COLUMN'
    return out

def metadata_category(row,table,variable,dicts):
    # Explicit units or unambiguous dictionary units when explicit field absent.
    # Unknown or conflicting units are not silently converted by this diagnostic.
    raw=bucket(row.get('valueuom',''));d=dicts['LABEVENTS' if table=='LABEVENTS' else 'ICU'].get(row['itemid'],'ITEM_NOT_FOUND')
    supported={'FIO2':{'PERCENT','FRACTION'},'SPO2':{'PERCENT','FRACTION'},'TEMPERATURE':{'CELSIUS','FAHRENHEIT'}}[variable]
    if raw in supported:
        if d in supported and raw!=d:return raw,d,'CONFLICT',None
        return raw,d,'EXPLICIT_SUPPORTED',raw
    if raw=='MISSING' and d in supported:return raw,d,'DICTIONARY_SUPPORTED',d
    return raw,d,'UNRESOLVED',None

def canonical_value(value,unit,var,ehr):
    try:x=float(value)
    except (ValueError,TypeError):return None,'NONNUMERIC',False
    if not math.isfinite(x):return None,'NONNUMERIC',False
    converted=(var=='Fraction inspired oxygen' and unit=='PERCENT') or (var=='Oxygen saturation' and unit=='FRACTION') or (var=='Temperature' and unit=='FAHRENHEIT')
    if var=='Fraction inspired oxygen' and unit=='PERCENT':x/=100
    elif var=='Oxygen saturation' and unit=='FRACTION':x*=100
    elif var=='Temperature' and unit=='FAHRENHEIT':x=(x-32)*5/9
    low,vl,vh,high=ehr.MEDMOD_RANGES[var]
    if x<low or x>high:return float('nan'),'MASKED_OUTLIER',converted
    if x<vl or x>vh:return min(max(x,vl),vh),'CLIPPED',converted
    return x,'RETAINED',converted

def value_key(v):
    if pd.isna(v):return ('missing',None)
    if isinstance(v,(int,float,np.integer,np.floating)):return ('number',float(v))
    return ('text',str(v))
def different(a,b):
    if pd.isna(a) and pd.isna(b):return False
    if pd.isna(a) or pd.isna(b):return True
    if isinstance(a,(int,float,np.integer,np.floating)) and isinstance(b,(int,float,np.integer,np.floating)):return not math.isclose(float(a),float(b),rel_tol=0,abs_tol=1e-12)
    return a!=b

def compare(a,b,variables):
    a=a.set_index('Hours')[variables];b=b.set_index('Hours')[variables];idx=a.index.union(b.index);a=a.reindex(idx);b=b.reindex(idx);ao=a.notna();bo=b.notna()
    # numeric comparison exact for effect counts (no clinical tolerance adopted).
    eq=a.eq(b).fillna(False);common=ao&bo
    out={v:{'removed':int((ao[v]&~bo[v]).sum()),'added':int((~ao[v]&bo[v]).sum()),'changed':int((common[v]&~eq[v]).sum())} for v in variables}
    return out

def effective_diff(a,b,variables):
    counts=compare(a,b,variables)
    times={'removed_times':len(set(a.Hours)-set(b.Hours)),'added_times':len(set(b.Hours)-set(a.Hours))}
    return counts,times

def pivot_frame(f,stay,mapping,ehr,subject):
    cols=['Hours',*sorted(ehr.VARIABLES)]
    if not len(f):return pd.DataFrame(columns=cols)
    ts=subject.convert_events_to_timeseries(f,variables=mapping.variable.unique());need(ts.stay_id.eq(int(stay.stay_id)).all() and not ts.charttime.duplicated().any(),'PIVOT_IDENTITY')
    ep=subject.add_hours_elpased_to_events(ts.drop(columns=['stay_id']),stay.intime).set_index('HOURS').sort_index();ep=ep[sorted(ep.columns)]
    raw=pd.read_csv(io.StringIO(ep.to_csv(index_label='Hours')));need(list(raw.columns)==cols,'EPISODE_COLUMNS');return raw

def mapped_frame(rows,stay,mapping,prep):
    if not rows:return pd.DataFrame(columns=['charttime','variable','value','itemid','store','source','row_number'])
    buf=io.StringIO(newline='');w=csv.DictWriter(buf,fieldnames=PROJECT_FIELDS);w.writeheader()
    for table,row,_ in rows:
        q=av.legacy_project(table,row);q['stay_id']=stay.stay_id;w.writerow(q)
    f=pd.read_csv(io.StringIO(buf.getvalue()));need(len(f)==len(rows),'PROJECT_ROWS');f['row_number']=range(len(rows))
    f=f.loc[f.value.notna()].copy()
    if not len(f):return pd.DataFrame(columns=['charttime','variable','value','itemid','store','source','row_number'])
    stamps=[av.timestamp(str(x)) for x in f.charttime];need(all(t is not None for t in stamps),'PROJECT_TIMES');f['charttime']=pd.to_datetime(stamps)
    for k in ('hadm_id','stay_id'):f[k]=f[k].fillna(-1).astype(int)
    need(f.stay_id.eq(int(stay.stay_id)).all() and f.hadm_id.eq(int(stay.hadm_id)).all(),'PROJECT_IDENTITY')
    f['valuenum']=f.valuenum.fillna('').astype(str)
    f=prep.map_itemids_to_variables(f,mapping);need(f.row_number.is_unique,'MAP_ROWS')
    f['store']=[av.timestamp(rows[int(i)][1]['storetime']) for i in f.row_number];f['source']=[rows[int(i)][0] for i in f.row_number]
    return f

def conflict_counts(f):
    result=defaultdict(Counter)
    if not len(f):return result
    for v,n in f.groupby('variable').size().items():result[v]['memberships']+=int(n)
    dup=f.loc[f.duplicated(['charttime','variable'],keep=False)]
    for (_,v),g in dup.groupby(['charttime','variable'],sort=False):
        r=result[v];r['duplicate_groups']+=1;r['duplicate_extra_rows']+=len(g)-1
        exact=Counter((value_key(x.value),x.store,int(x.itemid),x.source) for x in g.itertuples(index=False));r['exact_duplicate_extra_rows']+=sum(n-1 for n in exact.values())
        if len({value_key(x) for x in g.value})<2:continue
        r['conflicting_groups']+=1;r['same_storetime_conflicts' if g.store.nunique()==1 else 'different_storetime_conflicts']+=1
        r['cross_itemid_conflicts']+=int(g.itemid.nunique()>1);r['cross_source_conflicts']+=int(g.source.nunique()>1)
    return result

def duplicate_candidate(f):
    """Only unique latest same source/item; no cross-item or tie adjudication."""
    decisions=defaultdict(Counter)
    if not len(f):return f,decisions
    dup=f.loc[f.duplicated(['charttime','variable'],keep=False)];discard=[]
    for (_,v),g in dup.groupby(['charttime','variable'],sort=False):
        if len({value_key(x) for x in g.value})<2:continue
        c=decisions[v]
        if g.itemid.nunique()!=1 or g.source.nunique()!=1:c['unresolved_cross_source_or_item']+=1;continue
        latest=g.loc[g.store.eq(g.store.max())]
        if len({value_key(x) for x in latest.value})!=1:c['unresolved_equal_latest']+=1;continue
        c['unique_latest_groups']+=1
        # Keep all latest rows with same value; authentic pivot handles ties.
        discard.extend(g.index[~g.index.isin(latest.index)].tolist())
    return f.drop(index=discard),decisions

def upstream_counts(mapped,cleaned):
    out=defaultdict(Counter)
    for v in TARGET:
        q=mapped.loc[mapped.variable.eq(v)];c=out[v];c['mapped_rows']+=len(q)
        if not len(q):continue
        z=cleaned.loc[cleaned.variable.eq(v)].set_index('row_number').value
        q=q.set_index('row_number');c['upstream_discarded_rows']+=len(q)-len(z)
        pre=pd.to_numeric(q.value,errors='coerce');post=pd.to_numeric(z,errors='coerce')
        same=pre.reindex(post.index);c['upstream_numeric_value_changed']+=int((same.notna()&post.notna()&same.ne(post)).sum())
        # Exact historical branch conditions, not just numeric differences.
        if v=='Fraction inspired oxygen':
            vf=q.value.astype(float);is_str=np.array(map(lambda x:type(x)==str,list(q.value)),dtype=np.bool)
            idx=q.valuenum.fillna('').apply(lambda s:'torr' not in s.lower()) & (is_str | (~is_str & (vf>1.0)))
        elif v=='Oxygen saturation':
            idx=pre.le(1)&q.index.isin(z.index)
        else:
            vf=q.value.astype(float);idx=q.valuenum.fillna('').apply(lambda s:'F' in s.lower())|q.mimic_label.apply(lambda s:'F' in s.lower())|(vf>=79)
        c['upstream_conversion_branch_rows']+=int(idx.sum())
    return out

def replay_view(rows,stay,mapping,prep,subject,ehr,dicts,reference):
    # Actual legacy frame path, with identity sidecar for diagnostics.
    mapped=mapped_frame(rows,stay,mapping,prep)
    with redirect_stdout(_Discard()),redirect_stderr(_Discard()):
        cleaned=prep.clean_events(mapped) if len(mapped) else mapped.copy()
    raw=pivot_frame(cleaned,stay,mapping,ehr,subject)
    # Exact frame and dtype parity required before interpreting diagnostics.
    try:pd.testing.assert_frame_equal(raw,reference,check_exact=True)
    except AssertionError:raise Stop('HISTORICAL_EPISODE_REPLAY_MISMATCH') from None
    base,audit=ehr.clean_episode(raw)
    result=defaultdict(Counter);result['totals'].update({'views':1,'eligible_memberships':len(rows),'mapped_memberships':len(mapped),'upstream_clean_memberships':len(cleaned),'episode_rows':len(raw),'observed_cells':int(base[ehr.VARIABLES].notna().to_numpy().sum()),'empty_views':int(not base[ehr.VARIABLES].notna().to_numpy().any())})
    for name,cs in [('raw_parsed_conflicts',conflict_counts(mapped)),('upstream_clean_conflicts',conflict_counts(cleaned)),('upstream_units',upstream_counts(mapped,cleaned)),('p1r_selected_cells',audit)]:
        for v,c in cs.items():result[name+'|'+v].update(c)
    # Candidate A: duplicate sensitivity, independently of units.
    dup,ds=duplicate_candidate(cleaned)
    for v,c in ds.items():result['duplicate_candidate_selection|'+v].update(c)
    if len(dup)!=len(cleaned):alt,_=ehr.clean_episode(pivot_frame(dup,stay,mapping,ehr,subject))
    else:alt=base
    dif,times=effective_diff(base,alt,ehr.VARIABLES)
    result['duplicate_candidate_time_effect'].update(times)
    result['duplicate_candidate_time_effect']['views_with_any_change']+=int(any(times.values()) or any(any(x.values()) for x in dif.values()))
    for v,c in dif.items():result['duplicate_candidate_cell_effect|'+v].update(c);result['duplicate_candidate_cell_effect|'+v]['views_affected']+=int(any(c.values()))
    # Candidate B: same historical selected row; explicit canonical units only;
    # no second heuristic conversion, same P1R bounds. No upstream discarded-row
    # recovery and no reselection after units. This isolates selected-cell effect.
    unit_alt=base.copy(deep=True);unique_meta=[]
    for table,row,ordinal in rows:
        v=mapping_lookup.get(row['itemid'])
        if v not in TARGET:continue
        r,d,cat,u=metadata_category(row,table,TARGET[v],dicts)
        key='unit_membership|'+v+'|'+table
        result[key].update({'rows':1,'raw_'+r:1,'dictionary_'+d:1,'resolution_'+cat:1})
        unique_meta.append((ordinal,key,r,d,cat))
    if len(cleaned):
        winners=cleaned.sort_values(['charttime','variable','value'],axis=0).drop_duplicates(['charttime','variable'],keep='last')
        # Hours computed with the exact historical function; map by position to
        # original sorted pivot time to preserve float roundtrip semantics.
        times_sorted=sorted(cleaned.charttime.unique());need(len(times_sorted)==len(base),'TIME_LINEAGE')
        positions={pd.Timestamp(t):i for i,t in enumerate(times_sorted)}
        for w in winners.loc[winners.variable.isin(TARGET)].itertuples(index=False):
            v=w.variable;table,row,_=rows[int(w.row_number)];r,d,cat,u=metadata_category(row,table,TARGET[v],dicts);c=result['unit_selected_diagnostic|'+v]
            c['selected_cells']+=1;c['resolution_'+cat]+=1
            if u is None:continue
            x,disp,conv=canonical_value(row['value'],u,v,ehr);c['candidate_'+disp]+=1;c['candidate_conversion']+=int(conv)
            if x is None:continue
            i=positions[pd.Timestamp(w.charttime)];unit_alt.at[i,v]=x
    dif,times=effective_diff(base,unit_alt,ehr.VARIABLES)
    for v,c in dif.items():
        if v in TARGET:result['unit_candidate_cell_effect|'+v].update(c);result['unit_candidate_cell_effect|'+v]['views_affected']+=int(any(c.values()))
    result['unit_candidate_totals']['views_with_any_change']+=int(any(any(x.values()) for x in dif.values()))
    return result,unique_meta

def integration_selftest(prep,subject,ehr):
    from datetime import datetime
    global mapping_lookup
    old=mapping_lookup
    mapping=pd.DataFrame({'itemid':list(range(1,len(ehr.VARIABLES)+1)), 'variable':ehr.VARIABLES, 'mimic_label':ehr.VARIABLES})
    mapping_lookup={str(i):v for i,v in zip(mapping.itemid,mapping.variable)}
    inv={v:k for k,v in mapping_lookup.items()}
    stay=av.Stay('1','2','3',datetime(2020,1,1),datetime(2020,1,1,4))
    def row(v,val,record,unit,chart='2020-01-01 01:00:00'):
        return {'subject_id':'1','hadm_id':'2','stay_id':'3','itemid':inv[v],'charttime':chart,'storetime':record,'value':str(val),'valuenum':str(val),'valueuom':unit}
    seq=[('CHARTEVENTS',row('Temperature',104,'2020-01-01 02:00:00','deg F')),('CHARTEVENTS',row('Temperature',98.6,'2020-01-01T03:00:00','deg F')),('CHARTEVENTS',row('Oxygen saturation',0.98,'2020-01-01 02:00:00','fraction')),('CHARTEVENTS',row('Fraction inspired oxygen',40,'2020-01-01 02:00:00','%')),('CHARTEVENTS',row('Heart Rate',90,'2020-01-01 02:00:00',''))]
    ad={('1','2'):('3',)};ds={'ICU':{},'LABEVENTS':{}}
    try:
        ref=cv.build_corrected_views(seq,stay,ad,mapping)['ehr_at_48h'].raw
        got,meta=replay_view([(t,r,i) for i,(t,r) in enumerate(seq)],stay,mapping,prep,subject,ehr,ds,ref)
        assert got['duplicate_candidate_cell_effect|Temperature']['changed']==1
        assert got['upstream_units|Temperature']['upstream_conversion_branch_rows']==2
        assert got['unit_selected_diagnostic|Temperature']['candidate_conversion']==1
        assert got['unit_membership|Temperature|CHARTEVENTS']['rows']==2
        assert len(meta)==4
        empty=cv._frame([],stay,stay.cutoff,mapping).raw
        got,_=replay_view([],stay,mapping,prep,subject,ehr,ds,empty);assert got['totals']['empty_views']==1
        # Make sure parity check actually rejects altered episode payloads.
        bad=ref.copy();bad.loc[0,'Heart Rate']=200.
        try:replay_view([(t,r,i) for i,(t,r) in enumerate(seq)],stay,mapping,prep,subject,ehr,ds,bad)
        except Stop as e:assert str(e)=='HISTORICAL_EPISODE_REPLAY_MISMATCH'
        else:raise AssertionError('parity did not reject alteration')
    finally:mapping_lookup=old

mapping_lookup={}

def setup_sources(a):
    roots={'repo':a.repo,'extractor':a.extractor,'ehr':a.ehr_root};paths={k:roots[k.split('/',1)[0]]/k.split('/',1)[1] for k in PINS}
    for k,h in PINS.items():pin(paths[k],h)
    util=a.extractor/'mimic3benchmark/util.py';pin(util,'825ecad2aab06ce1e5c74eae19d7827ec1012e63a98dcd0e5090d1832a0fcb79')
    sys.path.insert(0,str(a.repo));sys.path.insert(0,str(a.extractor))
    # p4e1 package is already imported from this bundle; no local source mutation.
    from mimic3benchmark import preprocessing as prep,subject
    from p1r import ehr
    from mimic3benchmark import util as upstream_util
    for mod,path in [(upstream_util,util),(prep,paths['extractor/mimic3benchmark/preprocessing.py']),(subject,paths['extractor/mimic3benchmark/subject.py']),(ehr,paths['repo/p1r/ehr.py'])]:need(Path(mod.__file__).resolve()==path.resolve(),'SOURCE_IMPORT')
    mapping=prep.read_itemid_to_variable_map(paths['extractor/mimic3benchmark/resources/itemid_to_variable_map.csv']);need(len(mapping)==114 and mapping.itemid.is_unique and set(mapping.variable)==set(ehr.VARIABLES),'MAP_INVENTORY')
    global mapping_lookup;mapping_lookup={str(int(i)):v for i,v in zip(mapping.itemid,mapping.variable)}
    return paths,prep,subject,ehr,mapping

def check_package():
    root=Path(__file__).resolve().parent
    for n,h in json.loads((root/'reference_hashes.json').read_text()).items():pin(root/n,h)

def selftest():
    from datetime import datetime
    from types import SimpleNamespace
    v='Temperature';ehr=SimpleNamespace(MEDMOD_RANGES={v:(14.2,26.,45.,47.)})
    assert canonical_value('98.6','FAHRENHEIT',v,ehr)[0]==37
    assert canonical_value('50','CELSIUS',v,ehr)[1]=='MASKED_OUTLIER'
    assert canonical_value('20','CELSIUS',v,ehr)[1]=='CLIPPED'
    row={'valueuom':'deg F','itemid':'1'};ds={'ICU':{'1':'CELSIUS'},'LABEVENTS':{}}
    assert metadata_category(row,'CHARTEVENTS','TEMPERATURE',ds)[2]=='CONFLICT'
    assert metadata_category({'valueuom':'','itemid':'1'},'CHARTEVENTS','TEMPERATURE',ds)[3]=='CELSIUS'
    f=pd.DataFrame({'charttime':[datetime(2020,1,1)]*2,'variable':[v]*2,'value':[40.,37.],'itemid':[1,1],'source':['CHARTEVENTS']*2,'store':[datetime(2020,1,1,1),datetime(2020,1,1,2)]})
    alt,c=duplicate_candidate(f);assert len(alt)==1 and alt.value.iloc[0]==37 and c[v]['unique_latest_groups']==1
    f.loc[0,'store']=f.loc[1,'store'];alt,c=duplicate_candidate(f);assert len(alt)==2 and c[v]['unresolved_equal_latest']==1
    f.loc[0,'itemid']=2;alt,c=duplicate_candidate(f);assert len(alt)==2 and c[v]['unresolved_cross_source_or_item']==1
    a=pd.DataFrame({'Hours':[1.,2.],v:[37.,float('nan')]});b=pd.DataFrame({'Hours':[1.,3.],v:[38.,36.]});d,t=effective_diff(a,b,[v]);assert d[v]=={'removed':0,'added':1,'changed':1} and t=={'removed_times':1,'added_times':1}
    s=noap.EHRStay('1','2','3',datetime(2020,1,1));q={'subject_id':'1','hadm_id':'2','stay_id':'3','itemid':'4','charttime':'2020-01-01 01:00:00','storetime':'2020-01-01T02:00:00','value':'10'}
    assert noap.classifier(av)(q,'CHARTEVENTS',s,{('1','2'):('3',)},frozenset({'4'})).at_48h
    q['storetime']='2020-01-03 00:00:01';assert not noap.classifier(av)(q,'CHARTEVENTS',s,{('1','2'):('3',)},frozenset({'4'})).at_48h
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);spool=root/'spool';spool.mkdir();path=root/'events.csv.gz'
        with gzip.open(path,'wt',encoding='utf-8',newline='') as f:
            cols=['subject_id','hadm_id','stay_id','charttime','storetime','itemid','value','valuenum','valueuom']
            w=csv.DictWriter(f,fieldnames=cols);w.writeheader()
            w.writerow(dict(zip(cols,['1','2','3','2020-01-01 01:00:00','2020-01-01 02:00:00','4','98.6','98.6','deg F'])))
            w.writerow(dict(zip(cols,['9','8','7','2020-01-01 01:00:00','2020-01-01 02:00:00','4','20','20','deg C'])))
        z=stream_table(path,'CHARTEVENTS',{'1'},{'4'},spool,1,10000);rr=list(read_subject(spool/'1.csv'))
        assert z['rows_scanned']==2 and z['selected_rows']==1 and rr[0][1]['valueuom']=='deg F'
        assert len(list(spool.iterdir()))==1
    print('SYNTHETIC_CHECKS_PASS')

def main(a):
    global STAGE
    check_package();out=a.output.resolve();scratch=a.scratch.resolve();need(not out.exists(),'OUTPUT_EXISTS');need(not any(out.is_relative_to(q.resolve()) or scratch.is_relative_to(q.resolve()) for q in [a.repo,a.extractor,a.ehr_root,a.raw_root]),'OUTPUT_SCOPE');need(not out.is_relative_to(scratch),'OUTPUT_SCRATCH_SCOPE');need(10000<=a.chunk_size<=1000000 and 1<=a.max_staging_gib<=20,'RESOURCE_LIMIT')
    scratch.mkdir(parents=True,exist_ok=True);cap=a.max_staging_gib*(1<<30);need(shutil.disk_usage(scratch).free>=cap+(2<<30),'FREE_SPACE')
    STAGE='pins';paths,prep,subject,ehr,mapping=setup_sources(a);rawstamps={}
    STAGE='synthetic_integration';integration_selftest(prep,subject,ehr);progress('Authenticated-source synthetic integration passed')
    STAGE='raw_pins'
    for t,rel,n,h in RAW:progress('Verifying raw hash: '+t);pin(a.raw_root/rel,h);rawstamps[rel]=stamp(a.raw_root/rel)
    dp={'ICU':a.raw_root/'icu/d_items.csv.gz','LABEVENTS':a.raw_root/'hosp/d_labitems.csv.gz'};dh={'ICU':'7f223a9570da9c02bd12f281b398cb4951d5a560a51836540f357bc247366b7f','LABEVENTS':'b7afdda77b637a7afe4f2ddfcce19e6c6becad41da397e95631cc1d416de548f'}
    for k,p in dp.items():pin(p,dh[k])
    ids={k for k,v in mapping_lookup.items() if v in TARGET};dicts={k:dict_units(p,ids) for k,p in dp.items()}
    STAGE='inventory';stays=pd.read_csv(paths['ehr/all_stays.csv'],usecols=['subject_id','hadm_id','stay_id','intime'],dtype=str,keep_default_na=False);need(stays.stay_id.is_unique,'STAY_INVENTORY');index=stays.set_index('stay_id');admissions=noap.admissions_index(stays);groups=defaultdict(list);allids=set();scope_counts={};tables={};results=defaultdict(lambda:defaultdict(Counter));unique=defaultdict(Counter)
    with ExitStack() as stack:
        for scope,(key,n,paired) in SCOPES.items():
            c=stack.enter_context(closing(safe_connect(paths[key])));tables[scope]=c
            cols='stay_id,subject_id'+(',cxr_elapsed_num,cxr_elapsed_den' if paired else '')
            rr=c.execute('SELECT '+cols+' FROM episodes').fetchall();need(len(rr)==n,'EPISODE_INVENTORY');scope_counts[scope]=len(rr)
            for r in rr:
                sid,sub=r[:2];need(sid not in allids and sid in index.index,'STAY_OVERLAP_OR_MISSING');allids.add(sid);m=index.loc[sid];need(m.subject_id==sub and admissions[(sub,m.hadm_id)]==(sid,),'INVENTORY_IDENTITY');t=av.timestamp(m.intime);need(t is not None,'INTIME')
                if paired:
                    elapsed=Fraction(int(r[2]),int(r[3]));need(0<=elapsed<=172800,'ANCHOR_WINDOW');s=av.Stay(sub,m.hadm_id,sid,t,t+timedelta(microseconds=int(elapsed*1000000)))
                else:s=noap.EHRStay(sub,m.hadm_id,sid,t)
                groups[sub].append((scope,s,paired))
        del index,stays
        items=frozenset(mapping_lookup);scan={};used=0;classify48=noap.classifier(av);total=0
        with tempfile.TemporaryDirectory(prefix='P11B_PRIVATE_',dir=scratch) as tmp:
            spool=Path(tmp)
            for table,rel,n,h in RAW:
                STAGE='scan_'+table;progress('Scanning '+table);q=stream_table(a.raw_root/rel,table,set(groups),items,spool,a.chunk_size,cap-used);need(q['rows_scanned']==n and stamp(a.raw_root/rel)==rawstamps[rel],'RAW_INVENTORY');used+=q['bytes_written'];scan[table]=q;progress('Scan complete '+table)
            STAGE='episode_replay';progress('Replaying authenticated episodes and diagnostics')
            for i,(sub,members) in enumerate(sorted(groups.items()),1):
                p=spool/(sub+'.csv');local=list(read_subject(p)) if p.is_file() else [];unique_seen=set()
                for scope,s,paired in members:
                    eligible={'final':[]};
                    if paired:eligible['cxr']=[]
                    reasons=results[scope]['eligibility_reasons']
                    for ordinal,(table,row) in enumerate(local):
                        d=av.classify(row,table,s,admissions,items) if paired else classify48(row,table,s,admissions,items);reasons[d.reason]+=1
                        if d.at_48h:eligible['final'].append((table,row,ordinal));reasons['recovered_lab_final']+=int(d.recovered_lab_stay)
                        if paired and d.at_cxr:eligible['cxr'].append((table,row,ordinal));reasons['recovered_lab_cxr']+=int(d.recovered_lab_stay)
                    sql='SELECT ehr48,ehr48_sha'+(',ehrcxr,ehrcxr_sha' if paired else '')+' FROM episodes WHERE stay_id=?'
                    # genuine no-AP uses ehr48_sha as well.
                    row=tables[scope].execute(sql,(s.stay_id,)).fetchone();need(row is not None,'EPISODE_MISSING')
                    for name,rs in eligible.items():
                        blob,h=row[:2] if name=='final' else row[2:];need(digest(blob)==h,'EPISODE_BLOB_PIN');ref=unpack(blob)
                        counts,meta=replay_view(rs,s,mapping,prep,subject,ehr,dicts,ref)
                        for k,v in counts.items():results[scope][name+'|'+k].update(v)
                        for ordinal,key,r,d,cat in meta:
                            # Scope-specific unique raw eligible rows, not summed across views.
                            seen=(scope,ordinal)
                            if seen in unique_seen:continue
                            unique_seen.add(seen);unique[scope+'|'+key].update({'rows':1,'raw_'+r:1,'dictionary_'+d:1,'resolution_'+cat:1})
                        del ref
                    total+=1
                if i%100==0:progress(f'Replayed subjects {i:,}/{len(groups):,}; stays {total:,}')
                if p.exists():p.unlink()
        need(total==sum(scope_counts.values()),'REPLAY_COUNT')
    STAGE='final_pins'
    check_package();pin(a.extractor/'mimic3benchmark/util.py','825ecad2aab06ce1e5c74eae19d7827ec1012e63a98dcd0e5090d1832a0fcb79')
    for k,h in PINS.items():pin(paths[k],h)
    for t,rel,n,h in RAW:need(stamp(a.raw_root/rel)==rawstamps[rel],'RAW_CHANGED');pin(a.raw_root/rel,h)
    for k,p in dp.items():pin(p,dh[k])
    report={'schema':'P11B_RAW_REPLAY_DIAGNOSTIC_V1','status':'COMPLETE','aggregate_only':True,'exact_raw_episode_parity':True,'population_stays':scope_counts,'total_stays':total,'raw_scan':scan,'source_hashes_verified':True,'runner_sha256':sha(Path(__file__)),'raw_hashes_verified':True,'raw_source_sha256_by_table':{t:h for t,rel,n,h in RAW},'pandas_version':pd.__version__,'numpy_version':np.__version__,'by_scope':{s:{k:dict(v) for k,v in x.items()} for s,x in results.items()},'unique_raw_unit_observations_by_scope':{k:dict(v) for k,v in unique.items()},'limitations':['All four historical episode stores including sensitivity union populations; not a new confirmatory evaluation. Development scope is historical training population, not nine fit roles.','Raw parsed conflict counts use authentic projected nonnull mapped values before upstream cleaning; missing projected rows reported in total counts.','Duplicate candidate is unique latest eligible recording time only for same source/item. Ties and cross-source/item conflicts remain unchanged, not adjudicated.','Unit diagnostic changes only existing selected cells with recognized explicit or dictionary-supported units and canonical range checks. Unresolved/contradictory metadata retains legacy; discarded upstream rows are not recovered; duplicate winners unchanged.','Separate diagnostics, not a combined corrected pipeline. Counts are view-specific except unique eligible raw-unit metadata counts. Upstream conversion branch counts and P1R selected-cell conversions are distinct denominators.','Effective cleaned episode cell differences, not fitted tensor or prediction differences. No outcome-driven rule selection or model execution.','Unit lexical buckets provisional; no claim of clinically validated conversion policy.']}
    STAGE='export';out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f:json.dump(report,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
    print('UPLOAD THIS FILE: '+str(out))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true')
    for n in ('repo','extractor','ehr-root','raw-root','scratch','output'):p.add_argument('--'+n,type=Path)
    p.add_argument('--chunk-size',type=int,default=250000);p.add_argument('--max-staging-gib',type=int,default=12);a=p.parse_args()
    try:
        warnings.filterwarnings('ignore');selftest() if a.self_test else main(a)
    except Exception as e:
        # No traceback, raw values, timestamps, identifiers or exception text.
        print('STOPPED',STAGE,type(e).__name__,str(e) if isinstance(e,Stop) else '',file=sys.stderr);sys.exit(1)
