#!/usr/bin/env python3
"""P4E4B.1 episode-only generator, derived from authenticated V3 audit.
Separate explicit authorization required. Local private SQLite output, no tensors,
training, inference, calibration, or historical holdout episode access.
Never upload the database or staging files. Only stdout aggregate is exportable.
"""
from __future__ import annotations
import argparse,collections,datetime,hashlib,importlib.util,io,json,os,shutil,sys,tempfile,warnings
from pathlib import Path
from contextlib import redirect_stdout,redirect_stderr
import pandas as pd
import re
import csv,traceback,sqlite3,zlib,math
from contextlib import closing
from fractions import Fraction
from dataclasses import dataclass

# Exact rational metadata time; raw R2 EHR timestamps use a microsecond grid.
# This is a representation fix, not a change to eligibility or source pins.


DRAFT_PINS={'R2_PENDING.json': 'd509c1e4068c246520fd173f925b135afa70717ed93f0625c50f70a68e38a604', 'README.md': 'a0364d3faac1561b0381093be72beb13bd27e66bf8167dbb55c309bf7a581d69', 'p4e1/__init__.py': 'bd16f644bad000a85fd05ce87d1aa1b024006c994c5e19290020673495d56352', 'p4e1/availability_extraction.py': '7871a3ac49aca83106ccde0a4cc5eb98bc0ee5b3d1a167fe7a2cd956696f508e', 'p4e1/corrected_views.py': 'c592595687d54ba361d322367daa61f621f6b9c425d4c9aca4e3e9739d2b485d', 'p4e1/legacy_replay.py': 'd1dbcd89d4dcd46df6fce823f9643fce01dea53392736e97cae737adacb528e3', 'p4e1/streaming.py': 'd38655fe27b1314baf91514b8096ba7f8629075fe7915035b4c4d98bd23d32b4', 'tests/test_corrected_views.py': 'c7f9252fe696cff8142a1a1d385c718884e7bde466e692e547f8167972480e3e', 'tests/test_legacy_replay.py': '8adcdedd3865251847855e5231ae75d15161ccb3eddcf5763873538ec95f494b', 'tests/test_p4e_availability_draft.py': 'eaaeb261e42018764eb8487bca0e4bde83f7c69ee91bddb49cc650ffa1d1ca86', 'verify_and_test.py': '967656c0a4ab37fbb8cee693de3e59e89087c46c2e03f6cd94e6c47b936984e5'}
B_SHA='26c16574af78ab0aee871f07a617ddc799662f36c9116a1e6c0bfe6796119de5'
C_SHA='09213d1523d4e47741d57895e58aac2432e7478914aaba7f47b33aa966f85cb5'
STAT_SHA='9d8e7d86620ca982e91662a9929e045e38fd9b121198223dc0e9156bf38fee5f'
MANIFEST_SHA='13c8ea04c32d6c5f585ddc7004a55ead1f654de91d4328877b16b06c377375cd'
STAYS_SHA='7bac3e1e179c9c596610725b92322e4b1eddbf4af60e4ee8c39d49acc4088dab'
CHAIN='6944830210d12ede384adb279545b274074cb25821195950100ea652cf102751'
RAW=(('OUTPUTEVENTS','icu/outputevents.csv.gz',5359395,'67734d621addb1a3abf959e96a6e047bfa073a14a512b942a9434c9dfa018df6'),('CHARTEVENTS','icu/chartevents.csv.gz',432997491,'fd0387653084e5b142756b98b74fdddc2e5e7eb0f496aa8bf5af3d4176e71098'),('LABEVENTS','hosp/labevents.csv.gz',158374764,'2cd5e09b7e48c0189828854221f97e2e8568268eda82157c6933bf8e674d08d5'))
STAGE='setup'
V3_SHA='3de7974e6cece456674cc5b6f44821f5581139101db67f08840abb86a8db944d'
AUDIT_SHA='fdc6749ea59773888a140a2cc4f0d6d41ab8e9f5e8f175eb2bdda748b8123f63'
CP_SHA='35ce0a21432c662d75bc78a07e4b9bee18700ece5b60d5b7d59a2f3b0e29c5d2'
V2_SHA='99b84cf4d32aa1de9741d897684d0d841a52b8580ebbf5de20915320e84fa8f2'
COMPARISON_RULE='P1R sort_values Hours then groupby Hours sort=True last nonmissing per variable; compare effective cleaned cells, separately count collapsed observed cells'

def need(ok):
    if not ok:raise RuntimeError('audit invariant failed')

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()

def stamp(p):
    s=p.stat();return s.st_size,s.st_mtime_ns

def module(name,p):
    spec = importlib.util.spec_from_file_location(name, p)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {name}")
    m = importlib.util.module_from_spec(spec)
    sentinel = object()
    previous = sys.modules.get(name, sentinel)
    sys.modules[name] = m
    try:
        spec.loader.exec_module(m)
    except BaseException:
        if previous is sentinel:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
        raise
    return m

def readjson(p):return json.loads(p.read_text(encoding='utf-8-sig'))

def verify(p,h):need(p.is_file() and sha(p)==h)

@dataclass(frozen=True, order=True)
class ExactTime:
    second: datetime.datetime
    fraction: Fraction

    @classmethod
    def from_datetime(cls,t):
        if t.tzinfo is not None:raise ValueError('timezone not permitted')
        return cls(t.replace(microsecond=0),Fraction(t.microsecond,1000000))

    def grid_bound(self):
        # For all R2-accepted raw times x (integer microseconds), x <= self
        # iff x <= floor(self to microseconds). Never round up. Retain self
        # independently for all metadata comparisons and exact source ordering.
        return self.second.replace(microsecond=int(self.fraction*1000000))

    def difference_seconds(self,other):
        d=self.second-other.second
        return Fraction(d.days*86400+d.seconds)+self.fraction-other.fraction

class MetadataGateError(RuntimeError):
    pass

def metadata_need(ok,reason):
    if not ok:raise MetadataGateError(reason)

def exact_decimal_cxr(date,time):
    if not isinstance(date,str) or not re.fullmatch(r'[0-9]{8}',date):raise ValueError('invalid date format')
    if not isinstance(time,str) or not re.fullmatch(r'[0-9]{1,6}(?:\.[0-9]{1,64})?',time):raise ValueError('invalid time format')
    whole,_,frac=time.partition('.');whole=whole.zfill(6)
    day=datetime.datetime.strptime(date,'%Y%m%d')
    second=day.replace(hour=int(whole[:2]),minute=int(whole[2:4]),second=int(whole[4:]))
    return ExactTime(second,Fraction(int(frac),10**len(frac)) if frac else Fraction(0))

def exact_iso(text):
    if not isinstance(text,str) or not re.fullmatch(r'[0-9]{4}-[0-9]{2}-[0-9]{2}[ T][0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,64})?',text):raise ValueError('invalid manifest time')
    return exact_decimal_cxr(text[:10].replace('-',''),text[11:].replace(':',''))

def exact_anchors(train,metadata,parse=exact_decimal_cxr):
    """Selected DICOM identity is the manifest JPG stem; never reselect images.
    Use exact rational comparisons for all AP timestamps, including >6 digits.
    """
    fields=['dicom_id','subject_id','study_id','ViewPosition','StudyDate','StudyTime']
    metadata_need(set(fields)<=set(metadata.columns),'missing_metadata_columns')
    ap=metadata.loc[metadata.ViewPosition.eq('AP')].copy()
    metadata_need(not metadata.dicom_id.duplicated().any(),'duplicate_dicom_identity')
    groups={s:f for s,f in ap.groupby('subject_id',sort=False)}
    selected=metadata.set_index('dicom_id',drop=False)
    ap_times={};counts=collections.Counter();digit_counts=collections.Counter();selected_digits=collections.Counter()
    def precision(x):return len(x.partition('.')[2])
    def parse_checked(date,time):
        try:return parse(date,time)
        except (ValueError,TypeError,OverflowError):raise MetadataGateError('invalid_AP_timestamp_format_or_clock') from None
    for sid,g in groups.items():
        times=[]
        for r in g.itertuples(index=False):
            t=parse_checked(r.StudyDate,r.StudyTime);times.append(t);digit_counts[str(precision(r.StudyTime))]+=1
            counts['AP_rows_parsed']+=1;counts['AP_submicrosecond_nonzero']+=int(t.fraction*1000000!=int(t.fraction*1000000))
        ap_times[sid]=times
    out={};max_offset=Fraction(0)
    for r in train.itertuples(index=False):
        p=Path(str(r.cxr_path));dicom=p.stem
        metadata_need(dicom in selected.index,'selected_dicom_missing')
        m=selected.loc[dicom]
        metadata_need(m.subject_id==r.subject_id and m.ViewPosition=='AP','selected_subject_or_view_mismatch')
        if hasattr(r,'study_id') and str(r.study_id):metadata_need(str(r.study_id)==m.study_id,'manifest_study_mismatch')
        for part in p.parts:
            if part.startswith('s') and part[1:].isdigit():metadata_need(part[1:]==m.study_id,'path_study_mismatch')
        if hasattr(r,'dicom_id') and str(r.dicom_id):metadata_need(str(r.dicom_id)==dicom,'manifest_dicom_mismatch')
        t=parse_checked(m.StudyDate,m.StudyTime);start=exact_iso(r.icu_intime);end=ExactTime(start.second+datetime.timedelta(hours=48),start.fraction)
        original=exact_iso(r.cxr_datetime)
        metadata_need(start<=t<=end,'selected_outside_exact_window')
        metadata_need(original==t or original==ExactTime(t.second,Fraction(0)),'manifest_timestamp_mismatch')
        candidates=[x for x in ap_times[r.subject_id] if start<=x<=end]
        metadata_need(bool(candidates) and t==max(candidates),'latest_exact_AP_mismatch')
        counts['selected_exactly_bound']+=1;counts['fractional_acquisition']+=int(t.fraction!=0)
        counts['selected_submicrosecond_nonzero']+=int(t.fraction*1000000!=int(t.fraction*1000000))
        counts['latest_AP_ties']+=int(sum(x==t for x in candidates)>1);selected_digits[str(precision(m.StudyTime))]+=1
        max_offset=max(max_offset,abs(t.difference_seconds(original)));out[r.stay_id]=t
    metadata_need(len(out)==len(train),'stay_binding_count_mismatch')
    return out,{**counts,'maximum_manifest_time_offset_seconds':float(max_offset),'AP_fraction_digit_counts':dict(digit_counts),'selected_fraction_digit_counts':dict(selected_digits),'exact_decimal_metadata_comparisons':True,'EHR_cutoff_grid_equivalence':'For R2 accepted raw timestamps x on the integer-microsecond grid, x <= exact cutoff iff x <= floor(exact cutoff to grid). Exact metadata time retained; no round-up.'}

def metadata_rows(path,subjects):
    cols=['dicom_id','subject_id','study_id','ViewPosition','StudyDate','StudyTime'];parts=[]
    for chunk in pd.read_csv(path,usecols=cols,dtype=str,keep_default_na=False,na_filter=False,chunksize=250000):
        part=chunk.loc[chunk.subject_id.isin(subjects)]
        if len(part):parts.append(part.copy())
    need(bool(parts));return pd.concat(parts,ignore_index=True)

def population(repo,root):
    manifest=repo/'p1r/artifacts/cache/trcg_manifest.csv';allstays=root/'all_stays.csv'
    verify(manifest,MANIFEST_SHA);verify(allstays,STAYS_SHA)
    m=pd.read_csv(manifest,dtype=str,keep_default_na=False)
    need(len(m)==6622 and m.stay_id.is_unique and m.subject_id.nunique()==5937 and m.groupby('subject_id').split.nunique().max()==1)
    train=m.loc[m.split.eq('train')].copy();need((len(train),train.subject_id.nunique(),int(train.label.astype(int).sum()))==(4908,4406,736))
    subjects=set(train.subject_id)
    cols=['subject_id','hadm_id','stay_id','intime','outtime','mortality_inhospital']
    s=pd.read_csv(allstays,dtype=str,keep_default_na=False,usecols=cols);s=s.loc[s.subject_id.isin(subjects)].copy()
    need(s.stay_id.is_unique and not s[['subject_id','hadm_id','stay_id']].eq('').any().any())
    index=s.set_index('stay_id');admissions={k:tuple(f.stay_id) for k,f in s.groupby(['subject_id','hadm_id'],sort=False)}
    for r in train.itertuples(index=False):
        t=index.loc[r.stay_id];need(t.subject_id==r.subject_id and pd.Timestamp(t.intime)==pd.Timestamp(r.icu_intime) and int(t.mortality_inhospital)==int(r.label) and admissions[(r.subject_id,t.hadm_id)]==(r.stay_id,))
    return train,subjects,s,index,admissions,manifest,allstays

def inventory(train,root):
    paths={};chain=hashlib.sha256()
    for sid,rows in train.groupby('subject_id',sort=True):
        need(sid.isascii() and sid.isdigit());ds=[d for d in (root/'train'/sid,root/sid) if (d/'events.csv').is_file() and (d/'stays.csv').is_file()];need(len(ds)==1);paths[sid]=ds[0]
        for n in ('events.csv','stays.csv'):chain.update(bytes.fromhex(sha(ds[0]/n)))
        for r in rows.sort_values('stay_id').itertuples(index=False):chain.update(bytes.fromhex(sha(Path(r.ehr_path).resolve(strict=True))))
    need(chain.hexdigest()==CHAIN);return paths

def self_test(draft):
    for n,h in DRAFT_PINS.items():verify(draft/n,h)
    sys.path.insert(0,str(draft))
    from p4e1.availability_extraction import Stay,classify,timestamp
    from fractions import Fraction
    def check_bad(fn):
        try:fn()
        except (ValueError,RuntimeError,KeyError):return
        raise AssertionError('gate did not stop')
    m=pd.DataFrame([dict(dicom_id='x',subject_id='1',study_id='9',ViewPosition='AP',StudyDate='20200101',StudyTime='120000.2500000001'),dict(dicom_id='y',subject_id='1',study_id='8',ViewPosition='AP',StudyDate='20200101',StudyTime='110000')])
    t=pd.DataFrame([dict(stay_id='2',subject_id='1',cxr_path='s9/x.jpg',icu_intime='2020-01-01 00:00:00',cxr_datetime='2020-01-01 12:00:00')])
    a,c=exact_anchors(t,m);need(a['2'].fraction==Fraction(2500000001,10000000000) and a['2'].grid_bound().microsecond==250000 and c['selected_exactly_bound']==1 and c['selected_submicrosecond_nonzero']==1)
    for bad in (m.assign(subject_id='3'),pd.concat([m,m.iloc[:1]]),m.assign(ViewPosition='PA'),m.assign(StudyTime=['100000','130000'])):
        check_bad(lambda:exact_anchors(t,bad))
    # Exact ordering within one microsecond; flooring cannot decide latest AP.
    check_bad(lambda:exact_anchors(t,m.assign(StudyTime=['120000.2500000001','120000.2500000002'])))
    _,c=exact_anchors(t,m.assign(StudyTime=['120000.2500000002','120000.2500000001']));need(c['latest_AP_ties']==0)
    # A selected image infinitesimally AFTER hour 48 must be rejected.
    late=m.assign(StudyDate=['20200103','20200101'],StudyTime=['000000.0000000001','110000']);check_bad(lambda:exact_anchors(t.assign(cxr_datetime='2020-01-03 00:00:00'),late))
    boundary=late.assign(StudyTime=['000000.0000000000','110000']);_,c=exact_anchors(t.assign(cxr_datetime='2020-01-03 00:00:00'),boundary);need(c['selected_exactly_bound']==1)
    # Exact manifest fractional equality (not silently rounded).
    exact_anchors(t.assign(cxr_datetime='2020-01-01 12:00:00.2500000001'),m)
    check_bad(lambda:exact_anchors(t.assign(cxr_datetime='2020-01-01 12:00:00.2500000002'),m))
    # Prove grid equivalence on nearby accepted raw timestamps, including
    # second/day rollover, equality, and sub-nanosecond fractions.
    for date,tm in [('20200101','120000.1234569999999999'),('20200101','120000.123456'),('20200101','235959.999999999999'),('20200102','000000.0000000000001')]:
        anchor=exact_decimal_cxr(date,tm);floor=anchor.grid_bound()
        for j in range(-3,4):
            x=floor+datetime.timedelta(microseconds=j)
            need((ExactTime.from_datetime(x)<=anchor)==(x<=floor))
    # Actual unchanged R2 classifier uses the proven bound for storetime.
    anchor=exact_decimal_cxr('20200101','120000.1234569999999999')
    stay=Stay('1','2','3',datetime.datetime(2020,1,1),anchor.grid_bound())
    base={'subject_id':'1','hadm_id':'2','stay_id':'3','itemid':'4','charttime':'2020-01-01 11:00:00','value':'80'}
    admissions={('1','2'):('3',)}
    for raw,expected in [('2020-01-01 12:00:00.123456',True),('2020-01-01 12:00:00.123457',False)]:
        d=classify(dict(base,storetime=raw),'CHARTEVENTS',stay,admissions,frozenset({'4'}));need(d.at_48h and d.at_cxr==expected)
    need(timestamp('2020-01-01 12:00:00.1234567') is None)
    for date,tm in [('20200230','120000'),('20200101','240000'),('20200101','126000'),('20200101','120060'),('20200101','1e5'),('20200101','120000.'),('20200101','120000.'+'1'*65)]:check_bad(lambda:exact_decimal_cxr(date,tm))
    print('P4E4A_V2_METADATA_SELF_TEST: PASS (exact decimal ordering, bounds, identity, unchanged R2 classifier)')


def effective_cells(frame, variables):
    # Match authentic p1r.ehr.build_stay, BEFORE float32 conversion and normalization.
    # Do not change the episode, fitting data, or stable/unstable sort convention.
    need(set(['Hours',*variables])<=set(frame.columns))
    f=frame[['Hours',*variables]]
    need(pd.api.types.is_numeric_dtype(f.Hours) or f.empty)
    need(f.Hours.notna().all() and f.Hours.between(0,48,inclusive='both').all())
    if f.Hours.is_unique:return f
    rows=[]
    for t,g in f.sort_values('Hours').groupby('Hours',sort=True):
        row={'Hours':float(t)}
        for v in variables:
            obs=g[v].dropna();row[v]=obs.iloc[-1] if len(obs) else float('nan')
        rows.append(row)
    return pd.DataFrame(rows,columns=['Hours',*variables])

def compare_effective(reference,corrected,variables,unique_compare):
    a=effective_cells(reference,variables);b=effective_cells(corrected,variables)
    # Corrected R2 pivot is still required to have unique time coordinates.
    need(corrected.Hours.is_unique)
    result=unique_compare(a,b)
    raw_a=int(reference[variables].notna().to_numpy().sum());raw_b=int(corrected[variables].notna().to_numpy().sum())
    eff_a=int(a[variables].notna().to_numpy().sum());eff_b=int(b[variables].notna().to_numpy().sum())
    need(eff_a==result['removed_cells']+result['changed_common_cells']+result['unchanged_common_cells'])
    need(eff_b==result['added_cells']+result['changed_common_cells']+result['unchanged_common_cells'])
    audit={'reference_observed_cells_before_grouping':raw_a,'reference_effective_observed_cells':eff_a,'reference_collapsed_observed_cells':raw_a-eff_a,'reference_rows_before_grouping':len(reference),'reference_effective_times':len(a),'reference_duplicate_rows':len(reference)-len(a),'reference_stays_with_duplicate_times':int(len(reference)!=len(a)),'corrected_observed_cells_before_grouping':raw_b,'corrected_effective_observed_cells':eff_b,'corrected_effective_times':len(b)}
    need(raw_a>=eff_a and raw_b==eff_b)
    return result,audit

def comparison_self_test(draft):
    # Test with authentic P1R and unchanged R2 comparator if source locations are provided.
    from p1r.ehr import VARIABLES,build_stay,fit_preprocessor
    from p4e1.corrected_views import compare_cleaned
    import numpy as np
    def frame(rows):return pd.DataFrame([{'Hours':h,**{v:float('nan') for v in VARIABLES},**d} for h,d in rows],columns=['Hours',*VARIABLES])
    heart='Heart Rate';temp='Temperature';cat='Glascow coma scale eye opening'
    a=frame([(10,{heart:80}),(10,{temp:37,cat:'4 Spontaneously'}),(10,{heart:85}),(12,{heart:90})])
    b=frame([(10,{heart:85,temp:37,cat:'4 Spontaneously'}),(13,{heart:90})])
    r,d=compare_effective(a,b,VARIABLES,compare_cleaned)
    need(r=={'removed_cells':1,'added_cells':1,'changed_common_cells':0,'unchanged_common_cells':3,'removed_times':1,'added_times':1})
    need(d['reference_duplicate_rows']==2 and d['reference_collapsed_observed_cells']==1)
    c=b.copy();c.loc[0,heart]=86;r,_=compare_effective(a,c,VARIABLES,compare_cleaned);need(r['changed_common_cells']==1)
    # Empty views and non-overlap must conserve observed counts.
    empty=frame([]);r,_=compare_effective(a,empty,VARIABLES,compare_cleaned);need(r['removed_cells']==4 and r['added_cells']==0)
    r,_=compare_effective(empty,b,VARIABLES,compare_cleaned);need(r['added_cells']==4 and r['removed_cells']==0)
    r,_=compare_effective(empty,empty,VARIABLES,compare_cleaned);need(not any(r.values()))
    try:compare_effective(b,a,VARIABLES,compare_cleaned)
    except RuntimeError:pass
    else:raise AssertionError('corrected duplicate gate failed')
    # Compare grouping with authentic model builder on a longer unsorted tie-heavy frame.
    rng=np.random.default_rng(17);rows=[]
    for i in range(100):rows.append((float(rng.integers(0,8)),{heart:float(rng.integers(50,100))} if i%3 else {temp:37.0}))
    raw=frame(rows);eff=effective_cells(raw,VARIABLES)
    manifest=pd.DataFrame({'stay_id':[1],'split':['train'],'ehr_path':['raw']})
    fitted=fit_preprocessor(manifest,episode_loader=lambda _:raw)
    row=pd.Series(dict(stay_id=1,subject_id=1,label=0,cxr_hour=12,cxr_age=36,cxr_path='synthetic',ehr_path='raw'))
    x=build_stay(row,fitted,episode_loader=lambda _:raw);y=build_stay(row,fitted,episode_loader=lambda _:eff)
    for key in ('times','values','categories','mask','delta'):need(np.array_equal(x[key],y[key]))
    # Unique reference comparison is unchanged.
    need(compare_effective(b,c,VARIABLES,compare_cleaned)[0]==compare_cleaned(b,c))
    print('P4E4A_V3_COMPARISON_SELF_TEST: PASS (duplicates, empty views, conservation, authentic tensor parity)')


# JSON scalar encoding preserves exact binary floating point through Python's
# round-trip repr, strings, and column dtype. Missing entries are explicit null.
# No pickle, no lossy CSV re-inference or double-cleaning.
def pack_frame(frame):
    columns=[]
    for name in frame.columns:
        s=frame[name];values=[]
        for x in s.tolist():
            if x is None:values.append({'special':'none'});continue
            if x is pd.NA:values.append({'special':'NA'});continue
            if x is pd.NaT:values.append({'special':'NaT'});continue
            if hasattr(x,'item'):x=x.item()
            need(type(x) in (str,int,float,bool))
            if type(x) is float and not math.isfinite(x):
                values.append({'special':'nan' if math.isnan(x) else '+inf' if x>0 else '-inf'});continue
            values.append(x)
        columns.append([name,str(s.dtype),values])
    return zlib.compress(json.dumps(columns,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf-8'),6)

def unpack_frame(blob):
    special={'none':None,'NA':pd.NA,'NaT':pd.NaT,'nan':float('nan'),'+inf':float('inf'),'-inf':float('-inf')}
    return pd.DataFrame({name:pd.Series([special[x['special']] if isinstance(x,dict) else x for x in values],dtype=dtype) for name,dtype,values in json.loads(zlib.decompress(blob))})

def checked_payload(view):
    from p1r.ehr import clean_episode
    blob=pack_frame(view.raw);restored=unpack_frame(blob)
    pd.testing.assert_frame_equal(view.raw,restored,check_exact=True)
    cleaned,audit=clean_episode(restored)
    pd.testing.assert_frame_equal(view.cleaned,cleaned,check_exact=True)
    need(audit==view.audit['cleaning'])
    return blob

SCHEMA="""CREATE TABLE episodes (stay_id TEXT PRIMARY KEY, subject_id TEXT NOT NULL,
 label INTEGER NOT NULL CHECK(label IN (0,1)), cxr_elapsed_num TEXT NOT NULL,
 cxr_elapsed_den TEXT NOT NULL, anchor_valid INTEGER NOT NULL CHECK(anchor_valid IN (0,1)),
 ehr48 BLOB NOT NULL, ehrcxr BLOB NOT NULL, ehr48_sha TEXT NOT NULL, ehrcxr_sha TEXT NOT NULL)"""

def insert_episode(conn,stay_id,subject_id,label,elapsed,views):
    need(not views['audit']['training_blocked_empty_48h'])
    p=checked_payload(views['ehr_at_48h']);q=checked_payload(views['ehr_at_cxr'])
    conn.execute('INSERT INTO episodes VALUES (?,?,?,?,?,?,?,?,?,?)',(stay_id,subject_id,int(label),str(elapsed.numerator),str(elapsed.denominator),int(views['audit']['anchor_valid_candidate']),p,q,hashlib.sha256(p).hexdigest(),hashlib.sha256(q).hexdigest()))

def storage_self_test():
    from p1r.ehr import VARIABLES,clean_episode,fit_preprocessor,build_stay
    from p4e1.corrected_views import View
    import torch
    cols=['Hours',*sorted(VARIABLES)]
    raw=pd.DataFrame([{**{k:float('nan') for k in cols},'Hours':1.2345678901234567,'Heart Rate':80.12345678901234,'Glascow coma scale eye opening':'4 Spontaneously'}, {**{k:float('nan') for k in cols},'Hours':2.,'Heart Rate':100.} ],columns=cols)
    def mk(frame):
        cleaned,audit=clean_episode(frame);return View(frame,cleaned,{'cleaning':audit})
    empty=raw.iloc[:0].copy();all_missing=raw.iloc[[0]].copy().reset_index(drop=True);all_missing.loc[:,VARIABLES]=float('nan')
    no_rows=pd.DataFrame(columns=cols)
    mixed=raw.copy();mixed['Glascow coma scale eye opening']=pd.Series(['4 Spontaneously',None],dtype=object)
    inf=raw.copy();inf.loc[0,'Heart Rate']=float('inf')
    for frame in (raw,empty,all_missing,no_rows,mixed,inf):checked_payload(mk(frame))
    special=pd.DataFrame({'x':pd.Series([None,pd.NA,float('nan'),float('inf'),float('-inf'),'NaN',0,False],dtype=object)})
    pd.testing.assert_frame_equal(special,unpack_frame(pack_frame(special)),check_exact=True)
    for anchor,valid in ((empty,0),(raw,1),(all_missing,0)):
        views={'ehr_at_48h':mk(raw),'ehr_at_cxr':mk(anchor),'audit':{'training_blocked_empty_48h':False,'anchor_valid_candidate':bool(valid)}}
        with closing(sqlite3.connect(':memory:')) as c:
            c.execute(SCHEMA);insert_episode(c,'1','2',0,Fraction(1234567890123,10**12),views)
            row=c.execute('SELECT * FROM episodes').fetchone();need(row[5]==valid and row[3:5]==('1234567890123','1000000000000'));need(hashlib.sha256(row[6]).hexdigest()==row[8]);need(hashlib.sha256(row[7]).hexdigest()==row[9]);pd.testing.assert_frame_equal(unpack_frame(row[7]),anchor,check_exact=True)
            try:insert_episode(c,'1','2',0,Fraction(1),views)
            except sqlite3.IntegrityError:pass
            else:raise RuntimeError('duplicate stay accepted')
    # Fit and tensor checks using the restored raw frame, not twice-cleaned data.
    m=pd.DataFrame({'stay_id':[1],'split':['train'],'ehr_path':['x']})
    original=lambda _:raw;restored=lambda _:unpack_frame(pack_frame(raw))
    fit=fit_preprocessor(m,episode_loader=original);need(fit==fit_preprocessor(m,episode_loader=restored))
    r=pd.Series(dict(stay_id=1,subject_id=2,label=0,cxr_hour=12,cxr_age=36,cxr_path='synthetic',ehr_path='x'))
    a=build_stay(r,fit,episode_loader=original);b=build_stay(r,fit,episode_loader=restored)
    for k in ('times','normalized_time','values','categories','mask','delta'):need(torch.equal(a[k],b[k]))
    print('P4E4B1_EPISODE_STORAGE_SELF_TEST: PASS',flush=True)

def main():
    global STAGE
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--self-test',action='store_true');p.add_argument('--metadata-preflight',action='store_true');p.add_argument('--comparison-preflight',action='store_true');p.add_argument('--execute',action='store_true')
    for k in ('repo','extractor','subjects-root','raw-root','draft','task4-source','stored-replay-source','raw-replay-result','cxr-metadata','metadata-sha256','metadata-result','scratch-root','comparison-result','v2-source'):p.add_argument('--'+k)
    p.add_argument('--approve-metadata-audit',action='store_true');p.add_argument('--approve-stored-event-diagnostic',action='store_true');p.add_argument('--approve-raw-corrected-audit',action='store_true');p.add_argument('--approve-local-temporary-clinical-staging',action='store_true')
    p.add_argument('--v3-source');p.add_argument('--audit-result');p.add_argument('--approve-persistent-episode-generation',action='store_true');p.add_argument('--chunk-size',type=int,default=250000);p.add_argument('--max-staging-gib',type=int,default=20)
    a=p.parse_args();need(sum([a.self_test,a.metadata_preflight,a.comparison_preflight,a.execute])==1)
    draft=Path(a.draft).resolve(strict=True)
    if a.self_test:
        self_test(draft)
        repo=Path(a.repo).resolve(strict=True);ext=Path(a.extractor).resolve(strict=True)
        # Only authentic source modules are used in the extra test.
        verify(repo/'p1r/ehr.py','f2cbfdfdba4874deefee71863db008f55b2f207d6663434de18bdb4886b218af')
        sys.path[:0]=[str(draft),str(ext),str(repo)]
        comparison_self_test(draft);storage_self_test();return
    need(a.execute and a.approve_metadata_audit and a.approve_persistent_episode_generation)
    v3=Path(a.v3_source).resolve(strict=True);verify(v3,V3_SHA)
    audited=Path(a.audit_result).resolve(strict=True);verify(audited,AUDIT_SHA);expected=readjson(audited)
    need(expected['status']=='AUDIT_COMPLETE' and expected['source_sha256']==V3_SHA and not expected['training_blocked_empty_48h'] and expected['no_persistent_corrected_episodes_tensors_or_model_execution'])
    need(pd.__version__==expected['pandas_version'])
    if a.comparison_preflight:need(a.approve_stored_event_diagnostic)
    v2=Path(a.v2_source).resolve(strict=True);verify(v2,V2_SHA)
    source_hash=sha(Path(__file__).resolve())
    if a.execute:need(a.approve_raw_corrected_audit and a.approve_local_temporary_clinical_staging)
    repo,ext,root,stats,bsource,cresult,meta=[Path(getattr(a,k)).resolve(strict=True) for k in ('repo','extractor','subjects_root','task4_source','stored_replay_source','raw_replay_result','cxr_metadata')]
    need(len(a.metadata_sha256 or '')==64);verify(meta,a.metadata_sha256)
    for n,h in DRAFT_PINS.items():verify(draft/n,h)
    r2=readjson(draft/'R2_PENDING.json');need(r2['status']=='PENDING' and not r2['executable'] and not any(r2['authorization'].values()))
    verify(stats,STAT_SHA);verify(bsource,B_SHA);verify(cresult,C_SHA)
    c=readjson(cresult);need(c['status']=='AUDIT_COMPLETE' and c['exact_modes']==['with_validation'] and c['cleaned_window_comparison']['with_validation']=={'exact':4908} and c['local_input_digest_chain']==CHAIN and not c['failures'])
    sys.path[:0]=[str(draft),str(ext),str(repo)];sys.dont_write_bytecode=True
    b=module('_p4e3b',bsource);old=module('_pinned_stats',stats)
    pins={ext/'mimic3benchmark'/k:h for k,h in b.PINS.items()};pins.update({repo/'p1r/ehr.py':b.EHR_SHA,stats:STAT_SHA,bsource:B_SHA,cresult:C_SHA,meta:a.metadata_sha256});pins.update({draft/n:h for n,h in DRAFT_PINS.items()});pins[v2]=V2_SHA
    for path,h in pins.items():verify(path,h)
    old.verify_protected(repo)
    from p4e1.corrected_views import build_corrected_views,compare_cleaned
    from p4e1.availability_extraction import Stay,timestamp
    from p4e1.streaming import stream_table,read_subject
    from mimic3benchmark.preprocessing import read_itemid_to_variable_map
    from p1r.ehr import clean_episode,_window,VARIABLES
    STAGE='population';train,subjects,stays,index,admissions,manifest,allstays=population(repo,root);pins.update({manifest:MANIFEST_SHA,allstays:STAYS_SHA})
    STAGE='metadata';anchors,meta_audit=exact_anchors(train,metadata_rows(meta,subjects));verify(meta,a.metadata_sha256)
    pre={'artifact_type':'TRCG_P4E4A_METADATA_PREFLIGHT_V2','status':'PASS','aggregate_only':True,'source_sha256':V2_SHA,'policy_sha256':DRAFT_PINS['R2_PENDING.json'],'metadata_sha256':a.metadata_sha256,'manifest_sha256':MANIFEST_SHA,'all_stays_sha256':STAYS_SHA,'raw_replay_result_sha256':C_SHA,'population_stays':4908,'population_subjects':4406,'training_population_only':True,'metadata_audit':meta_audit,'no_raw_ehr_scan_or_model_execution':True,'limitations':['Present-day CXR metadata hash; not historical image-availability proof. Metadata table scanned, only historical training subject rows retained.']}
    if a.metadata_preflight:
        old.verify_protected(repo);print(json.dumps(pre,indent=2,sort_keys=True,allow_nan=False));return
    mp=Path(a.metadata_result).resolve(strict=True);need(readjson(mp)==pre);pins[mp]=sha(mp)
    # Existing V2 metadata result is kept intact. V3 must reproduce it exactly.
    if a.comparison_preflight:
        STAGE='comparison_preflight';paths=inventory(train,root)
        mapping=read_itemid_to_variable_map(ext/'mimic3benchmark/resources/itemid_to_variable_map.csv');need(len(mapping)==114 and set(mapping.variable)==set(VARIABLES));items={str(int(x)) for x in mapping.itemid}
        checks=collections.Counter();dups={k:collections.Counter() for k in ('ehr_at_48h','ehr_at_cxr')}
        for i,(sid,rows) in enumerate(train.groupby('subject_id',sort=True),1):
            local=[]
            if i<=200:
                with (paths[sid]/'events.csv').open(newline='',encoding='utf-8-sig') as f:
                    for row in csv.DictReader(f):
                        if row['itemid'] in items:row['storetime']=row['charttime'];local.append(('CHARTEVENTS',row))
            for r in rows.sort_values('stay_id').itertuples(index=False):
                reference=clean_episode(_window(pd.read_csv(Path(r.ehr_path).resolve(strict=True))))[0]
                t=index.loc[r.stay_id];start=timestamp(str(t.intime));need(start is not None);stay=Stay(r.subject_id,t.hadm_id,r.stay_id,start,anchors[r.stay_id].grid_bound())
                hour=(stay.cxr_time-stay.intime).total_seconds()/3600.;refs={'ehr_at_48h':reference,'ehr_at_cxr':reference.loc[reference.Hours<=hour]}
                for name,f in refs.items():
                    ef=effective_cells(f,VARIABLES);result,acc=compare_effective(f,ef,VARIABLES,compare_cleaned)
                    need(not any(result[k] for k in ('removed_cells','added_cells','changed_common_cells','removed_times','added_times')))
                    dups[name].update(acc)
                checks['reference_stays']+=1
                if i<=200:
                    for events in (local,local[::2]):
                        STAGE='proxy_reconstruction'
                        with redirect_stdout(b.Sink()),redirect_stderr(b.Sink()):views=build_corrected_views(events,stay,admissions,mapping)
                        checks['proxy_stays_reconstructed']+=1
                        for name in refs:
                            STAGE='proxy_comparison';compare_effective(refs[name],views[name].cleaned,VARIABLES,compare_cleaned);checks['proxy_view_comparisons']+=1
            if i%500==0:print(f'P4E4A_V3_PREFLIGHT subjects={i}/4406',file=sys.stderr,flush=True)
        need(checks=={'reference_stays':4908,'proxy_stays_reconstructed':444,'proxy_view_comparisons':888})
        need(dups['ehr_at_48h']['reference_duplicate_rows']==192 and dups['ehr_at_48h']['reference_stays_with_duplicate_times']==40 and dups['ehr_at_cxr']['reference_duplicate_rows']==138 and dups['ehr_at_cxr']['reference_stays_with_duplicate_times']==33)
        inventory(train,root)
        for path,h in pins.items():verify(path,h)
        old.verify_protected(repo)
        print(json.dumps({'artifact_type':'TRCG_P4E4A_COMPARISON_PREFLIGHT_V3','status':'PASS','aggregate_only':True,'source_sha256':source_hash,'metadata_preflight_sha256':pins[mp],'policy_sha256':pre['policy_sha256'],'local_input_digest_chain':CHAIN,'comparison_rule':COMPARISON_RULE,'checks':checks,'reference_grouping_audit':dups,'training_population_only':True,'no_raw_scan_or_training_or_cache_writes':True,'limitations':['Proxy recording timestamps are invented, software tests only. Reference comparison is before normalization; CXR prefix is not the original fitted anchor representation.']},indent=2,sort_keys=True,allow_nan=False));return
    STAGE='comparison_gate';cp=Path(a.comparison_result).resolve(strict=True);gate=readjson(cp)
    need(gate['artifact_type']=='TRCG_P4E4A_COMPARISON_PREFLIGHT_V3' and gate['status']=='PASS' and gate['source_sha256']==V3_SHA and gate['metadata_preflight_sha256']==pins[mp] and gate['policy_sha256']==pre['policy_sha256'] and gate['local_input_digest_chain']==CHAIN and gate['comparison_rule']==COMPARISON_RULE and gate['checks']=={'reference_stays':4908,'proxy_stays_reconstructed':444,'proxy_view_comparisons':888} and gate['training_population_only'] and gate['no_raw_scan_or_training_or_cache_writes'])
    verify(cp,CP_SHA);pins[cp]=sha(cp);pins[v3]=V3_SHA;pins[audited]=AUDIT_SHA
    STAGE='raw_preflight';raw=Path(a.raw_root).resolve(strict=True);scratch=Path(a.scratch_root).resolve(strict=True)
    need(scratch.is_dir() and not any(scratch==q or scratch.is_relative_to(q) or q.is_relative_to(scratch) for q in (repo,ext,root,raw,draft,meta.parent)))
    need(not any(scratch.iterdir()) and 10000<=a.chunk_size<=1000000 and 1<=a.max_staging_gib<=100)
    cap=a.max_staging_gib*(1<<30);need(shutil.disk_usage(scratch).free>=cap+(1<<30))
    paths=inventory(train,root);mapping=read_itemid_to_variable_map(ext/'mimic3benchmark/resources/itemid_to_variable_map.csv');need(len(mapping)==114 and set(mapping.variable)==set(VARIABLES));items={str(int(x)) for x in mapping.itemid}
    dest=repo/'p4e1'/'generated'/'corrected-availability-v1'/'episodes-v1'
    need(not dest.exists() and not dest.is_symlink() and not dest.resolve().is_relative_to(scratch))
    need(dest.resolve().is_relative_to(repo))
    for q in (dest.parent,dest.parent.parent,dest.parent.parent.parent):need(not q.is_symlink())
    dest.parent.mkdir(parents=True,exist_ok=True)
    stamps={};scan={};used=0
    for table,rel,n,h in RAW:verify(raw/rel,h);stamps[rel]=stamp(raw/rel)
    counts={k:collections.Counter() for k in ('ehr_at_48h','ehr_at_cxr')};grouping={k:collections.Counter() for k in counts};comparisons={k:collections.Counter() for k in counts};reasons=collections.Counter();recovered=collections.Counter();clean_audits={k:collections.defaultdict(collections.Counter) for k in counts};changed_stays={k:collections.Counter() for k in counts};chain=hashlib.sha256();processed=0
    def canon(f):
        cols=['subject_id','hadm_id','stay_id','intime','outtime'];f=f[cols].copy()
        for k in cols[:3]:f[k]=f[k].astype(str)
        for k in cols[3:]:f[k]=pd.to_datetime(f[k])
        return f.sort_values('stay_id').reset_index(drop=True)
    groups=dict(tuple(stays.groupby('subject_id',sort=False)))
    with tempfile.TemporaryDirectory(prefix='P4E4B_LOCAL_ONLY_',dir=dest.parent) as private:
        stage=Path(private);db=stage/'episodes.sqlite3'
        with closing(sqlite3.connect(db)) as conn:
            conn.execute(SCHEMA)
            with tempfile.TemporaryDirectory(prefix='P4E4A_LOCAL_ONLY_',dir=scratch) as temp:
                spool=Path(temp)
                for table,rel,n,h in RAW:
                    STAGE='scan_'+table;print('P4E4A_SCAN_START '+table,file=sys.stderr,flush=True)
                    q=stream_table(raw/rel,table,subjects,items,spool,a.chunk_size,cap-used);used+=q['bytes_written'];need(q['rows_scanned']==n and stamp(raw/rel)==stamps[rel]);scan[table]={**q,'raw_sha256':h};print('P4E4A_SCAN_DONE '+table,file=sys.stderr,flush=True)
                STAGE='corrected_reconstruction'
                for i,(sid,rows) in enumerate(train.groupby('subject_id',sort=True),1):
                    d=paths[sid];chain.update(bytes.fromhex(sha(d/'events.csv')));sb,sh=b.read_bound(d/'stays.csv');chain.update(bytes.fromhex(sh));need(canon(pd.read_csv(io.BytesIO(sb))).equals(canon(groups[sid])))
                    local=list(read_subject(spool/(sid+'.csv'))) if (spool/(sid+'.csv')).is_file() else []
                    for r in rows.sort_values('stay_id').itertuples(index=False):
                        t=index.loc[r.stay_id];start=timestamp(str(t.intime));need(start is not None);stay=Stay(r.subject_id,t.hadm_id,r.stay_id,start,anchors[r.stay_id].grid_bound())
                        payload,h=b.read_bound(Path(r.ehr_path).resolve(strict=True));chain.update(bytes.fromhex(h));reference=clean_episode(_window(pd.read_csv(io.BytesIO(payload))))[0]
                        # R2 raw timestamps are microsecond-grid values. The grid bound is
                        # equivalent to the exact source cutoff for those timestamps.
                        # Reference remains a charttime prefix, not a fitted representation.
                        hour=(stay.cxr_time-stay.intime).total_seconds()/3600.;references={'ehr_at_48h':reference,'ehr_at_cxr':reference.loc[reference.Hours<=hour]}
                        STAGE='corrected_view_build'
                        with redirect_stdout(b.Sink()),redirect_stderr(b.Sink()):v=build_corrected_views(local,stay,admissions,mapping)
                        reasons.update(v['audit']['reasons']);recovered.update(v['audit']['recovered_lab'])
                        for name in counts:
                            view=v[name];ad=view.audit;counts[name].update({k:int(val) for k,val in ad.items() if k!='cleaning'});counts[name]['stays']+=1
                            for var,info in ad['cleaning'].items():clean_audits[name][var].update(info)
                            STAGE='effective_comparison_'+name
                            result,acc=compare_effective(references[name],view.cleaned,VARIABLES,compare_cleaned);comparisons[name].update(result);grouping[name].update(acc)
                            for k,val in result.items():changed_stays[name][k]+=int(val>0)
                            need(ad['observed_cells']==acc['corrected_effective_observed_cells'])
                        STAGE='episode_storage'
                        insert_episode(conn,r.stay_id,r.subject_id,r.label,anchors[r.stay_id].difference_seconds(ExactTime.from_datetime(start)),v)
                        processed+=1
                    if i%200==0:print(f'P4E4A_PROGRESS subjects={i}/4406',file=sys.stderr,flush=True)
                need(processed==4908 and chain.hexdigest()==CHAIN)
            STAGE='final_verification'
            need(not any(scratch.iterdir()));need(all(v['stays']==4908 for v in counts.values()))
            need(counts['ehr_at_cxr']['eligible_rows']<=counts['ehr_at_48h']['eligible_rows'])
            for name in counts:
                for k,val in gate['reference_grouping_audit'][name].items():
                    if k.startswith('reference_'):need(grouping[name][k]==val)
            for path,h in pins.items():verify(path,h)
            for table,rel,n,h in RAW:need(stamp(raw/rel)==stamps[rel]);verify(raw/rel,h)
            old.verify_protected(repo)
            out={'artifact_type':'TRCG_P4E4A_CORRECTED_EXTRACTION_AUDIT_V3','status':'AUDIT_COMPLETE','aggregate_only':True,'source_sha256':source_hash,'v2_source_sha256':V2_SHA,'comparison_preflight_sha256':pins[cp],'comparison_rule':COMPARISON_RULE,'comparison_grouping_audit':grouping,'metadata_preflight_sha256':pins[mp],'metadata_sha256':a.metadata_sha256,'policy_sha256':pre['policy_sha256'],'raw_replay_result_sha256':C_SHA,'manifest_sha256':MANIFEST_SHA,'all_stays_sha256':STAYS_SHA,'local_input_digest_chain':CHAIN,'population_stays':4908,'population_subjects':4406,'population_deaths':736,'training_population_only':True,'historical_holdout_episodes_not_read':True,'metadata_audit':meta_audit,'table_scan':scan,'candidate_stay_association_reason_counts':reasons,'recovered_lab_counts':recovered,'view_counts':counts,'cleaned_cell_comparisons':comparisons,'stays_with_comparison_change':changed_stays,'cleaning_counts_by_variable':clean_audits,'training_blocked_empty_48h':bool(counts['ehr_at_48h']['zero_observed_cells']),'original_p5_protected_pins_verified':True,'temporary_staging_cleaned':True,'no_persistent_corrected_episodes_tensors_or_model_execution':True,'pandas_version':pd.__version__,'limitations':['Strict storetime is an operational proxy; CXR acquisition is not verified PACS availability.','Reason counts are per candidate-stay association, not distinct raw events. Scan retains only the 114 mapped item IDs for training subjects.','Cell comparison is at unique Hours/channel after the original P1R last-nonmissing grouping; raw observed counts and collapsed duplicates reported separately. No change to extraction, fitting rows or original files.','Cell differences combine association, timestamp, duplicate-selection and per-view parsing effects; they do not isolate dtype effects.','CXR comparison uses a cleaned charttime prefix at exact acquisition, not original fitted tensors. No model performance or corrected training inputs persisted.','No empty view is dropped; final training remains blocked if any final view lacks observed cells.','Exact rational CXR timestamps determine image selection and window checks. For accepted R2 raw EHR times, the floor-to-microsecond eligibility bound is mathematically equivalent; no rounding up or metadata truncation is used.']}
            STAGE='audit_reconciliation'
            need({**out,'source_sha256':V3_SHA}==expected)
            conn.commit()
            need(conn.execute('SELECT COUNT(*),COUNT(DISTINCT subject_id),SUM(label),SUM(1-anchor_valid) FROM episodes').fetchone()==(4908,4406,736,71))
            need(conn.execute('PRAGMA integrity_check').fetchone()==('ok',))
            conn.close()
            db_hash=sha(db)
            report={'artifact_type':'TRCG_P4E4B1_EPISODES_V1','status':'EPISODES_COMPLETE','aggregate_only':True,'source_sha256':source_hash,'v3_source_sha256':V3_SHA,'audit_sha256':AUDIT_SHA,'comparison_preflight_sha256':CP_SHA,'policy_sha256':expected['policy_sha256'],'database_sha256':db_hash,'database_bytes':db.stat().st_size,'audit_exact_reproduction':True,'population_stays':4908,'population_subjects':4406,'population_deaths':736,'view_count':9816,'valid_anchor_count':4837,'invalid_anchor_count':71,'empty_48h_count':0,'raw_episode_roundtrip_verified':9816,'original_p5_protected_pins_verified':True,'historical_holdout_episodes_not_read':True,'no_tensors_training_inference_calibration_or_evaluation':True,'local_only_database':True,'limitations':['Raw per-view P1R inputs persisted locally, not normalized tensors. Empty CXR views retained with anchor_valid=0; representation and training integration not yet authorized. Strict availability is a proxy.']}
            (stage/'completion.json').write_text(json.dumps(report,indent=2,sort_keys=True),encoding='utf-8')
            need(not dest.exists());os.rename(stage,dest)
    print(json.dumps(report,indent=2,sort_keys=True,allow_nan=False))

if __name__=='__main__':
    try:warnings.filterwarnings('ignore');main()
    except MetadataGateError as exc:print(f'P4E4A_STOPPED stage={STAGE} metadata_gate={exc}; no aggregate published',file=sys.stderr);sys.exit(1)
    except Exception as exc:
        safe={'corrected_views.py','availability_extraction.py','streaming.py','ehr.py','subject.py','preprocessing.py',Path(__file__).name}
        frames=[{'file':Path(f.filename).name,'function':f.name,'line':f.lineno} for f in traceback.extract_tb(exc.__traceback__) if Path(f.filename).name in safe]
        print('P4E4B1_STOPPED '+json.dumps({'stage':STAGE,'exception':type(exc).__name__,'frames':frames[-8:]})+'; no aggregate published',file=sys.stderr);sys.exit(1)
