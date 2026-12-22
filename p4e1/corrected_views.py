"""R2 extraction core. No clinical CLI or execution authorization.
Exact source datetimes determine eligibility before CSV coercion/cleaning/pivot.
Inputs are caller-authenticated; outputs contain local-only clinical data in memory.
"""
from collections import Counter
from contextlib import redirect_stdout, redirect_stderr
from dataclasses import dataclass
from datetime import datetime
from io import StringIO
import csv
import re
import pandas as pd
from .availability_extraction import Stay, classify, legacy_project, identifier, timestamp, TABLES
from .legacy_replay import FIELDS, _Discard


def exact_cxr_time(date, time):
    """Parse literal DICOM DA/TM, allowing lost leading zeroes from CSV text.
    Reject malformed times, invalid dates and >6 fractional digits. Caller must
    verify unique image identity, AP projection, subject/study and source hash.
    """
    if not isinstance(date,str) or not re.fullmatch(r'[0-9]{8}',date):
        raise ValueError('invalid CXR date')
    if not isinstance(time,str) or not re.fullmatch(r'[0-9]{1,6}(?:\.[0-9]{1,6})?',time):
        raise ValueError('invalid CXR time')
    whole,sep,frac=time.partition('.')
    return datetime.strptime(date+whole.zfill(6),'%Y%m%d%H%M%S').replace(microsecond=int(frac.ljust(6,'0') or '0'))


@dataclass
class View:
    raw: pd.DataFrame
    cleaned: pd.DataFrame
    audit: dict


def _frame(rows, stay, cutoff, mapping):
    from mimic3benchmark.preprocessing import map_itemids_to_variables, clean_events
    from mimic3benchmark.subject import convert_events_to_timeseries, add_hours_elpased_to_events
    from p1r.ehr import VARIABLES, clean_episode
    columns=['Hours',*sorted(VARIABLES)]
    if set(mapping.variable)!=set(VARIABLES) or mapping.itemid.isna().any() or not mapping.itemid.is_unique:
        raise ValueError('invalid mapping')
    audit={'eligible_rows':len(rows),'projected_nonnull_rows':0,'mapped_rows':0,'upstream_clean_rows':0,'episode_rows':0,'observed_cells':0,'all_missing_rows':0,'zero_eligible_rows':not rows,'zero_observed_cells':True}
    raw=pd.DataFrame(columns=columns)
    if rows:
        buf=StringIO(newline='');w=csv.DictWriter(buf,fieldnames=FIELDS);w.writeheader()
        for table,row in rows:
            projected=legacy_project(table,row)
            projected['stay_id']=stay.stay_id # only classifier-approved recovery
            w.writerow(projected)
        # Preserve authentic CSV NA and per-view dtype inference. Parse exact times
        # separately because pandas mixed timestamp format inference is version-dependent.
        f=pd.read_csv(StringIO(buf.getvalue()))
        f=f.loc[f.value.notna()].copy();audit['projected_nonnull_rows']=len(f)
        if len(f):
            stamps=[timestamp(str(x)) for x in f.charttime]
            if any(t is None or not stay.intime<=t<=cutoff for t in stamps):raise ValueError('projected time invariant')
            f['charttime']=pd.to_datetime(stamps)
            for k in ('hadm_id','stay_id'):f[k]=f[k].fillna(-1).astype(int)
            if not f.stay_id.eq(int(stay.stay_id)).all() or not f.hadm_id.eq(int(stay.hadm_id)).all():raise ValueError('projected identity invariant')
            f['valuenum']=f.valuenum.fillna('').astype(str)
            f=map_itemids_to_variables(f,mapping);audit['mapped_rows']=len(f)
            with redirect_stdout(_Discard()),redirect_stderr(_Discard()):
                try:f=clean_events(f)
                except Exception:raise RuntimeError('upstream cleaner failed') from None
            audit['upstream_clean_rows']=len(f)
            if len(f):
                ts=convert_events_to_timeseries(f,variables=mapping.variable.unique())
                if not ts.stay_id.eq(int(stay.stay_id)).all() or ts.charttime.duplicated().any():raise ValueError('pivot identity invariant')
                ts=ts.drop(columns=['stay_id'])
                ep=add_hours_elpased_to_events(ts,stay.intime).set_index('HOURS').sort_index()
                ep=ep[sorted(ep.columns)]
                raw=pd.read_csv(StringIO(ep.to_csv(index_label='Hours')))
    if list(raw.columns)!=columns:raise ValueError('episode schema mismatch')
    h=pd.to_numeric(raw.Hours,errors='raise')
    # Eligibility was exact in datetime arithmetic, not float32 relative hours.
    if not h.between(0,48,inclusive='both').all() or h.duplicated().any() or not h.is_monotonic_increasing:raise ValueError('relative time invariant')
    cleaned,details=clean_episode(raw)
    observed=cleaned[VARIABLES].notna()
    audit.update(episode_rows=len(raw),observed_cells=int(observed.to_numpy().sum()),all_missing_rows=int((~observed.any(axis=1)).sum()),zero_observed_cells=not bool(observed.to_numpy().any()),cleaning=details)
    return View(raw,cleaned,audit)


def build_corrected_views(rows, stay, admissions, mapping):
    """Rows ordered by original table order then source order. Two independent
    views; all eligible rows are retained until upstream duplicate selection.
    Empty views are retained and flagged, never silently dropped or encoded.
    """
    items=frozenset(str(int(x)) for x in mapping.itemid)
    both=[];final=[];counts=Counter();recovered=Counter();previous=-1
    for table,row in rows:
        if table not in TABLES:raise ValueError('unknown table')
        order=TABLES.index(table)
        if order<previous:raise ValueError('source table order mismatch')
        previous=order
        d=classify(row,table,stay,admissions,items);counts[d.reason]+=1
        if d.at_48h:
            final.append((table,row))
            if d.recovered_lab_stay:recovered['48h']+=1
        if d.at_cxr:
            both.append((table,row))
            if d.recovered_lab_stay:recovered['cxr']+=1
    v48=_frame(final,stay,stay.cutoff,mapping);vcxr=_frame(both,stay,stay.cxr_time,mapping)
    return {'ehr_at_48h':v48,'ehr_at_cxr':vcxr,'audit':{'reasons':dict(counts),'recovered_lab':dict(recovered),'training_blocked_empty_48h':v48.audit['zero_observed_cells'],'anchor_valid_candidate':not vcxr.audit['zero_observed_cells']}}


def compare_cleaned(reference, corrected):
    """Compare local cleaned cells keyed by charttime-derived Hours and channel.
    No values or identifiers returned; distinguishes removed, added, changed.
    """
    from p1r.ehr import VARIABLES
    if any(f.Hours.duplicated().any() for f in (reference,corrected)):
        raise ValueError('nonunique comparison times')
    a,b=reference.set_index('Hours')[VARIABLES],corrected.set_index('Hours')[VARIABLES]
    idx=a.index.union(b.index);a=a.reindex(idx);b=b.reindex(idx)
    ao,bo=a.notna(),b.notna();common=ao&bo
    eq=a.eq(b).fillna(False)
    return {'removed_cells':int((ao&~bo).to_numpy().sum()),'added_cells':int((~ao&bo).to_numpy().sum()),'changed_common_cells':int((common&~eq).to_numpy().sum()),'unchanged_common_cells':int((common&eq).to_numpy().sum()),'removed_times':len(reference)-len(reference.loc[reference.Hours.isin(corrected.Hours)]),'added_times':len(corrected)-len(corrected.loc[corrected.Hours.isin(reference.Hours)])}
