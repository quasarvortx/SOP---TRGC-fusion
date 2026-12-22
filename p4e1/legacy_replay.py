"""Draft in-memory legacy reconstruction; no clinical entry point or raw reader.
Caller must supply the full original per-subject projected CSV and full eligible
subject stay inventory, not just the selected stays or 48-hour rows.
Use authenticated upstream functions. Does not authorize clinical execution.
"""
from io import StringIO
from contextlib import redirect_stdout, redirect_stderr
import pandas as pd

FIELDS = ['subject_id','hadm_id','stay_id','charttime','itemid','value','valuenum']

class _Discard:
    def write(self, s): return len(s)
    def flush(self): pass

def csv_roundtrip(frame, **kwargs):
    return pd.read_csv(StringIO(frame.to_csv(index=False)), **kwargs)

def legacy_validate(events, stays):
    """Source-equivalent dataframe portion of validate_events.py, no disk writes."""
    for k in ('stay_id','hadm_id'):
        if stays[k].isna().any() or not stays[k].is_unique:
            raise ValueError('nonunique or missing legacy mapping')
    merged = events.dropna(subset=['hadm_id']).merge(stays, on='hadm_id',how='left',suffixes=('','_r'),indicator=True)
    merged = merged.loc[merged['_merge'].eq('both')].copy()
    merged['stay_id'] = merged['stay_id'].fillna(merged['stay_id_r'])
    if merged.stay_id.isna().any():
        raise ValueError('unrecovered legacy stay')
    return merged.loc[merged.stay_id.eq(merged.stay_id_r), FIELDS].copy()

def legacy_subject(projected_csv, stays, var_map, *, validated):
    """Replicate legacy read, map, clean, pivot, and OR stay slicing.
    Stays must reflect actual full per-subject stays.csv schema and order.
    Returns local in-memory episode frames after original CSV serialization.
    No clinical content may be exported by a caller.
    """
    from mimic3benchmark.subject import (convert_events_to_timeseries,get_events_for_stay,add_hours_elpased_to_events)
    from mimic3benchmark.preprocessing import map_itemids_to_variables,clean_events
    events = pd.read_csv(StringIO(projected_csv),index_col=None)
    if list(events.columns) != FIELDS:
        raise ValueError('unexpected projected schema')
    if validated:
        events=csv_roundtrip(legacy_validate(events,stays))
    events=events.loc[events.value.notnull()].copy()
    events['charttime']=pd.to_datetime(events.charttime)
    for k in ('hadm_id','stay_id'):
        events[k]=events[k].fillna(-1).astype(int)
    events['valuenum']=events.valuenum.fillna('').astype(str)
    events=map_itemids_to_variables(events,var_map)
    # Upstream cleaner prints offending values on error. Suppress them.
    try:
        with redirect_stdout(_Discard()),redirect_stderr(_Discard()):
            events=clean_events(events)
    except Exception:
        raise RuntimeError('legacy cleaner failed; inspect locally without exporting records') from None
    if events.empty: return {}
    ts=convert_events_to_timeseries(events,variables=var_map.variable.unique())
    stays=stays.copy()
    for k in ('intime','outtime'):
        stays[k]=pd.to_datetime(stays[k])
    stays=stays.sort_values(['intime','outtime'])
    out={}
    for r in stays.itertuples(index=False):
        episode=get_events_for_stay(ts.copy(),r.stay_id,r.intime,r.outtime)
        if episode.empty: continue
        episode=add_hours_elpased_to_events(episode,r.intime).set_index('HOURS').sort_index(axis=0)
        episode=episode[sorted(episode.columns,key=lambda x:'' if x=='Hours' else x)]
        out[r.stay_id]=pd.read_csv(StringIO(episode.to_csv(index_label='Hours')))
    return out

def compare_window(expected, actual):
    """Exact ordered 0–48-hour comparison; aggregate counts only, no IDs/values.
    No sorting, rounding, tolerances or missing-value imputation.
    """
    def window(f):
        h=pd.to_numeric(f['Hours'],errors='raise')
        return f.loc[h.between(0,48,inclusive='both')].reset_index(drop=True)
    a,b=window(expected),window(actual)
    result={'expected_rows':len(a),'actual_rows':len(b),'schema_equal':list(a.columns)==list(b.columns),'row_count_equal':len(a)==len(b),'exact':False,'mismatched_cells':None,'missingness_mismatches':None,'time_mismatches':None}
    if not result['schema_equal'] or not result['row_count_equal']: return result
    missing=a.isna().ne(b.isna())
    equal=(a.eq(b).fillna(False)|(a.isna()&b.isna()))
    result.update(mismatched_cells=int((~equal).to_numpy().sum()),missingness_mismatches=int(missing.to_numpy().sum()),time_mismatches=int((~equal['Hours']).sum()),exact=bool(equal.to_numpy().all()))
    return result
