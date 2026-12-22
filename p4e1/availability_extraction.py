"""Pure proposed availability policy. No file I/O, training, or clinical entry point.

Inputs must be raw source strings, not values coerced via floating-point IDs.
Association index must contain the complete eligible admission/stay inventory,
not just the retained paired cohort. Callers must authenticate that inventory.
This module does NOT reconstruct or clean episodes.
"""
from dataclasses import dataclass
from datetime import datetime, timedelta
import re
from typing import Mapping, Optional, Sequence

TABLES = ('OUTPUTEVENTS', 'CHARTEVENTS', 'LABEVENTS')
STAMP = re.compile(r'\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?\Z', re.ASCII)
ID = re.compile(r'[1-9][0-9]*\Z', re.ASCII)


def timestamp(value):
    """Reject date-only, timezone-bearing, malformed and sub-microsecond strings."""
    if not isinstance(value, str) or not STAMP.fullmatch(value):
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def identifier(value):
    return isinstance(value, str) and ID.fullmatch(value) is not None


def missing(value):
    return value is None or value == ''


@dataclass(frozen=True)
class Stay:
    subject_id: str
    hadm_id: str
    stay_id: str
    intime: datetime
    cxr_time: datetime

    def __post_init__(self):
        if not all(identifier(x) for x in (self.subject_id, self.hadm_id, self.stay_id)):
            raise ValueError('invalid stay identity')
        if not all(isinstance(t, datetime) and t.tzinfo is None for t in (self.intime, self.cxr_time)):
            raise ValueError('invalid stay time')
        if not self.intime <= self.cxr_time <= self.cutoff:
            raise ValueError('CXR outside 48-hour window')

    @property
    def cutoff(self):
        return self.intime + timedelta(hours=48)


@dataclass(frozen=True)
class Decision:
    reason: str
    at_48h: bool = False
    at_cxr: bool = False
    recovered_lab_stay: bool = False


def classify(row: Mapping[str, Optional[str]], table: str, stay: Stay,
             admissions: Mapping[tuple, Sequence[str]], eligible_items: frozenset) -> Decision:
    """Classify one candidate against one retained stay; disjoint reason priority.

    eligible_items is the source-verified item whitelist. Raw missing value
    handling beyond empty strings belongs to the authentic extractor adapter.
    No duplicate selection is performed; all eligible rows survive this layer.
    """
    if table not in TABLES:
        raise ValueError('unknown source table')
    for field in ('subject_id', 'hadm_id', 'itemid', 'charttime', 'storetime', 'value'):
        if field not in row:
            raise ValueError('raw schema missing required field')
    if table != 'LABEVENTS' and 'stay_id' not in row:
        raise ValueError('raw schema missing stay_id')
    if not identifier(row['itemid']) or row['itemid'] not in eligible_items:
        return Decision('unmapped_item')
    if not identifier(row['subject_id']) or row['subject_id'] != stay.subject_id:
        return Decision('subject_mismatch')
    if not identifier(row['hadm_id']) or row['hadm_id'] != stay.hadm_id:
        return Decision('admission_mismatch_or_missing')
    mapped = tuple(admissions.get((stay.subject_id, stay.hadm_id), ()))
    if mapped != (stay.stay_id,):
        return Decision('admission_mapping_not_unique_or_inconsistent')
    raw_stay = row.get('stay_id')
    recovered = missing(raw_stay) and table == 'LABEVENTS'
    if not recovered and (not identifier(raw_stay) or raw_stay != stay.stay_id):
        return Decision('stay_mismatch_or_missing')
    if missing(row['value']):
        return Decision('missing_value')
    chart = timestamp(row['charttime'])
    if chart is None:
        return Decision('invalid_or_missing_charttime')
    if not stay.intime <= chart <= stay.cutoff:
        return Decision('chart_outside_window')
    if missing(row['storetime']):
        return Decision('missing_storetime')
    store = timestamp(row['storetime'])
    if store is None:
        return Decision('invalid_storetime')
    if store < chart:
        return Decision('store_before_chart')
    if store > stay.cutoff:
        return Decision('late_storetime')
    at_cxr = store <= stay.cxr_time
    return Decision('eligible_both' if at_cxr else 'eligible_48h_only', True, at_cxr, recovered)


def partition(rows, stay, admissions, eligible_items):
    """Return raw candidates for independent views, plus disjoint reason counts.

    Input iterable of (uppercase table name, raw row mapping). Output is local
    in-memory data; callers must never export its row lists. Not a streaming
    raw scan implementation; use for synthetic tests or per-stay processing.
    """
    from collections import Counter
    at48, atcxr, counts = [], [], Counter()
    for table, row in rows:
        d = classify(row, table, stay, admissions, eligible_items)
        counts[d.reason] += 1
        if d.at_48h:
            at48.append((table, row))
        if d.at_cxr:
            atcxr.append((table, row))
    return at48, atcxr, dict(counts)


def legacy_project(table, row):
    """Faithful field projection only, not the full legacy extraction.

    Source explicitly tests uppercase OUTPUTEVENTS. Keep the table ordering
    and CSV parsing/NA behavior in the future authentic replay adapter.
    """
    if table not in TABLES:
        raise ValueError('unknown source table')
    return {**{k: row[k] for k in ('subject_id','hadm_id','charttime','itemid','value')},
            'stay_id': row.get('stay_id',''),
            'valuenum': row['valueuom'] if table == 'OUTPUTEVENTS' else row['valuenum']}
