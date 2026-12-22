"""Standalone conservative candidate. Not the policy used by reference checkpoints."""
from dataclasses import dataclass
from datetime import datetime
from math import isfinite

POLICY_ID = "conservative-exact-agreement-v2"
@dataclass(frozen=True)
class Observation:
    stay: str
    variable: str
    measured_at: datetime
    recorded_at: datetime | None
    source_item: str
    method: str
    device: str
    canonical_value: float | str | None
    canonical_unit: str | None

@dataclass(frozen=True)
class Resolution:
    value: float | str | None
    reason: str
    eligible_rows: int
    timing_excluded: int
    invalid_rows: int
    distinct_values: int
    provenance: tuple

def resolve_group(rows, *, admission, cutoff, canonical_unit):
    """One stay, variable, measurement timestamp. Naive timestamps in one declared clock.
    Caller must supply validated canonical values/units. Never use method as priority.
    Provenance records included candidates, not a selected device.
    """
    rows = tuple(rows)
    if not rows:
        raise ValueError("EMPTY_GROUP")
    if not isinstance(canonical_unit, str) or not canonical_unit.strip():
        raise ValueError("CANONICAL_UNIT_REQUIRED")
    if not all(isinstance(t, datetime) and t.tzinfo is None for t in (admission,cutoff)) or admission>cutoff:
        raise ValueError("INVALID_CLOCK_WINDOW")
    key=(rows[0].stay,rows[0].variable,rows[0].measured_at)
    values=set(); included=[]; timing=invalid=eligible=0
    for r in rows:
        if (r.stay,r.variable,r.measured_at)!=key:
            raise ValueError("MIXED_GROUP")
        if not isinstance(r.measured_at,datetime) or r.measured_at.tzinfo is not None:
            raise ValueError("INVALID_MEASUREMENT_CLOCK")
        if r.recorded_at is not None and (not isinstance(r.recorded_at,datetime) or r.recorded_at.tzinfo is not None):
            raise ValueError("INVALID_RECORDING_CLOCK")
        if r.recorded_at is None or not admission<=r.measured_at<=r.recorded_at<=cutoff:
            timing+=1;continue
        eligible+=1
        v=r.canonical_value
        if v is None or isinstance(v,bool) or not isinstance(v,(int,float,str)):
            invalid+=1;continue
        if isinstance(v,(int,float)):
            v=float(v)
            if not isfinite(v):
                invalid+=1;continue
            if v==0: v=0.0
        elif not v.strip():
            invalid+=1;continue
        if r.canonical_unit!=canonical_unit:
            invalid+=1;continue
        if not all(isinstance(x,str) and x.strip() for x in (r.source_item,r.method,r.device)):
            raise ValueError("INVALID_PROVENANCE")
        values.add(v)
        included.append((r.source_item,r.method,r.device))
    prov=tuple(sorted(set(included)))
    if not values: reason="NO_VALID_MEASUREMENT";value=None
    elif len(values)==1: reason="EXACT_AGREEMENT";value=next(iter(values))
    else: reason="UNRESOLVED_CONFLICT_MASKED";value=None
    return Resolution(value,reason,eligible,timing,invalid,len(values),prov)

@dataclass(frozen=True)
class Fio2Decision:
    value: float | None
    outcome: str
    percent_conversion: bool
    unit_basis: str

def _unit(raw):
    if raw is None:return "MISSING"
    if not isinstance(raw,str):return "UNKNOWN"
    u=raw.strip().casefold()
    if u in ("","none","null"):return "MISSING"
    if u in ("%","percent","percentage"):return "PERCENT"
    if u in ("fraction","fractional"):return "FRACTION"
    return "UNKNOWN"

def fio2(raw, row_unit, *, source, dictionary_unit=None,
         dictionary_verified=False, magnitude_sensitivity=False):
    """Baseline bounds reproduce the prior benchmark audit, not clinical validation.
    A magnitude-only inference is opt-in and limited to item 223835.
    Conversion is a separate event counter; outcome is mutually exclusive.
    """
    try:
        if isinstance(raw,bool):raise ValueError()
        x=float(raw)
    except (TypeError,ValueError,OverflowError):
        return Fio2Decision(None,"NONNUMERIC",False,"NONE")
    if not isfinite(x):return Fio2Decision(None,"NONNUMERIC",False,"NONE")
    r,d=_unit(row_unit),_unit(dictionary_unit)
    allowed={"FRACTION","PERCENT"}
    if r=="UNKNOWN":
        return Fio2Decision(None,"UNRESOLVED_UNIT",False,"NONE")
    if r in allowed and dictionary_verified and d in allowed and d!=r:
        return Fio2Decision(None,"UNIT_CONFLICT",False,"NONE")
    if r in allowed:unit,basis=r,"EXPLICIT_ROW"
    elif dictionary_verified and d in allowed:unit,basis=d,"VERIFIED_DICTIONARY"
    elif (r==d=="MISSING" and magnitude_sensitivity
          and source=="CHARTEVENTS:223835"):
        if 0<x<=1:unit="FRACTION"
        elif 20<=x<=100:unit="PERCENT"
        else:return Fio2Decision(None,"AMBIGUOUS_OR_INVALID_MASKED",False,"NONE")
        basis="MAGNITUDE_SENSITIVITY_ONLY"
    else:return Fio2Decision(None,"UNRESOLVED_UNIT",False,"NONE")
    converted=unit=="PERCENT"
    if converted:x/=100
    if not .2<=x<=1.1:return Fio2Decision(None,"MASKED_OUTLIER",converted,basis)
    if not .21<=x<=1:return Fio2Decision(min(max(x,.21),1.),"CLIPPED",converted,basis)
    return Fio2Decision(x,"RETAINED",converted,basis)
