"""Stage 4C3A outcome-blind Task 3 clinical-feature characterization.

Pure computation only: no file discovery, patient cache IO, execution authorization,
model fitting, prediction loading or outcome access.  Call only on a projection
of a *previously authenticated* clinical cache with labels removed. The
outer-evaluation role is deliberately embargoed by this API.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any
import numpy as np
from scipy.stats import rankdata

VERSION = "task3-feature-diagnostics-v1"
VARIABLE_COUNT = 10
FEATURE_COUNT = 35
ALLOWED_ROLES = frozenset(("fit", "monitor", "calibration"))
AGE_BINS = (("0-6", 0.0, 6.0), (">6-12", 6.0, 12.0),
            (">12-24", 12.0, 24.0), (">24-48", 24.0, 48.0))
FIELDS = frozenset((
    "stay_id", "subject_id", "cxr_age", "clinical_pre_available",
    "clinical_post_available", "clinical_pair_mask", "clinical_signed_raw",
    "clinical_signed_standardized", "clinical_absolute_standardized",
    "clinical_change_magnitude", "clinical_change_coverage",
    "clinical_post_observation_count_raw", "clinical_post_variable_count_raw",
    "clinical_post_observation_count", "clinical_post_variable_count",
    "clinical_change_available", "clinical_vector",
))
NUMERIC_FIELDS = FIELDS - frozenset(("stay_id", "subject_id"))
VECTORS = frozenset(("clinical_pre_available", "clinical_post_available", "clinical_pair_mask",
                     "clinical_signed_raw", "clinical_signed_standardized",
                     "clinical_absolute_standardized", "clinical_vector"))
MASKS = frozenset(("clinical_pre_available", "clinical_post_available",
                   "clinical_pair_mask", "clinical_change_available"))


def _as_scalar(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def _quantiles(x: np.ndarray) -> dict[str, float | int | None]:
    if x.size == 0:
        return {"n": 0, "mean": None, "median": None, "q25": None,
                "q75": None, "q05": None, "q95": None}
    q = np.quantile(x, [.05, .25, .50, .75, .95])
    return {"n": int(x.size), "mean": float(x.mean()), "median": float(q[2]),
            "q25": float(q[1]), "q75": float(q[3]),
            "q05": float(q[0]), "q95": float(q[4])}


def _validate(arrays: Mapping[str, Any], role: str) -> dict[str, np.ndarray]:
    if role not in ALLOWED_ROLES:
        raise PermissionError("Task 3 outer-evaluation diagnostics remain embargoed")
    if not isinstance(arrays, Mapping) or set(arrays) != FIELDS:
        raise ValueError("Pass only the declared outcome-blind diagnostic fields; labels and predictions prohibited")
    out = {key: np.asarray(value) for key, value in arrays.items()}
    n = len(out["cxr_age"])
    if n < 1:
        raise ValueError("Task 3 diagnostic cohort is empty")
    for key, value in out.items():
        if value.ndim != (2 if key in VECTORS else 1) or len(value) != n:
            raise ValueError(f"Task 3 diagnostic shape mismatch: {key}")
        if key in VECTORS and value.shape[1] != (FEATURE_COUNT if key == "clinical_vector" else VARIABLE_COUNT):
            raise ValueError(f"Task 3 diagnostic width mismatch: {key}")
        if key in NUMERIC_FIELDS:
            if value.dtype.kind not in "biuf" or not np.isfinite(value).all():
                raise ValueError(f"Task 3 diagnostic nonfinite or nonnumeric {key}")
            out[key] = value.astype(np.float64)
        else:
            if any(not str(i).strip() for i in value) or len(value) != n:
                raise ValueError(f"Task 3 diagnostic empty {key}")
            out[key] = value.astype(str)
    if len(set(out["stay_id"].tolist())) != n:
        raise ValueError("Task 3 diagnostic repeated stay IDs")
    age = out["cxr_age"]
    if ((age < 0) | (age > 48)).any():
        raise ValueError("Task 3 diagnostic age is outside [0,48]")
    for key in MASKS:
        if not np.isin(out[key], [0.0, 1.0]).all():
            raise ValueError(f"Task 3 diagnostic invalid binary mask: {key}")
    pre, post = out["clinical_pre_available"], out["clinical_post_available"]
    at_prediction = np.isclose(age, 0, atol=1e-6, rtol=0)
    if (post[at_prediction].any()
            or out["clinical_post_observation_count_raw"][at_prediction].any()
            or out["clinical_post_variable_count_raw"][at_prediction].any()):
        raise ValueError("Task 3 clinical post-image observations impossible when CXR age is zero")
    pair, signed = out["clinical_pair_mask"], out["clinical_signed_standardized"]
    absolute = out["clinical_absolute_standardized"]
    coverage, magnitude, available = (out["clinical_change_coverage"],
                                      out["clinical_change_magnitude"],
                                      out["clinical_change_available"])
    if not np.array_equal(pre * post, pair):
        raise ValueError("Task 3 diagnostic pre/post/pair dependency violation")
    if not np.allclose(absolute, np.abs(signed), rtol=0, atol=1e-5):
        raise ValueError("Task 3 diagnostic abs(signed) dependency violation")
    if not np.allclose(signed * (1-pair), 0, atol=1e-6, rtol=0):
        raise ValueError("Task 3 diagnostic missing signed change not zero-filled")
    if not np.allclose(out["clinical_signed_raw"]*(1-pair), 0, rtol=0, atol=1e-6):
        raise ValueError("Task 3 diagnostic missing raw change not zero-filled")
    expected_coverage = pair.mean(axis=1)
    expected_available = (pair.sum(axis=1) > 0).astype(float)
    expected_magnitude = absolute.sum(axis=1)/np.maximum(pair.sum(axis=1), 1)
    if not (np.allclose(coverage, expected_coverage, rtol=0, atol=1e-5) and
            np.array_equal(available, expected_available) and
            np.allclose(magnitude, expected_magnitude, rtol=0, atol=1e-5)):
        raise ValueError("Task 3 diagnostic coverage/magnitude/availability dependency violation")
    for key in ("clinical_post_observation_count_raw", "clinical_post_variable_count_raw"):
        x = out[key]
        if (x < 0).any() or not np.allclose(x, np.rint(x), atol=1e-7, rtol=0):
            raise ValueError(f"Task 3 diagnostic invalid raw count: {key}")
    if ((out["clinical_post_variable_count_raw"] > 10).any() or
            (out["clinical_post_variable_count_raw"] < pair.sum(axis=1)).any()):
        raise ValueError("Task 3 diagnostic inconsistent post-variable count")
    if (out["clinical_post_observation_count_raw"] <
            (out["clinical_post_variable_count_raw"] > 0).astype(float)).any():
        raise ValueError("Task 3 diagnostic inconsistent post-observation count")
    vector = np.column_stack((signed,absolute,pair,magnitude,coverage,
                              out["clinical_post_observation_count"],
                              out["clinical_post_variable_count"],available))
    if not np.allclose(out["clinical_vector"], vector, atol=1e-5, rtol=0):
        raise ValueError("Task 3 diagnostic encoded vector disagrees with component fields")
    return out


def _corr_pair(a: np.ndarray, b: np.ndarray, kind: str) -> float | None:
    if a.size < 2 or b.size != a.size:
        return None
    if kind == "spearman":
        a, b = rankdata(a), rankdata(b)
    if np.all(a == a[0]) or np.all(b == b[0]):
        return None
    x, y = a - a.mean(), b - b.mean()
    denom = np.sqrt(np.dot(x,x)*np.dot(y,y))
    return _as_scalar(np.clip(np.dot(x,y)/denom, -1, 1)) if denom > 0 else None


def _matrix(vectors: np.ndarray, *, mask: np.ndarray | None = None,
            kind: str) -> list[list[float | None]]:
    m = vectors.shape[1]
    rows: list[list[float | None]] = []
    for i in range(m):
        line=[]
        for j in range(m):
            included = np.ones(len(vectors), dtype=bool) if mask is None else mask[:,i] & mask[:,j]
            line.append(_corr_pair(vectors[included,i], vectors[included,j], kind))
        rows.append(line)
    return rows


def summarize_outcome_blind_features(
    arrays: Mapping[str, Any], *, role: str, fold: int,
) -> dict[str, Any]:
    """Aggregate-only, outcome-blind report. Never includes IDs or patient rows.

    Caller must authenticate the source cache first; this is a pure statistics
    function. Outer-role diagnostics are blocked until a separate approved
    release mechanism is designed and verified.
    """
    if fold not in (2,3,4):
        raise ValueError("Task 3 diagnostic fold not in 2/3/4")
    a = _validate(arrays, role)
    age, pair = a["cxr_age"], a["clinical_pair_mask"]
    signed = a["clinical_signed_standardized"]
    pre, post = a["clinical_pre_available"], a["clinical_post_available"]
    bins: dict[str, Any] = {}
    for name, lo, hi in AGE_BINS:
        rows = (age >= lo) & (age <= hi) if lo == 0 else (age > lo) & (age <= hi)
        bins[name] = {
            "stays": int(rows.sum()),
            "coverage": _quantiles(a["clinical_change_coverage"][rows]),
            "post_observation_count": _quantiles(a["clinical_post_observation_count_raw"][rows]),
            "post_variable_count": _quantiles(a["clinical_post_variable_count_raw"][rows]),
            "change_available_rate": (float(a["clinical_change_available"][rows].mean())
                                      if rows.any() else None),
        }
    def age_correlation(key: str) -> dict[str,float|None]:
        return {"pearson":_corr_pair(age,a[key],"pearson"),
                "spearman":_corr_pair(age,a[key],"spearman")}
    return {
        "version": VERSION, "fold": fold, "role": role,
        "outcome_blind": True, "contains_patient_identifiers": False,
        "n_stays": int(len(age)), "n_subjects": len(set(a["subject_id"].tolist())),
        "variable_availability": [
            {"variable_index":j, "pre_n":int(pre[:,j].sum()),
             "post_n":int(post[:,j].sum()),"paired_n":int(pair[:,j].sum()),
             "pre_rate":float(pre[:,j].mean()),"post_rate":float(post[:,j].mean()),
             "paired_rate":float(pair[:,j].mean()),
             "measured_zero_rate_given_pair":
                float(((np.abs(a["clinical_signed_raw"][:,j]) <= 1e-12) & (pair[:,j] == 1)).sum()/pair[:,j].sum())
                if pair[:,j].sum() else None}
            for j in range(VARIABLE_COUNT)],
        "change_available_rate":float(a["clinical_change_available"].mean()),
        "coverage":_quantiles(a["clinical_change_coverage"]),
        "post_observation_count":_quantiles(a["clinical_post_observation_count_raw"]),
        "post_variable_count":_quantiles(a["clinical_post_variable_count_raw"]),
        "age_bins": bins,
        "correlations": {
            "encoded_pearson":_matrix(a["clinical_vector"],kind="pearson"),
            "encoded_spearman":_matrix(a["clinical_vector"],kind="spearman"),
            "physiology_paired_pearson":_matrix(signed,mask=pair.astype(bool),kind="pearson"),
            "physiology_paired_spearman":_matrix(signed,mask=pair.astype(bool),kind="spearman"),
            "age_vs_coverage":age_correlation("clinical_change_coverage"),
            "age_vs_post_observation_count":age_correlation("clinical_post_observation_count_raw"),
            "age_vs_post_variable_count":age_correlation("clinical_post_variable_count_raw"),
            "age_vs_change_available_point_biserial":_corr_pair(age,a["clinical_change_available"],"pearson"),
        },
        "interpretation": (
            "Unadjusted associations include documentation opportunity and image-age confounding; "
            "undefined/invariant correlations are null, not zero. No outcome labels used."
        ),
    }

