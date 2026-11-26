"""Portable numerical primitives for gated, descriptive post-hoc analysis.

No filesystem access, model inference, data loading, logging, or publications.
Input arrays may contain protected row-level clinical values; callers MUST
keep them local and publish only suitably suppressed aggregate summaries.
This module confers NO permission to access sealed evaluation artifacts.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

EPSILON = 1e-7
METRICS = ("auroc", "auprc", "brier", "log_loss")


def _binary(y: Any) -> np.ndarray:
    a = np.asarray(y)
    if a.ndim != 1 or not len(a) or a.dtype.kind not in 'biuf' or not np.isfinite(a).all():
        raise ValueError("Invalid binary labels")
    if not np.isin(a, (0, 1)).all():
        raise ValueError("Labels must be binary")
    return a.astype(float)


def _prob(p: Any, n: int) -> np.ndarray:
    a = np.asarray(p)
    if a.ndim != 1 or len(a) != n or a.dtype.kind not in 'biuf' or not np.isfinite(a).all():
        raise ValueError("Invalid probability vector")
    if ((a < 0) | (a > 1)).any():
        raise ValueError("Probabilities must be in [0,1]")
    return a.astype(float)


def metric_vector(labels: Any, probabilities: Any) -> dict[str, float]:
    """Four metrics, matching the locked P4/P5 clipping epsilon."""
    y = _binary(labels)
    p = _prob(probabilities, len(y))
    if len(np.unique(y)) != 2:
        raise ValueError("AUROC and AUPRC require both classes")
    pc = np.clip(p, EPSILON, 1.0 - EPSILON)
    return {
        "auroc": float(roc_auc_score(y, p)),
        "auprc": float(average_precision_score(y, p)),
        "brier": float(np.mean((p - y) ** 2)),
        "log_loss": float(-np.mean(y * np.log(pc) + (1-y) * np.log1p(-pc))),
    }


def _benefits(a: Mapping[str, float], b: Mapping[str, float]) -> dict[str, float]:
    # Positive always favors a: reverse sign of lower-is-better losses.
    return {m: float(a[m] - b[m]) if m in ("auroc", "auprc")
            else float(b[m] - a[m]) for m in METRICS}


def paired_cluster_bootstrap(
    labels: Any, candidate_probs: Any, reference_probs: Any,
    subjects: Sequence[Any], folds: Sequence[Any], *,
    replicates: int = 2000, seed: int = 4242,
) -> dict[str, Any]:
    """Descriptive paired subject bootstrap stratified by fold.

    Call only on already-authorized/previously-released aligned predictions.
    No implicit deletion/imputation. Resamples subjects with replacement within
    fold, preserving all their stays and the pairing between model predictions.
    This is NOT a significance test, independent validation, or re-training CI.
    """
    y = _binary(labels)
    pa = _prob(candidate_probs, len(y))
    pb = _prob(reference_probs, len(y))
    sub = np.asarray(subjects).astype(str)
    fold = np.asarray(folds).astype(str)
    if (sub.ndim != 1 or fold.ndim != 1 or len(sub) != len(y) or len(fold) != len(y)
        or any(not s.strip() or s.lower() in ("nan", "none") for s in sub)
        or any(not s.strip() or s.lower() in ("nan", "none") for s in fold)):
        raise ValueError("Subject/fold schedule invalid")
    if type(replicates) is not int or not 1 <= replicates <= 20000:
        raise ValueError("Replicate count invalid")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Seed invalid")
    if len(np.unique(y)) != 2:
        raise ValueError("Pooled cohort requires both outcome classes")
    seen = {}
    groups: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for i, (f, s) in enumerate(zip(fold, sub)):
        if s in seen and seen[s] != f:
            raise ValueError("Subject appears in multiple folds")
        seen[s] = f
        groups[f][s].append(i)
    indices_by_fold = [
        [np.asarray(v, dtype=int) for v in group.values()]
        for _, group in sorted(groups.items())
    ]
    observed = _benefits(metric_vector(y, pa), metric_vector(y, pb))
    samples: dict[str, list[float]] = {m: [] for m in METRICS}
    invalid = 0
    rng = np.random.default_rng(seed)
    for _ in range(replicates):
        positions = []
        for subject_groups in indices_by_fold:
            chosen = rng.integers(0, len(subject_groups), size=len(subject_groups))
            positions.extend(subject_groups[int(j)] for j in chosen)
        row_indices = np.concatenate(positions)
        yy = y[row_indices]
        if len(np.unique(yy)) != 2:
            invalid += 1
            continue
        delta = _benefits(metric_vector(yy, pa[row_indices]),
                          metric_vector(yy, pb[row_indices]))
        for m in METRICS:
            samples[m].append(delta[m])
    ci = {
        m: {"lower": float(np.percentile(v, 2.5)),
            "upper": float(np.percentile(v, 97.5))} if v
            else {"lower": None, "upper": None}
        for m, v in samples.items()
    }
    return {"comparison_direction": "positive_benefit_favors_candidate",
            "point_benefit": observed,
            "paired_percentile_95_intervals": ci,
            "bootstrap": {"unit": "subject", "stratified_by": "fold", "paired": True,
                          "replicates_requested": replicates,
                          "replicates_valid": replicates-invalid,
                          "replicates_invalid_single_class": invalid, "seed": seed},
            "study_classification": "descriptive_posthoc_not_independent_validation"}


def individual_brier_benefit(labels: Any, fusion: Any, ehr_only: Any) -> np.ndarray:
    """PRIVATE per-stay vector: positive means fusion improves squared error.

    Never serialize or print this returned vector outside authorized private
    clinical processing. Use grouped_brier_summary to release aggregates.
    """
    y = _binary(labels)
    p_f = _prob(fusion, len(y))
    p_e = _prob(ehr_only, len(y))
    return (p_e - y)**2 - (p_f - y)**2


def grouped_brier_summary(
    labels: Any, fusion: Any, ehr_only: Any,
    subjects: Sequence[Any], group_labels: Sequence[str], *,
    min_stays: int = 30, min_subjects: int = 20,
    min_events: int = 10, min_nonevents: int = 10,
    allowed_groups: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Release only non-disclosive aggregate benefit/harm strata.

    All strata that fail thresholds are fully suppressed, including counts.
    Pass a predefined finite group whitelist; arbitrary patient-specific group
    labels are rejected. Do not pass identifiers in allowed_groups.
    """
    y = _binary(labels)
    benefit = individual_brier_benefit(y, fusion, ehr_only)
    sub = np.asarray(subjects).astype(str)
    grp = np.asarray(group_labels).astype(str)
    if any(len(a) != len(y) or a.ndim != 1 for a in (sub, grp)):
        raise ValueError("Group alignment invalid")
    if allowed_groups is None:
        raise ValueError("Explicit predeclared group whitelist required")
    allowed = tuple(allowed_groups)
    if (len(allowed) != len(set(allowed)) or not allowed
        or any(g not in allowed for g in grp)):
        raise ValueError("Unapproved subgroup label")
    out: dict[str, Any] = {}
    for g in allowed:
        ix = np.flatnonzero(grp == g)
        yy = y[ix]
        n_subject = len(set(sub[ix].tolist()))
        n_event = int(np.sum(yy == 1))
        n_nonevent = int(np.sum(yy == 0))
        if (len(ix) < min_stays or n_subject < min_subjects or
            n_event < min_events or n_nonevent < min_nonevents):
            out[g] = {"suppressed": True}
            continue
        v = benefit[ix]
        out[g] = {
            "suppressed": False, "n_stays": int(len(ix)),
            "n_subjects": int(n_subject), "n_events": n_event,
            "mean_individual_brier_benefit": float(v.mean()),
            "fraction_fusion_improved": float(np.mean(v > 0)),
            "fraction_fusion_worsened": float(np.mean(v < 0)),
            "fraction_tied": float(np.mean(v == 0)),
        }
    return {"metric": "individual_brier_benefit", "positive_favors": "fusion",
            "privacy_thresholds": {"min_stays": min_stays,
                                   "min_subjects": min_subjects,
                                   "min_events": min_events,
                                   "min_nonevents": min_nonevents},
            "groups": out}


def calibration_summary(labels: Any, probabilities: Any, *,
                        edges: Sequence[float] | None = None,
                        min_stays: int = 30, min_events: int = 10,
                        min_nonevents: int = 10) -> dict[str, Any]:
    """Fixed-bin reliability data; small groups fully suppressed in published bins.

    Use raw/calibrated predictions exactly as stored, never refit calibrators.
    Return ECE as descriptive point estimate only; ECE is bin-dependent.
    """
    y = _binary(labels)
    p = _prob(probabilities, len(y))
    if edges is None:
        edges = np.linspace(0.0, 1.0, 11)
    edges = np.asarray(edges, dtype=float)
    if (edges.ndim != 1 or len(edges) < 3 or len(edges) > 101 or
        not np.isfinite(edges).all() or not np.all(np.diff(edges) > 0) or
        edges[0] != 0 or edges[-1] != 1):
        raise ValueError("Fixed calibration edges must span [0,1]")
    membership = np.searchsorted(edges[1:-1], p, side="right")
    bins = []
    ece = 0.0
    for j in range(len(edges) - 1):
        ix = np.flatnonzero(membership == j)
        if len(ix):
            mp, observed = float(p[ix].mean()), float(y[ix].mean())
            ece += (len(ix) / len(y)) * abs(mp - observed)
        else:
            mp = observed = None
        num_events = int(np.sum(y[ix]))
        suppressed = (len(ix) < min_stays or num_events < min_events or
                      len(ix)-num_events < min_nonevents)
        row = {"bin_index": j, "left": float(edges[j]),
               "right": float(edges[j+1]), "suppressed": suppressed}
        if not suppressed:
            row.update(n_stays=int(len(ix)), mean_predicted=mp,
                       observed_event_rate=observed, n_events=num_events)
        bins.append(row)
    return {"n_stays": len(y), "brier": float(np.mean((p-y)**2)),
            "ece_fixed_bin": float(ece), "ece_not_a_hypothesis_test": True,
            "bins": bins, "suppressed_bins": sum(x["suppressed"] for x in bins)}


def clinical_change_quality_audit(
    signed_changes: Any, available_pair_mask: Any,
    variable_names: Sequence[str], *, min_valid_pairs: int = 30,
    near_constant_sd: float = 1e-8, redundant_abs_correlation: float = 0.90,
) -> dict[str, Any]:
    """Outcome-blind availability/noise and redundancy *screen*, not causality.

    Changes should be the fit-derived standardized signed 10-D features.
    Mask entries 1 only when both before/after are genuinely observed.
    Missing values are excluded pairwise; never interpret masked zeros as 0.
    No outcome labels, model fitting, predictions, or patient IDs accepted.
    """
    x, mask = np.asarray(signed_changes), np.asarray(available_pair_mask)
    if (x.ndim != 2 or mask.ndim != 2 or x.shape != mask.shape or
        x.dtype.kind not in 'biuf' or mask.dtype.kind not in 'biuf' or
        not np.isfinite(x).all() or not np.isfinite(mask).all() or
        not np.isin(mask, (0, 1)).all() or
        len(variable_names) != x.shape[1] or len(variable_names) != len(set(variable_names))):
        raise ValueError("Invalid clinical change vectors or pair masks")
    if len(x) < 1:
        raise ValueError("Empty clinical sample")
    avail = mask.astype(bool)
    per_variable = {}
    for j, name in enumerate(variable_names):
        v = x[avail[:,j],j]
        per_variable[name] = {
            "n_valid_pairs": int(len(v)),
            "pair_availability_fraction": float(len(v)/len(x)),
            "sd_among_available": float(np.std(v)) if len(v) >= min_valid_pairs else None,
            "low_information_flag": (bool(np.std(v) <= near_constant_sd)
                                     if len(v) >= min_valid_pairs else None),
        }
    redundant_pairs=[]
    for i in range(x.shape[1]):
        for j in range(i+1, x.shape[1]):
            keep = avail[:,i] & avail[:,j]
            n = int(keep.sum())
            if n < min_valid_pairs:
                continue
            a, b = x[keep,i], x[keep,j]
            if np.std(a) <= near_constant_sd or np.std(b) <= near_constant_sd:
                continue
            rho = float(np.corrcoef(a,b)[0,1])
            if abs(rho) >= redundant_abs_correlation:
                redundant_pairs.append({"variable_a": variable_names[i],
                    "variable_b": variable_names[j], "n_overlapping": n,
                    "pearson_r": rho})
    return {"n_rows": int(len(x)), "n_features": int(x.shape[1]),
            "per_variable": per_variable,
            "high_correlation_pairs": redundant_pairs,
            "interpretation": "descriptive_outcome_blind_not_causal_or_proof_of_redundancy"}
