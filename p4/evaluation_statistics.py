"""Pure, patient-clustered P4 development statistics; no I/O and no training.

Only use after a complete, approved, one-time evaluation of all locked models.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

METRICS = ("auroc", "auprc", "brier", "log_loss")
COMPARATORS = ("ehr_only_v2", "frozen_mlp_v2", "safe_trcg_v2", "p4_null")
FACTORIAL = ("p4_null", "p4_a", "p4_c", "p4_q", "p4_ac", "p4_aq", "p4_cq", "p4_acq")
ALL_MODELS = ("ehr_only_v2", "frozen_mlp_v2", "safe_trcg_v2", *FACTORIAL)


def validate_population(stays: Sequence[Any], subjects: Sequence[Any], labels: Sequence[Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    s = np.asarray(stays).astype(str).reshape(-1)
    u = np.asarray(subjects).astype(str).reshape(-1)
    y = np.asarray(labels).reshape(-1)
    n = len(s)
    if not n or len(u) != n or len(y) != n or len(set(s)) != n:
        raise ValueError("population is empty, duplicated or unaligned")
    if any(not token.strip() for token in s) or any(not token.strip() for token in u):
        raise ValueError("population has blank stay/subject identifiers")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(y.astype(float)).all():
        raise ValueError("population labels must be binary")
    return s, u, y.astype(np.int64)


def align_predictions(
    expected_stays: Sequence[Any], expected_subjects: Sequence[Any], expected_labels: Sequence[Any],
    received_stays: Sequence[Any], received_subjects: Sequence[Any], received_labels: Sequence[Any],
    probabilities: Sequence[Any],
) -> np.ndarray:
    """Join by stay ID, and reject subject/label disagreements or missing/extra stays."""
    es, eu, ey = validate_population(expected_stays, expected_subjects, expected_labels)
    rs, ru, ry = validate_population(received_stays, received_subjects, received_labels)
    p = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if len(p) != len(rs) or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("probabilities are missing, nonfinite or outside [0,1]")
    if len(es) != len(rs) or set(es) != set(rs):
        raise ValueError("prediction stay populations differ")
    index = {stay: i for i, stay in enumerate(rs)}
    order = np.asarray([index[stay] for stay in es], dtype=np.int64)
    if not np.array_equal(ru[order], eu) or not np.array_equal(ry[order], ey):
        raise ValueError("prediction patient IDs or labels differ")
    return p[order]


def metric_values(y: np.ndarray, p: np.ndarray) -> dict[str, float | None]:
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    p = np.asarray(p, dtype=np.float64).reshape(-1)
    if len(y) != len(p) or not len(y) or not np.isin(y, [0,1]).all() or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("invalid metric labels or probabilities")
    # Single-class subgroups are explicitly not estimable for all primary metrics.
    if len(np.unique(y)) != 2:
        return {name: None for name in METRICS}
    # Numerically equivalent to sklearn AUROC/AP, but cheap for thousands of
    # clustered bootstrap repetitions. Unique-score groups handle ties exactly.
    order = np.argsort(p, kind="mergesort")
    sorted_p, sorted_y = p[order], y[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_p)) + 1]
    counts = np.diff(np.r_[starts, len(y)])
    positives = np.add.reduceat(sorted_y, starts)
    negatives = counts - positives
    positive_total = int(y.sum())
    negative_total = len(y) - positive_total
    prior_negatives = np.cumsum(negatives) - negatives
    auroc = float(np.sum(positives * (prior_negatives + 0.5 * negatives))
                  / (positive_total * negative_total))
    reverse_positive = positives[::-1]
    reverse_count = counts[::-1]
    cumulative_p = np.cumsum(reverse_positive)
    cumulative_n = np.cumsum(reverse_count)
    auprc = float(np.sum((reverse_positive / positive_total)
                         * (cumulative_p / cumulative_n)))
    clipped = np.clip(p, 1e-7, 1 - 1e-7)
    return {"auroc": auroc, "auprc": auprc,
            "brier": float(np.mean((p - y) ** 2)),
            "log_loss": float(np.mean(-y * np.log(clipped) - (1 - y) * np.log1p(-clipped)))}


def subgroup_masks(arrays: Mapping[str, np.ndarray], tertiles: Sequence[float]) -> dict[str, np.ndarray]:
    if len(tertiles) != 2 or not np.isfinite(tertiles).all() or float(tertiles[0]) > float(tertiles[1]):
        raise ValueError("clinical-change cutoffs must be two ordered, fit-derived thresholds")
    age = np.asarray(arrays["cxr_age"], dtype=float).reshape(-1)
    change = np.asarray(arrays["clinical_change_magnitude"], dtype=float).reshape(-1)
    avail = np.asarray(arrays["clinical_change_available"], dtype=float).reshape(-1)
    qavail = np.asarray(arrays["quality_proxy_any_available"], dtype=float).reshape(-1)
    qlow = np.asarray(arrays["quality_proxy_low_reliability"], dtype=float).reshape(-1)
    n = len(age)
    if any(len(field) != n or not np.isfinite(field).all() for field in (change, avail, qavail, qlow)):
        raise ValueError("subgroup fields are misaligned or nonfinite")
    if (age < 0).any() or (age > 48).any() or any(not np.isin(field, [0,1]).all() for field in (avail,qavail,qlow)):
        raise ValueError("subgroup age or availability flag invalid")
    if ((qavail == 0) & (qlow != 0)).any():
        raise ValueError("unavailable quality proxy has low-quality flag")
    a = avail.astype(bool); q = qavail.astype(bool); low = qlow.astype(bool)
    t1,t2 = (float(t) for t in tertiles)
    masks = {
        "age_0_to_6": (age >= 0) & (age <= 6),
        "age_gt6_to_12": (age > 6) & (age <= 12),
        "age_gt12_to_24": (age > 12) & (age <= 24),
        "age_gt24_to_48": (age > 24) & (age <= 48),
        "change_unavailable": ~a,
        "change_fit_tertile_1": a & (change <= t1),
        "change_fit_tertile_2": a & (change > t1) & (change <= t2),
        "change_fit_tertile_3": a & (change > t2),
        "proxy_unavailable": ~q,
        "proxy_available_low": q & low,
        "proxy_available_other": q & ~low,
    }
    for prefix in ("age_", "change_", "proxy_"):
        matching = [value for name,value in masks.items() if name.startswith(prefix)]
        if not np.all(np.stack(matching).sum(axis=0) == 1):
            raise ValueError(f"{prefix} subgroups do not partition the population")
    return masks


def _paired_bootstrap(
    y: np.ndarray, subjects: np.ndarray, preds: Mapping[str, np.ndarray],
    *, repeats: int, seed: int,
) -> dict[str, Any]:
    if repeats < 1:
        raise ValueError("bootstrap must use positive replicate count")
    groups: dict[str, list[int]] = {}
    for i, subject in enumerate(subjects):
        groups.setdefault(str(subject), []).append(i)
    group_indices = [np.asarray(v, dtype=np.int64) for v in groups.values()]
    n_groups = len(group_indices)
    if n_groups < 2:
        return {"valid_replicates": 0, "excluded_replicates": repeats,
                "models": {model: {name: None for name in METRICS} for model in preds},
                "differences": {}}
    rng = np.random.default_rng(seed)
    tracked = {model: {name: [] for name in METRICS} for model in preds}
    diffs: dict[str, dict[str, list[float]]] = {}
    for model in preds:
        for baseline in COMPARATORS:
            if model != baseline and baseline in preds:
                diffs[f"{model}_minus_{baseline}"] = {name: [] for name in METRICS}
    excluded = 0
    for _ in range(repeats):
        chosen = rng.integers(0, n_groups, size=n_groups)
        index = np.concatenate([group_indices[int(i)] for i in chosen])
        yy = y[index]
        if np.unique(yy).size != 2:
            excluded += 1
            continue
        ms = {m: metric_values(yy, np.asarray(preds[m])[index]) for m in preds}
        for m, values in ms.items():
            for metric in METRICS:
                tracked[m][metric].append(float(values[metric]))
        for key, store in diffs.items():
            model, baseline = key.split("_minus_", maxsplit=1)
            for metric in METRICS:
                store[metric].append(float(ms[model][metric]) - float(ms[baseline][metric]))
    def ci(values: Sequence[float]) -> list[float] | None:
        return [float(v) for v in np.percentile(values, [2.5,97.5])] if values else None
    return {"valid_replicates": repeats - excluded, "excluded_replicates": excluded,
            "models": {m: {metric: ci(values) for metric, values in fields.items()}
                       for m,fields in tracked.items()},
            "differences": {key: {metric: ci(values) for metric,values in fields.items()}
                            for key,fields in diffs.items()}}


def evaluate_aggregate(
    stays: Sequence[Any], subjects: Sequence[Any], labels: Sequence[Any],
    predictions: Mapping[str, np.ndarray], subgroup_fields: Mapping[str, np.ndarray],
    fit_tertiles: Sequence[float], *, bootstrap_replicates: int = 2000,
    bootstrap_seed: int = 4242,
) -> dict[str, Any]:
    stays, subjects, labels = validate_population(stays, subjects, labels)
    if set(predictions) != set(ALL_MODELS):
        raise ValueError(f"required models missing or unexpected: expected {sorted(ALL_MODELS)}")
    preds = {name: np.asarray(p, dtype=np.float64).reshape(-1) for name,p in predictions.items()}
    for name,p in preds.items():
        if len(p) != len(stays) or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
            raise ValueError(f"invalid probabilities for {name}")
    subgroups = {"overall": np.ones(len(stays), dtype=bool), **subgroup_masks(subgroup_fields, fit_tertiles)}
    report: dict[str, Any] = {
        "classification": "exploratory_internal_development_not_independent_test",
        "bootstrap": {"method": "paired_subject_clustered_percentile", "replicates": bootstrap_replicates,
                      "seed": bootstrap_seed, "metric_delta": "model_minus_comparator"},
        "groups": {},
    }
    for key,mask in subgroups.items():
        yy = labels[mask]; ss = subjects[mask]
        pp = {name:p[mask] for name,p in preds.items()}
        point = {name: metric_values(yy, p) if len(yy) else {metric: None for metric in METRICS}
                 for name,p in pp.items()}
        diff = {}
        for model in ALL_MODELS:
            for baseline in COMPARATORS:
                if model != baseline:
                    diff[f"{model}_minus_{baseline}"] = {
                        metric: (float(point[model][metric]) - float(point[baseline][metric]))
                        if point[model][metric] is not None and point[baseline][metric] is not None else None
                        for metric in METRICS
                    }
        uncertain = _paired_bootstrap(yy, ss, pp, repeats=bootstrap_replicates, seed=bootstrap_seed)
        report["groups"][key] = {
            "stays": int(len(yy)), "subjects": int(len(set(ss))), "deaths": int(yy.sum()),
            "mortality_prevalence": float(yy.mean()) if len(yy) else None,
            "estimable": bool(len(yy) and len(np.unique(yy)) == 2),
            "metrics": point, "paired_differences": diff,
            "bootstrap": uncertain,
        }
    return report
