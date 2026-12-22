"""Data-independent kernels adapted from authenticated final-audit sources.

This module does not discover local artifacts, open clinical databases, load
checkpoints, or emit evidence. It did not produce the historical reports. See
``configs/phase3/final_audit_sources.json`` for source hashes and adaptation
scope.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Iterable, Mapping

import numpy as np
from scipy.stats import rankdata


@dataclass(frozen=True)
class Decision:
    value: float | str | None
    reason: str
    distinct_values: int


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def resolve_canonical(values: Iterable[Any]) -> Decision:
    """Mask disagreements after timestamp and canonical-unit eligibility."""

    clean: set[float | str] = set()
    for value in values:
        if value is None:
            continue
        if isinstance(value, bool):
            raise ValueError("BOOLEAN_VALUE")
        if isinstance(value, (int, float)):
            value = float(value)
            if not math.isfinite(value):
                continue
        elif not isinstance(value, str):
            raise ValueError("UNKNOWN_VALUE_TYPE")
        clean.add(value)
    if not clean:
        return Decision(None, "NO_VALID_MEASUREMENT", 0)
    if len(clean) == 1:
        return Decision(next(iter(clean)), "AGREEMENT", 1)
    return Decision(None, "UNRESOLVED_CONFLICT_MASKED", len(clean))


def fio2(raw: Any, unit: str | None, *, source: str | None = None,
         dict_unit: str | None = None, magnitude_sensitivity: bool = False
         ) -> tuple[float | None, str, bool]:
    """Apply candidate FiO2 policy; this is not an adopted clinical policy."""

    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None, "NONNUMERIC", False
    if not math.isfinite(value):
        return None, "NONNUMERIC", False
    allowed = {"FRACTION", "PERCENT"}
    if unit in allowed and dict_unit in allowed and unit != dict_unit:
        return None, "UNIT_CONFLICT", False
    if unit in allowed:
        resolved_unit = unit
    elif unit is None and dict_unit in allowed:
        resolved_unit = dict_unit
    elif (unit is None and dict_unit is None and magnitude_sensitivity
          and source == "CHARTEVENTS:223835"):
        if 0 < value <= 1:
            resolved_unit = "FRACTION"
        elif 20 <= value <= 100:
            resolved_unit = "PERCENT"
        else:
            return None, "AMBIGUOUS_OR_INVALID_MASKED", False
    else:
        return None, "UNRESOLVED_UNIT", False
    converted = resolved_unit == "PERCENT"
    if converted:
        value /= 100
    if not 0.2 <= value <= 1.1:
        return None, "MASKED_OUTLIER", converted
    if not 0.21 <= value <= 1:
        return min(max(value, 0.21), 1.0), "CLIPPED", converted
    return value, "RETAINED", converted


def replay_monitor(history: Iterable[Mapping[str, Any]]) -> tuple[int, int, float, float]:
    """Replay the authenticated monitor-selection rule on supplied metadata."""

    best_ap = best_auc = -1.0
    best_epoch = bad_epochs = 0
    for expected_epoch, row in enumerate(history, 1):
        auprc, auroc = float(row["monitor_auprc"]), float(row["monitor_auroc"])
        _require(math.isfinite(auprc) and math.isfinite(auroc)
                 and 0 <= auprc <= 1 and 0 <= auroc <= 1
                 and math.isfinite(float(row["fit_loss"])), "MONITOR_RANGE")
        _require(row["epoch"] == expected_epoch and bad_epochs < 6, "EPOCH_ORDER")
        if auprc > best_ap + 1e-6 or (
            abs(auprc - best_ap) <= 1e-6 and auroc > best_auc + 1e-6
        ):
            best_ap, best_auc, best_epoch, bad_epochs = auprc, auroc, expected_epoch, 0
        else:
            bad_epochs += 1
        _require(row["best_epoch"] == best_epoch and row["bad_epochs"] == bad_epochs,
                 "MONITOR_SELECTION")
    return best_epoch, bad_epochs, best_ap, best_auc


def magnitude(raw: Any, paired: Any, scale: Any) -> float | None:
    """Return the clipped standardized proxy magnitude for ten variables."""

    raw_array, pair_array, scale_array = map(np.asarray, (raw, paired, scale))
    _require(raw_array.shape == pair_array.shape == scale_array.shape == (10,)
             and np.isfinite(raw_array).all() and np.isfinite(scale_array).all()
             and (scale_array > 0).all() and np.isin(pair_array, [0, 1]).all(),
             "PROXY_INPUT")
    count = int(pair_array.sum())
    if not count:
        return None
    return float((np.abs(np.clip(raw_array / scale_array, -10, 10)) * pair_array).sum() / count)


def _correlation(x: np.ndarray, y: np.ndarray, rank: bool = False) -> float:
    if rank:
        x, y = rankdata(x), rankdata(y)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def holm(values: Iterable[float]) -> np.ndarray:
    """Return Holm-adjusted p-values in original order."""

    p_values = np.asarray(list(values), dtype=float)
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values))
    adjusted[order] = np.minimum(
        1, np.maximum.accumulate(p_values[order] * np.arange(len(p_values), 0, -1))
    )
    return adjusted


def associations(x: Any, gates: Any, cluster_ids: Any, folds: Any, *, draws: int = 1999
                 ) -> tuple[list[dict[str, Any]], str]:
    """Compute deterministic clustered Pearson/Spearman gate associations."""

    x, gates, cluster_ids, folds = map(np.asarray, (x, gates, cluster_ids, folds))
    fields = ("gamma", "cxr_reliability", "effective", "residual_norm", "gated_residual_norm")
    ids = np.unique(cluster_ids)
    stratified = all(len(np.unique(folds[cluster_ids == item])) == 1 for item in ids)
    groups = (
        [[np.flatnonzero(cluster_ids == item) for item in np.unique(cluster_ids[folds == fold])]
         for fold in np.unique(folds)]
        if stratified else [[np.flatnonzero(cluster_ids == item) for item in ids]]
    )

    def calculate(indices: np.ndarray) -> np.ndarray:
        return np.array([_correlation(x[indices], gates[indices, field], ranked)
                         for field in range(5) for ranked in (False, True)])

    point = calculate(np.arange(len(x)))
    _require(np.isfinite(point).all(), "CONSTANT_PROXY_OR_GATE")
    rng = np.random.default_rng(20261221)
    bootstrap = np.array([
        calculate(np.concatenate([
            group[index] for group in groups
            for index in rng.integers(len(group), size=len(group))
        ])) for _ in range(draws)
    ])
    rows: list[dict[str, Any]] = []
    for index, estimate in enumerate(point):
        samples = bootstrap[:, index]
        samples = samples[np.isfinite(samples)]
        _require(len(samples) >= 0.95 * draws, "BOOTSTRAP_UNSTABLE")
        rows.append({
            "field": fields[index // 2],
            "method": ("pearson", "spearman")[index % 2],
            "estimate": float(estimate),
            "ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
            "centered_bootstrap_p": float(
                (1 + np.sum(np.abs(samples - estimate) >= abs(estimate))) / (len(samples) + 1)
            ),
            "valid_draws": len(samples),
        })
    for row, adjusted in zip(rows, holm(row["centered_bootstrap_p"] for row in rows)):
        row["holm_p"] = float(adjusted)
    return rows, "fold_stratified_subject" if stratified else "global_subject"


def schema_summary(value: Any) -> Any:
    """Describe nested metadata structure without copying list elements."""

    if isinstance(value, dict):
        return {key: schema_summary(item) for key, item in value.items()}
    if isinstance(value, list):
        return {"type": "list", "count": len(value)}
    return type(value).__name__
