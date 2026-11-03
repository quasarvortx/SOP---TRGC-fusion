"""Predefined subgroup assignment and descriptive paired analyses."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from p2_preparation.alignment import validate_paired_frame
from p2_preparation.metrics import (
    binary_metrics,
    paired_metric_comparison,
    subject_clustered_bootstrap,
)


@dataclass(frozen=True)
class LockedGroupSpec:
    name: str
    variable: str
    edges: tuple[float, ...]
    labels: tuple[str, ...]
    source_split: str
    selection_method: str
    locked: bool = True


def _validate_group_spec(spec: LockedGroupSpec, evaluation_split: str) -> None:
    if not spec.locked:
        raise ValueError("group definition must be locked before evaluation")
    if len(spec.edges) != len(spec.labels) + 1 or len(spec.labels) < 1:
        raise ValueError("group edges must contain exactly one more value than labels")
    edges = np.asarray(spec.edges, dtype=float)
    if np.isnan(edges).any() or not np.all(np.diff(edges) > 0):
        raise ValueError("group edges must be strictly increasing")
    if not spec.selection_method.strip():
        raise ValueError("group selection_method is required")
    source = spec.source_split.strip().lower()
    evaluation = evaluation_split.strip().lower()
    if "test" in source:
        raise ValueError("group definition must not be selected on test patients")
    if source == evaluation:
        raise ValueError("group definition must be selected away from evaluation patients")


def assign_locked_groups(
    values: np.ndarray,
    spec: LockedGroupSpec,
    *,
    evaluation_split: str,
) -> pd.Series:
    """Apply externally selected numeric edges without refitting quantiles."""
    _validate_group_spec(spec, evaluation_split)
    numeric = np.asarray(values, dtype=float).reshape(-1)
    if not np.isfinite(numeric).all():
        raise ValueError(f"{spec.variable} contains nonfinite values")
    assigned = pd.Series(pd.cut(
        numeric,
        bins=np.asarray(spec.edges, dtype=float),
        labels=list(spec.labels),
        include_lowest=True,
        right=False,
        ordered=True,
    ), name=spec.name)
    if assigned.isna().any():
        raise ValueError(f"{spec.variable} contains values outside locked group edges")
    return assigned


def _one_class_improvement(
    y: np.ndarray,
    ehr: np.ndarray,
    fusion: np.ndarray,
) -> dict[str, float | None]:
    em = binary_metrics(y, ehr)
    fm = binary_metrics(y, fusion)
    return {
        "auroc": None,
        "auprc": None,
        "brier": float(em["brier"] - fm["brier"]),
        "log_loss": float(em["log_loss"] - fm["log_loss"]),
    }


def subgroup_analysis(
    paired_predictions: pd.DataFrame,
    *,
    group_column: str,
    predefined_levels: tuple[str, ...] | list[str] | None = None,
    min_n: int = 20,
    bootstrap_replicates: int = 500,
    seed: int = 12046,
) -> list[dict[str, object]]:
    """Report descriptive paired benefit by predefined group.

    No group boundaries are estimated here. Confidence intervals are omitted
    for empty, undersized, or one-class groups.
    """
    if min_n < 1:
        raise ValueError("min_n must be positive")
    if bootstrap_replicates < 0:
        raise ValueError("bootstrap_replicates must be nonnegative")
    if group_column not in paired_predictions:
        raise ValueError(f"missing predefined subgroup column: {group_column}")
    paired = validate_paired_frame(paired_predictions)
    source = paired_predictions.copy()
    source["stay_id"] = source.stay_id.astype(str)
    group_by_stay = source.set_index("stay_id")[group_column]
    paired[group_column] = group_by_stay.loc[paired.stay_id].to_numpy()
    if paired[group_column].isna().any():
        raise ValueError(f"subgroup column {group_column} contains missing values")
    levels = (
        list(predefined_levels)
        if predefined_levels is not None
        else sorted(paired[group_column].astype(str).unique())
    )
    if len(levels) != len(set(levels)):
        raise ValueError("predefined subgroup levels must be unique")

    output: list[dict[str, object]] = []
    seed_sequence = np.random.SeedSequence(seed).spawn(max(1, len(levels)))
    for level_index, level in enumerate(levels):
        group = paired.loc[paired[group_column].astype(str) == str(level)].copy()
        n = len(group)
        base: dict[str, object] = {
            "group_type": group_column,
            "group": str(level),
            "n": int(n),
            "deaths": int(group.label.sum()) if n else 0,
            "mortality_prevalence": float(group.label.mean()) if n else None,
            "direction": "positive_is_fusion_better",
            "inferential_claim": "none; descriptive subgroup analysis",
        }
        if n == 0:
            output.append({
                **base, "status": "empty", "ehr_metrics": None,
                "fusion_metrics": None, "improvement": None, "uncertainty": None,
            })
            continue
        y = group.label.to_numpy(dtype=np.int64)
        ehr = group.ehr_probability.to_numpy(dtype=float)
        fusion = group.fusion_probability.to_numpy(dtype=float)
        ehr_metrics = binary_metrics(y, ehr)
        fusion_metrics = binary_metrics(y, fusion)
        both_classes = np.unique(y).size == 2
        if both_classes:
            improvement = paired_metric_comparison(group)["improvement"]
        else:
            improvement = _one_class_improvement(y, ehr, fusion)
        status = "small" if n < min_n else ("one_class" if not both_classes else "ok")
        uncertainty: dict[str, object] | None = None
        if status == "ok" and bootstrap_replicates:
            child_seed = int(seed_sequence[level_index].generate_state(1)[0])
            try:
                uncertainty = subject_clustered_bootstrap(
                    group,
                    replicates=bootstrap_replicates,
                    seed=child_seed,
                    min_valid_fraction=0.75,
                )
            except ValueError as exc:
                uncertainty = {"status": "unavailable", "reason": str(exc)}
        output.append({
            **base,
            "status": status,
            "ehr_metrics": ehr_metrics,
            "fusion_metrics": fusion_metrics,
            "improvement": improvement,
            "uncertainty": uncertainty,
        })
    return output
