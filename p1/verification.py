"""Pure rules shared by the P1 audit and future training guards."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


OBSERVATION_HOURS = 48.0


def within_observation_window(hours: Any, cutoff: float = OBSERVATION_HOURS):
    """Return membership in the closed observation interval ``[0, cutoff]``."""
    values = np.asarray(hours, dtype=float)
    return np.isfinite(values) & (values >= 0.0) & (values <= float(cutoff))


def outcome_eligibility(
    *,
    intime: Any,
    icu_outtime: Any,
    dischtime: Any,
    deathtime: Any,
    cutoff_hours: float = OBSERVATION_HOURS,
) -> dict[str, Any]:
    """Classify whether the 48-hour prediction precedes known terminal events."""
    admission = pd.Timestamp(intime)
    prediction_time = admission + pd.Timedelta(hours=float(cutoff_hours))
    events = (
        ("death_at_or_before_prediction", deathtime),
        ("discharge_at_or_before_prediction", dischtime),
        ("icu_end_at_or_before_prediction", icu_outtime),
    )
    for reason, raw_time in events:
        timestamp = pd.to_datetime(raw_time, errors="coerce")
        if not pd.isna(timestamp) and timestamp <= prediction_time:
            return {
                "eligible": False,
                "reason": reason,
                "prediction_time": prediction_time,
            }
    return {
        "eligible": True,
        "reason": "eligible",
        "prediction_time": prediction_time,
    }


def assert_nonnegative_loss(value: Any, tolerance: float = 1e-7) -> float:
    """Fail closed when a mathematically nonnegative objective is invalid."""
    if hasattr(value, "detach"):
        numeric = float(value.detach().cpu())
    else:
        numeric = float(value)
    if not np.isfinite(numeric):
        raise FloatingPointError(f"non-finite training objective: {numeric}")
    if numeric < -abs(float(tolerance)):
        raise FloatingPointError(f"negative training objective: {numeric}")
    return numeric


def positive_class_weight(labels: Any) -> float:
    """Return negatives/positives from the label array's sample dimension."""
    values = np.asarray(labels)
    if values.ndim != 1 or values.size == 0 or not np.isin(values, (0, 1)).all():
        raise ValueError("class-weight labels must be a nonempty binary vector")
    positives = int(values.sum())
    negatives = int(values.size - positives)
    if positives == 0 or negatives == 0:
        raise ValueError("class-weight labels must contain both binary classes")
    return float(negatives / positives)


def assign_development_folds(
    cohort: pd.DataFrame,
    *,
    n_splits: int = 5,
    seed: int = 1401,
) -> pd.DataFrame:
    """Return deterministic subject-grouped, label-stratified fold assignments."""
    required = {"stay_id", "subject_id", "label"}
    missing = required - set(cohort.columns)
    if missing:
        raise ValueError(f"missing fold columns: {sorted(missing)}")
    result = cohort.copy().reset_index(drop=True)
    if result.empty or not result.stay_id.astype(str).is_unique:
        raise ValueError("development cohort must contain unique stays")
    labels = pd.to_numeric(result.label, errors="coerce")
    if labels.isna().any() or not labels.isin((0, 1)).all():
        raise ValueError("development labels must be binary")
    groups = result.subject_id.astype(str)
    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed,
    )
    assignments = np.full(len(result), -1, dtype=np.int64)
    for fold, (_, holdout) in enumerate(splitter.split(result, labels, groups)):
        assignments[holdout] = fold
    if (assignments < 0).any():
        raise AssertionError("at least one training stay was not assigned")
    result["fold"] = assignments
    if result.assign(subject_id=groups).groupby("subject_id").fold.nunique().max() != 1:
        raise AssertionError("a subject was assigned to multiple folds")
    return result
