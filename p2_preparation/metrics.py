"""Paired incremental-benefit metrics and subject-clustered uncertainty."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

from p2_preparation.alignment import validate_paired_frame


METRICS = ("auroc", "auprc", "brier", "log_loss")


def binary_metrics(y: np.ndarray, probability: np.ndarray) -> dict[str, float | None]:
    labels = np.asarray(y, dtype=np.int64).reshape(-1)
    prediction = np.asarray(probability, dtype=float).reshape(-1)
    if len(labels) == 0 or len(labels) != len(prediction):
        raise ValueError("labels and probabilities must be nonempty aligned vectors")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("labels must be binary")
    if not np.isfinite(prediction).all() or np.any((prediction < 0) | (prediction > 1)):
        raise ValueError("probabilities must be finite values in [0, 1]")
    clipped = np.clip(prediction, 1e-7, 1 - 1e-7)
    discrimination_available = np.unique(labels).size == 2
    return {
        "auroc": float(roc_auc_score(labels, prediction)) if discrimination_available else None,
        "auprc": float(average_precision_score(labels, prediction)) if discrimination_available else None,
        "brier": float(brier_score_loss(labels, prediction)),
        "log_loss": float(log_loss(labels, clipped, labels=[0, 1])),
    }


def _comparison_arrays(
    y: np.ndarray,
    ehr: np.ndarray,
    fusion: np.ndarray,
) -> dict[str, object]:
    ehr_metrics = binary_metrics(y, ehr)
    fusion_metrics = binary_metrics(y, fusion)
    if ehr_metrics["auroc"] is None or fusion_metrics["auroc"] is None:
        raise ValueError("paired discrimination metrics require both outcome classes")
    improvement = {
        "auroc": float(fusion_metrics["auroc"] - ehr_metrics["auroc"]),
        "auprc": float(fusion_metrics["auprc"] - ehr_metrics["auprc"]),
        "brier": float(ehr_metrics["brier"] - fusion_metrics["brier"]),
        "log_loss": float(ehr_metrics["log_loss"] - fusion_metrics["log_loss"]),
    }
    return {
        "ehr": ehr_metrics,
        "fusion": fusion_metrics,
        "improvement": improvement,
        "direction": "positive_is_fusion_better",
    }


def paired_metric_comparison(paired_predictions: pd.DataFrame) -> dict[str, object]:
    """Compare paired models using a consistent positive-is-better direction."""
    frame = validate_paired_frame(paired_predictions)
    return _comparison_arrays(
        frame.label.to_numpy(dtype=np.int64),
        frame.ehr_probability.to_numpy(dtype=float),
        frame.fusion_probability.to_numpy(dtype=float),
    )


def draw_subject_cluster_indices(
    subject_ids: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample subjects with replacement and include all stays per draw."""
    subjects = np.asarray(subject_ids).astype(str).reshape(-1)
    if len(subjects) == 0:
        raise ValueError("subject_ids must not be empty")
    unique = np.unique(subjects)
    locations = {subject: np.flatnonzero(subjects == subject) for subject in unique}
    selected_subjects = rng.choice(unique, size=len(unique), replace=True)
    return np.concatenate([locations[subject] for subject in selected_subjects]).astype(np.int64)


def subject_clustered_bootstrap(
    paired_predictions: pd.DataFrame,
    *,
    replicates: int,
    seed: int,
    confidence: float = 0.95,
    min_valid_fraction: float = 0.8,
) -> dict[str, object]:
    """Percentile CIs for paired improvements after resampling subjects."""
    if replicates < 1:
        raise ValueError("replicates must be positive")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one")
    if not 0 < min_valid_fraction <= 1:
        raise ValueError("min_valid_fraction must be in (0, 1]")
    frame = validate_paired_frame(paired_predictions)
    point = paired_metric_comparison(frame)
    y = frame.label.to_numpy(dtype=np.int64)
    ehr = frame.ehr_probability.to_numpy(dtype=float)
    fusion = frame.fusion_probability.to_numpy(dtype=float)
    subjects = frame.subject_id.to_numpy(dtype=str)
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {metric: [] for metric in METRICS}
    for _ in range(replicates):
        selected = draw_subject_cluster_indices(subjects, rng)
        if np.unique(y[selected]).size < 2:
            continue
        values = _comparison_arrays(y[selected], ehr[selected], fusion[selected])["improvement"]
        for metric in METRICS:
            samples[metric].append(float(values[metric]))
    valid = len(samples["auroc"])
    required = math.ceil(replicates * min_valid_fraction)
    if valid < required:
        raise ValueError(
            f"only {valid}/{replicates} subject bootstrap replicates contained both classes; "
            f"at least {required} required"
        )
    alpha = (1 - confidence) / 2
    intervals = {}
    for metric in METRICS:
        low, high = np.quantile(samples[metric], [alpha, 1 - alpha])
        intervals[metric] = {
            "low": float(low),
            "high": float(high),
            "confidence": float(confidence),
            "direction": "positive_is_fusion_better",
        }
    return {
        "method": "paired_subject_cluster_percentile_bootstrap",
        "seed": int(seed),
        "requested_replicates": int(replicates),
        "valid_replicates": int(valid),
        "point": point,
        "intervals": intervals,
        "limitations": (
            "Intervals quantify subject-resampling uncertainty only; they do not account "
            "for model selection or dataset shift."
        ),
    }
