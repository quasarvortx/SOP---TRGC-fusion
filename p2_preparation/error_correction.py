"""Patient-level changes from matched EHR-only to fusion predictions."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from p2_preparation.alignment import validate_paired_frame


@dataclass(frozen=True)
class ThresholdSpec:
    value: float
    source_split: str
    selection_method: str
    locked: bool = True


@dataclass(frozen=True)
class ErrorCorrectionResult:
    rows: pd.DataFrame
    summary: dict[str, int | float | str]


def _validate_threshold(spec: ThresholdSpec, evaluation_split: str) -> None:
    if not np.isfinite(spec.value) or not 0 <= spec.value <= 1:
        raise ValueError("threshold must be finite and in [0, 1]")
    if not spec.locked:
        raise ValueError("threshold must be locked before evaluation")
    if not spec.selection_method.strip():
        raise ValueError("threshold selection_method is required")
    source = spec.source_split.strip().lower()
    evaluation = evaluation_split.strip().lower()
    if "test" in source:
        raise ValueError("threshold must not be selected on test patients")
    if source == evaluation:
        raise ValueError("threshold source must be separate from evaluation patients")


def _individual_log_loss(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    clipped = np.clip(p, 1e-7, 1 - 1e-7)
    return -(y * np.log(clipped) + (1 - y) * np.log(1 - clipped))


def error_correction_analysis(
    paired_predictions: pd.DataFrame,
    threshold: ThresholdSpec,
    *,
    evaluation_split: str,
) -> ErrorCorrectionResult:
    """Classify corrections/harms and compute individual score improvements."""
    _validate_threshold(threshold, evaluation_split)
    rows = validate_paired_frame(paired_predictions)
    y = rows.label.to_numpy(dtype=np.int64)
    ehr = rows.ehr_probability.to_numpy(dtype=float)
    fusion = rows.fusion_probability.to_numpy(dtype=float)
    ehr_class = ehr >= threshold.value
    fusion_class = fusion >= threshold.value
    truth = y.astype(bool)
    ehr_correct = ehr_class == truth
    fusion_correct = fusion_class == truth
    ehr_fp = ehr_class & ~truth
    fusion_fp = fusion_class & ~truth
    ehr_fn = ~ehr_class & truth
    fusion_fn = ~fusion_class & truth

    rows["ehr_class"] = ehr_class.astype(np.int8)
    rows["fusion_class"] = fusion_class.astype(np.int8)
    rows["ehr_error_corrected"] = ~ehr_correct & fusion_correct
    rows["ehr_correct_harmed"] = ehr_correct & ~fusion_correct
    rows["false_positive_corrected"] = ehr_fp & ~fusion_fp
    rows["false_positive_introduced"] = ~ehr_fp & fusion_fp
    rows["false_negative_corrected"] = ehr_fn & ~fusion_fn
    rows["false_negative_introduced"] = ~ehr_fn & fusion_fn
    rows["individual_brier_improvement"] = (ehr - y) ** 2 - (fusion - y) ** 2
    rows["individual_log_loss_improvement"] = (
        _individual_log_loss(y, ehr) - _individual_log_loss(y, fusion)
    )

    summary: dict[str, int | float | str] = {
        "n": len(rows),
        "threshold": float(threshold.value),
        "threshold_source_split": threshold.source_split,
        "threshold_selection_method": threshold.selection_method,
        "ehr_errors_corrected": int(rows.ehr_error_corrected.sum()),
        "ehr_correct_harmed": int(rows.ehr_correct_harmed.sum()),
        "false_positives_corrected": int(rows.false_positive_corrected.sum()),
        "false_positives_introduced": int(rows.false_positive_introduced.sum()),
        "false_negatives_corrected": int(rows.false_negative_corrected.sum()),
        "false_negatives_introduced": int(rows.false_negative_introduced.sum()),
        "mean_individual_brier_improvement": float(rows.individual_brier_improvement.mean()),
        "mean_individual_log_loss_improvement": float(rows.individual_log_loss_improvement.mean()),
    }
    return ErrorCorrectionResult(rows=rows, summary=summary)
