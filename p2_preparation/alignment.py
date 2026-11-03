"""Strict stay-level alignment for paired EHR and fusion predictions."""
from __future__ import annotations

import numpy as np
import pandas as pd


KEYS = ("stay_id", "subject_id", "label")


def _validated(frame: pd.DataFrame, probability: str, name: str) -> pd.DataFrame:
    required = set(KEYS + (probability,))
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{name} predictions missing columns: {sorted(missing)}")
    result = frame.loc[:, list(KEYS) + [probability]].copy()
    result["stay_id"] = result["stay_id"].astype(str)
    result["subject_id"] = result["subject_id"].astype(str)
    if result["stay_id"].duplicated().any():
        raise ValueError(f"{name} predictions contain duplicate stay_id values")
    labels = pd.to_numeric(result["label"], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(labels).all() or not np.isin(labels, [0, 1]).all():
        raise ValueError(f"{name} labels must be binary")
    result["label"] = labels.astype(np.int64)
    probabilities = pd.to_numeric(result[probability], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError(f"{name} probabilities must be finite values in [0, 1]")
    result[probability] = probabilities
    return result


def align_prediction_frames(
    ehr_predictions: pd.DataFrame,
    fusion_predictions: pd.DataFrame,
) -> pd.DataFrame:
    """Align paired predictions by stay and verify patient/outcome identity."""
    ehr = _validated(ehr_predictions, "ehr_probability", "EHR")
    fusion = _validated(fusion_predictions, "fusion_probability", "fusion")
    if set(ehr.stay_id) != set(fusion.stay_id):
        only_ehr = sorted(set(ehr.stay_id) - set(fusion.stay_id))[:3]
        only_fusion = sorted(set(fusion.stay_id) - set(ehr.stay_id))[:3]
        raise ValueError(
            f"prediction stay_id sets differ; EHR-only={only_ehr}, fusion-only={only_fusion}"
        )
    ehr = ehr.sort_values("stay_id", kind="stable").reset_index(drop=True)
    fusion = fusion.set_index("stay_id").loc[ehr.stay_id].reset_index()
    if not np.array_equal(ehr.subject_id.to_numpy(), fusion.subject_id.to_numpy()):
        raise ValueError("subject_id mismatch after stay_id alignment")
    if not np.array_equal(ehr.label.to_numpy(), fusion.label.to_numpy()):
        raise ValueError("label mismatch after stay_id alignment")
    return pd.DataFrame({
        "stay_id": ehr.stay_id,
        "subject_id": ehr.subject_id,
        "label": ehr.label,
        "ehr_probability": ehr.ehr_probability,
        "fusion_probability": fusion.fusion_probability,
    })


def validate_paired_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate an already combined paired-prediction frame."""
    left = frame.loc[:, ["stay_id", "subject_id", "label", "ehr_probability"]]
    right = frame.loc[:, ["stay_id", "subject_id", "label", "fusion_probability"]]
    return align_prediction_frames(left, right)
