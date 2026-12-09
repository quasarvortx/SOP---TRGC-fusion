"""Deterministic, provenance-bound calibration for p5-clean-v1 successors.

The implementation accepts calibration-role raw logits only.  It stores no
patient identifiers: ordered calibration records and labels are represented by
cryptographic hashes in the public artifact.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from p5.hashing import canonical_hash, ordered_string_hash, seal_record, verify_record_seal


CALIBRATOR_VERSION = "p5-positive-affine-platt-v1"


def _is_sha256(value: Any) -> bool:
    text = str(value).lower()
    return len(text) == 64 and all(c in "0123456789abcdef" for c in text)


def _one_dimensional(values: Sequence[Any], *, name: str, dtype: Any = None) -> np.ndarray:
    array = np.asarray(values, dtype=dtype).reshape(-1)
    if len(array) < 1:
        raise ValueError(f"P5 calibration {name} is empty")
    return array


def raw_probabilities(raw_logits: Sequence[Any]) -> np.ndarray:
    logits = np.asarray(raw_logits, dtype=np.float64).reshape(-1)
    if not np.isfinite(logits).all():
        raise ValueError("P5 raw logits must be finite")
    return expit(logits)


@dataclass(frozen=True)
class PlattCalibrator:
    slope: float
    intercept: float
    metadata: dict[str, Any]
    optimization: dict[str, Any]

    def transform_logits(self, raw_logits: Sequence[Any]) -> np.ndarray:
        logits = np.asarray(raw_logits, dtype=np.float64).reshape(-1)
        if not np.isfinite(logits).all():
            raise ValueError("P5 raw logits must be finite")
        transformed = self.slope * logits + self.intercept
        if not np.isfinite(transformed).all():
            raise ValueError("P5 calibrated logits are nonfinite")
        return transformed

    def predict_proba(self, raw_logits: Sequence[Any]) -> np.ndarray:
        return expit(self.transform_logits(raw_logits))

    def to_record(self) -> dict[str, Any]:
        return seal_record({
            "calibrator_version": CALIBRATOR_VERSION,
            "method": "positive_slope_affine_platt",
            "slope": float(self.slope),
            "intercept": float(self.intercept),
            "metadata": dict(self.metadata),
            "optimization": dict(self.optimization),
        })


def _canonical_calibration_rows(
    logits: np.ndarray,
    labels: np.ndarray,
    subjects: np.ndarray,
    stays: np.ndarray,
    roles: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    order = np.lexsort((stays.astype(str), subjects.astype(str)))
    x, y = logits[order], labels[order]
    u, v, r = subjects[order].astype(str), stays[order].astype(str), roles[order].astype(str)
    rows = [
        {
            "subject_id": str(subject), "stay_id": str(stay),
            "label": int(label), "raw_logit": float(logit), "role": str(role),
        }
        for logit, label, subject, stay, role in zip(x, y, u, v, r, strict=True)
    ]
    return x, y, u, v, r, rows


def fit_positive_slope_platt(
    raw_logits: Sequence[Any],
    labels: Sequence[Any],
    subject_ids: Sequence[Any],
    stay_ids: Sequence[Any],
    *,
    roles: Sequence[Any],
    expected_calibration_subject_hash: str,
    forbidden_subject_ids: Iterable[Any],
    raw_checkpoint_sha256: str,
    role_manifest_sha256: str,
    split_fingerprint: str,
    configuration_sha256: str,
    code_sha256: str,
    max_iterations: int = 1000,
    tolerance: float = 1e-12,
) -> PlattCalibrator:
    """Fit positive-slope affine Platt scaling using subject-equal log loss."""
    logits = _one_dimensional(raw_logits, name="logits", dtype=np.float64)
    y = _one_dimensional(labels, name="labels", dtype=np.int64)
    subjects = _one_dimensional(subject_ids, name="subjects").astype(str)
    stays = _one_dimensional(stay_ids, name="stays").astype(str)
    role_values = _one_dimensional(roles, name="roles").astype(str)
    n = len(logits)
    if any(len(value) != n for value in (y, subjects, stays, role_values)):
        raise ValueError("P5 calibration records are unaligned")
    if not np.isfinite(logits).all():
        raise ValueError("P5 raw logits must be finite")
    if not np.isin(y, [0, 1]).all() or np.unique(y).size != 2:
        raise ValueError("P5 calibration requires both outcome classes")
    if len(set(stays)) != n or any(not token.strip() for token in subjects) or any(
        not token.strip() for token in stays
    ):
        raise ValueError("P5 calibration stay/subject identifiers are blank or duplicated")
    if not np.all(role_values == "calibration"):
        raise ValueError("P5 calibrator may fit only the calibration role")
    forbidden = {str(value) for value in forbidden_subject_ids}
    if forbidden & set(subjects):
        raise ValueError("P5 calibration has forbidden subject overlap")
    actual_subject_hash = ordered_string_hash(subjects)
    if actual_subject_hash != expected_calibration_subject_hash:
        raise ValueError("P5 calibration subject-set hash mismatch")
    hashes = {
        "raw_checkpoint_sha256": raw_checkpoint_sha256,
        "role_manifest_sha256": role_manifest_sha256,
        "split_fingerprint": split_fingerprint,
        "configuration_sha256": configuration_sha256,
        "code_sha256": code_sha256,
    }
    if any(not _is_sha256(value) for value in hashes.values()):
        raise ValueError("P5 calibration provenance contains an invalid SHA-256")
    if max_iterations < 1 or tolerance <= 0:
        raise ValueError("P5 calibration optimizer settings are invalid")

    logits, y, subjects, stays, role_values, rows = _canonical_calibration_rows(
        logits, y, subjects, stays, role_values,
    )
    unique, counts = np.unique(subjects, return_counts=True)
    counts_by_subject = dict(zip(unique.tolist(), counts.tolist(), strict=True))
    weights = np.asarray([1.0 / counts_by_subject[subject] for subject in subjects], dtype=np.float64)
    denominator = float(weights.sum())

    def objective(parameters: np.ndarray) -> tuple[float, np.ndarray]:
        slope, intercept = float(parameters[0]), float(parameters[1])
        z = slope * logits + intercept
        losses = np.logaddexp(0.0, z) - y * z
        residual = expit(z) - y
        value = float(np.dot(weights, losses) / denominator)
        gradient = np.asarray([
            np.dot(weights, residual * logits) / denominator,
            np.dot(weights, residual) / denominator,
        ], dtype=np.float64)
        return value, gradient

    result = minimize(
        objective,
        x0=np.asarray([1.0, 0.0], dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=((1e-8, None), (None, None)),
        options={"maxiter": int(max_iterations), "ftol": float(tolerance), "gtol": float(tolerance)},
    )
    if not result.success or not np.isfinite(result.x).all() or float(result.x[0]) <= 0:
        raise RuntimeError(f"P5 Platt calibration failed: {result.message}")
    metadata = {
        **hashes,
        "calibration_subject_hash": actual_subject_hash,
        "ordered_calibration_records_sha256": canonical_hash(rows),
        "ordered_calibration_labels_sha256": canonical_hash(y.astype(int).tolist()),
        "record_count": int(n),
        "subject_count": int(len(unique)),
        "objective": "unweighted_binary_log_loss",
        "sample_weighting": "equal_total_weight_per_subject",
        "fit_role": "calibration",
        "outer_evaluation_accessed": False,
        "historical_validation_accessed": False,
        "historical_test_accessed": False,
    }
    optimization = {
        "optimizer": "scipy_lbfgsb",
        "converged": True,
        "iterations": int(result.nit),
        "function_evaluations": int(result.nfev),
        "objective_value": float(result.fun),
        "max_iterations": int(max_iterations),
        "tolerance": float(tolerance),
    }
    return PlattCalibrator(float(result.x[0]), float(result.x[1]), metadata, optimization)


def load_calibrator(
    path: str | Path,
    *,
    expected_metadata: Mapping[str, Any] | None = None,
) -> PlattCalibrator:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"P5 calibrator artifact is missing: {source}")
    record = json.loads(source.read_text(encoding="utf-8"))
    verify_record_seal(record, label="P5 calibrator artifact")
    if record.get("calibrator_version") != CALIBRATOR_VERSION:
        raise ValueError("P5 calibrator version is incompatible")
    slope, intercept = float(record.get("slope", np.nan)), float(record.get("intercept", np.nan))
    if not np.isfinite([slope, intercept]).all() or slope <= 0:
        raise ValueError("P5 calibrator parameters are invalid")
    metadata = record.get("metadata")
    optimization = record.get("optimization")
    if not isinstance(metadata, dict) or not isinstance(optimization, dict):
        raise ValueError("P5 calibrator metadata is incomplete")
    if expected_metadata is not None and metadata != dict(expected_metadata):
        raise ValueError("P5 calibrator metadata mismatch")
    return PlattCalibrator(slope, intercept, metadata, optimization)


def _atomic_json(record: Mapping[str, Any], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, destination)


def fit_or_resume_calibrator(
    path: str | Path,
    *,
    calibrator: PlattCalibrator,
    resume: bool,
) -> PlattCalibrator:
    destination = Path(path)
    if destination.exists():
        if not resume:
            raise FileExistsError(f"P5 calibrator already exists: {destination}")
        return load_calibrator(destination, expected_metadata=calibrator.metadata)
    if resume:
        raise FileNotFoundError(f"P5 calibrator resume artifact is missing: {destination}")
    _atomic_json(calibrator.to_record(), destination)
    return calibrator

