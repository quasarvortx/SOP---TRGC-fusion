"""Interpretable pre/post-CXR clinical-change features for P4."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from p1r.ehr import VARIABLES, clean_episode
from p4.v2_protocol import canonical_hash


CLINICAL_CHANGE_FEATURE_VERSION = "p4-clinical-change-v1-pending-clinical-approval"
PRIMARY_CHANGE_VARIABLES = (
    "Diastolic blood pressure",
    "Fraction inspired oxygen",
    "Glascow coma scale total",
    "Glucose",
    "Heart Rate",
    "Mean blood pressure",
    "Oxygen saturation",
    "Respiratory rate",
    "Systolic blood pressure",
    "Temperature",
)


@dataclass(frozen=True)
class RawClinicalChange:
    variable_names: tuple[str, ...]
    pre_values: np.ndarray
    post_values: np.ndarray
    pre_available: np.ndarray
    post_available: np.ndarray
    post_observation_count: int
    post_variable_count: int
    excluded_out_of_window_rows: int


@dataclass(frozen=True)
class ClinicalChangeFeatures:
    variable_names: tuple[str, ...]
    pre_values: np.ndarray
    post_values: np.ndarray
    pre_available: np.ndarray
    post_available: np.ndarray
    pair_mask: np.ndarray
    signed_raw: np.ndarray
    signed_standardized: np.ndarray
    absolute_standardized: np.ndarray
    change_magnitude: float
    change_coverage: float
    post_observation_count: float
    post_variable_count: float
    change_available: float


def _last_values(frame: pd.DataFrame, variables: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    values = np.zeros(len(variables), dtype=np.float32)
    available = np.zeros(len(variables), dtype=np.float32)
    for index, variable in enumerate(variables):
        observed = frame.loc[frame[variable].notna(), variable]
        if len(observed):
            values[index] = float(observed.iloc[-1])
            available[index] = 1.0
    return values, available


def extract_raw_clinical_change(
    episode: pd.DataFrame,
    *,
    cxr_hour: float,
    variables: Sequence[str] = PRIMARY_CHANGE_VARIABLES,
) -> RawClinicalChange:
    """Extract last pre/post values using only information available by hour 48."""
    if not np.isfinite(cxr_hour) or not 0.0 <= float(cxr_hour) <= 48.0:
        raise ValueError("CXR hour must lie within [0,48]")
    names = tuple(str(value) for value in variables)
    if len(names) == 0 or len(set(names)) != len(names) or not set(names).issubset(VARIABLES):
        raise ValueError("clinical-change variable list is invalid")
    if "Hours" not in episode:
        raise ValueError("episode is missing Hours")
    hours = pd.to_numeric(episode["Hours"], errors="coerce")
    in_window = hours.notna() & hours.between(0.0, 48.0, inclusive="both")
    excluded = int((hours.notna() & ~in_window).sum())
    window = episode.loc[in_window].copy()
    if window.empty:
        cleaned = pd.DataFrame(columns=["Hours", *VARIABLES])
    else:
        cleaned, _ = clean_episode(window)
        cleaned = cleaned.sort_values("Hours")
        combined = []
        for timestamp, group in cleaned.groupby("Hours", sort=True):
            row: dict[str, Any] = {"Hours": float(timestamp)}
            for variable in VARIABLES:
                observed = group[variable].dropna()
                row[variable] = observed.iloc[-1] if len(observed) else np.nan
            combined.append(row)
        cleaned = pd.DataFrame(combined)
    pre = cleaned.loc[cleaned.Hours <= float(cxr_hour)] if len(cleaned) else cleaned
    post = cleaned.loc[(cleaned.Hours > float(cxr_hour)) & (cleaned.Hours <= 48.0)] if len(cleaned) else cleaned
    pre_values, pre_available = _last_values(pre, names)
    post_values, post_available = _last_values(post, names)
    if len(post):
        post_observation_count = int(post[list(names)].notna().any(axis=1).sum())
        post_variable_count = int(post[list(names)].notna().any(axis=0).sum())
    else:
        post_observation_count = post_variable_count = 0
    return RawClinicalChange(
        names, pre_values, post_values, pre_available, post_available,
        post_observation_count, post_variable_count, excluded,
    )


def fit_clinical_change_scaler(
    fit_records: Sequence[RawClinicalChange],
    numeric_stats: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    if not fit_records:
        raise ValueError("clinical-change scaler requires fit records")
    names = fit_records[0].variable_names
    if any(record.variable_names != names for record in fit_records):
        raise ValueError("clinical-change variable versions differ across fit records")
    scales = []
    for name in names:
        std = float(numeric_stats.get(name, {}).get("std", np.nan))
        if not np.isfinite(std) or std <= 0.0:
            raise ValueError(f"invalid fit-derived numeric standard deviation for {name}")
        scales.append(std)
    observation_counts = np.asarray([record.post_observation_count for record in fit_records], dtype=float)
    variable_counts = np.asarray([record.post_variable_count for record in fit_records], dtype=float)

    def stats(values: np.ndarray) -> dict[str, float]:
        std = float(values.std())
        return {"mean": float(values.mean()), "std": std if std >= 1e-8 else 1.0}

    magnitudes = []
    scale_array = np.asarray(scales, dtype=float)
    for record in fit_records:
        pair = (record.pre_available > 0.5) & (record.post_available > 0.5)
        if pair.any():
            magnitudes.append(float(np.mean(np.abs((record.post_values[pair] - record.pre_values[pair]) / scale_array[pair]))))
    thresholds = np.quantile(magnitudes, [1 / 3, 2 / 3]).tolist() if magnitudes else [0.0, 0.0]
    scaler = {
        "feature_version": CLINICAL_CHANGE_FEATURE_VERSION,
        "variable_names": list(names),
        "fit_roles": ["fit"],
        "numeric_std": [float(value) for value in scales],
        "post_observation_count": stats(observation_counts),
        "post_variable_count": stats(variable_counts),
        "change_magnitude_tertiles": [float(value) for value in thresholds],
        "clip": 10.0,
    }
    scaler["scaler_hash"] = canonical_hash(scaler)
    return scaler


def transform_clinical_change(
    raw: RawClinicalChange,
    scaler: Mapping[str, Any],
) -> ClinicalChangeFeatures:
    if scaler.get("feature_version") != CLINICAL_CHANGE_FEATURE_VERSION:
        raise ValueError("clinical-change feature version mismatch")
    if tuple(scaler.get("variable_names", ())) != raw.variable_names:
        raise ValueError("clinical-change variable list mismatch")
    expected_hash = dict(scaler)
    recorded_hash = expected_hash.pop("scaler_hash", None)
    if canonical_hash(expected_hash) != recorded_hash:
        raise ValueError("clinical-change scaler hash mismatch")
    scale = np.asarray(scaler["numeric_std"], dtype=np.float32)
    pair = (raw.pre_available * raw.post_available).astype(np.float32)
    signed_raw = (raw.post_values - raw.pre_values) * pair
    signed = np.clip(signed_raw / scale, -float(scaler["clip"]), float(scaler["clip"])) * pair
    absolute = np.abs(signed)
    count = int(pair.sum())
    magnitude = float(absolute.sum() / count) if count else 0.0

    def standardized(value: float, name: str) -> float:
        params = scaler[name]
        return float(np.clip((value - float(params["mean"])) / float(params["std"]), -10.0, 10.0))

    return ClinicalChangeFeatures(
        raw.variable_names,
        raw.pre_values.copy(), raw.post_values.copy(),
        raw.pre_available.copy(), raw.post_available.copy(), pair,
        signed_raw.astype(np.float32), signed.astype(np.float32), absolute.astype(np.float32),
        magnitude, float(count / len(pair)),
        standardized(raw.post_observation_count, "post_observation_count"),
        standardized(raw.post_variable_count, "post_variable_count"),
        float(count > 0),
    )

