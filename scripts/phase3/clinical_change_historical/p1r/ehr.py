"""Shared repaired EHR cleaning, fitting, and event-cache encoding."""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch


PIPELINE_VERSION = "p1r-v1"
OBSERVATION_HOURS = 48.0

VARIABLES = [
    "Capillary refill rate",
    "Diastolic blood pressure",
    "Fraction inspired oxygen",
    "Glascow coma scale eye opening",
    "Glascow coma scale motor response",
    "Glascow coma scale total",
    "Glascow coma scale verbal response",
    "Glucose",
    "Heart Rate",
    "Height",
    "Mean blood pressure",
    "Oxygen saturation",
    "Respiratory rate",
    "Systolic blood pressure",
    "Temperature",
    "Weight",
    "pH",
]
CATEGORICAL = {
    "Capillary refill rate",
    "Glascow coma scale eye opening",
    "Glascow coma scale motor response",
    "Glascow coma scale verbal response",
}
NUMERIC = tuple(variable for variable in VARIABLES if variable not in CATEGORICAL)

# OUTLIER_LOW, VALID_LOW, VALID_HIGH, OUTLIER_HIGH. These are copied from
# MedMod's checked-in mimic3benchmark/resources/variable_ranges.csv.
MEDMOD_RANGES = {
    "Diastolic blood pressure": (0.0, 0.0, 375.0, 375.0),
    "Fraction inspired oxygen": (0.2, 0.21, 1.0, 1.1),
    "Glascow coma scale total": (3.0, 3.0, 15.0, 15.0),
    "Glucose": (0.0, 33.0, 2000.0, 2200.0),
    "Heart Rate": (0.0, 0.0, 350.0, 390.0),
    "Height": (0.0, 0.0, 240.0, 275.0),
    "Mean blood pressure": (0.0, 14.0, 330.0, 375.0),
    "Oxygen saturation": (0.0, 0.0, 100.0, 150.0),
    "Respiratory rate": (0.0, 0.0, 300.0, 330.0),
    "Systolic blood pressure": (0.0, 0.0, 375.0, 375.0),
    "Temperature": (14.2, 26.0, 45.0, 47.0),
    "Weight": (0.0, 0.0, 250.0, 250.0),
    "pH": (6.3, 6.3, 8.4, 10.0),
}
EXPECTED_UNITS = {
    "Diastolic blood pressure": "mmHg",
    "Fraction inspired oxygen": "fraction",
    "Glucose": "mg/dL",
    "Heart Rate": "beats/min",
    "Height": "cm",
    "Mean blood pressure": "mmHg",
    "Oxygen saturation": "percent",
    "Respiratory rate": "breaths/min",
    "Systolic blood pressure": "mmHg",
    "Temperature": "Celsius",
    "Weight": "kg",
    "pH": "dimensionless (benchmark channel; specimen unavailable)",
}


def _empty_audit() -> dict[str, int]:
    return {
        "observed_raw": 0,
        "unit_converted": 0,
        "masked_outlier": 0,
        "clipped_valid_range": 0,
        "observed_clean": 0,
    }


def clean_episode(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict[str, int]]]:
    """Normalize supported units, then apply the official MedMod ranges.

    No row is dropped here. A value outside the OUTLIER interval becomes
    missing; a value inside OUTLIER but outside VALID is clipped to VALID,
    matching ``remove_outliers_for_variable`` in the upstream extractor.
    """
    missing = {"Hours", *VARIABLES} - set(frame.columns)
    if missing:
        raise ValueError(f"episode is missing columns: {sorted(missing)}")
    cleaned = frame.copy(deep=True)
    cleaned["Hours"] = pd.to_numeric(cleaned["Hours"], errors="coerce")
    audit: dict[str, dict[str, int]] = {}

    for variable in NUMERIC:
        values = pd.to_numeric(cleaned[variable], errors="coerce").astype(float)
        info = _empty_audit()
        info["observed_raw"] = int(values.notna().sum())

        if variable == "Fraction inspired oxygen":
            converted = values.notna() & values.gt(1.0)
            values.loc[converted] = values.loc[converted] / 100.0
            info["unit_converted"] = int(converted.sum())
        elif variable == "Oxygen saturation":
            converted = values.notna() & values.gt(0.0) & values.le(1.0)
            values.loc[converted] = values.loc[converted] * 100.0
            info["unit_converted"] = int(converted.sum())
        elif variable == "Temperature":
            # Only values in a plausible Fahrenheit interval are converted;
            # enormous sentinels are masked by the range rule below.
            converted = values.notna() & values.ge(79.0) & values.le(120.0)
            values.loc[converted] = (values.loc[converted] - 32.0) * 5.0 / 9.0
            info["unit_converted"] = int(converted.sum())

        outlier_low, valid_low, valid_high, outlier_high = MEDMOD_RANGES[variable]
        outlier = values.notna() & (values.lt(outlier_low) | values.gt(outlier_high))
        info["masked_outlier"] = int(outlier.sum())
        values.loc[outlier] = np.nan
        clip_low = values.notna() & values.lt(valid_low)
        clip_high = values.notna() & values.gt(valid_high)
        info["clipped_valid_range"] = int((clip_low | clip_high).sum())
        values.loc[clip_low] = valid_low
        values.loc[clip_high] = valid_high
        info["observed_clean"] = int(values.notna().sum())
        cleaned[variable] = values
        audit[variable] = info

    for variable in CATEGORICAL:
        info = _empty_audit()
        info["observed_raw"] = int(cleaned[variable].notna().sum())
        info["observed_clean"] = info["observed_raw"]
        audit[variable] = info

    if len(cleaned) != len(frame):
        raise AssertionError("EHR cleaning unexpectedly removed rows")
    return cleaned, audit


def _window(frame: pd.DataFrame) -> pd.DataFrame:
    hours = pd.to_numeric(frame["Hours"], errors="coerce")
    return frame.loc[hours.notna() & hours.between(0.0, OBSERVATION_HOURS, inclusive="both")].copy()


def fit_preprocessor(
    manifest: pd.DataFrame,
    *,
    episode_loader: Callable[[Any], pd.DataFrame] = pd.read_csv,
) -> dict[str, Any]:
    """Fit z-score statistics and categorical vocabularies on train only."""
    required = {"split", "stay_id", "ehr_path"}
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f"manifest is missing preprocessing columns: {sorted(missing)}")
    train = manifest.loc[manifest.split.eq("train")]
    if train.empty:
        raise ValueError("cannot fit preprocessing without repaired training stays")

    numeric_values: dict[str, list[np.ndarray]] = {name: [] for name in NUMERIC}
    categorical_values: dict[str, set[str]] = {name: set() for name in CATEGORICAL}
    cleaning_totals: dict[str, dict[str, int]] = {
        name: defaultdict(int) for name in VARIABLES
    }
    rows_in_window = 0
    for row in train.itertuples(index=False):
        raw = episode_loader(row.ehr_path)
        cleaned, audit = clean_episode(_window(raw))
        rows_in_window += len(cleaned)
        for variable in VARIABLES:
            for key, count in audit[variable].items():
                cleaning_totals[variable][key] += int(count)
            if variable in CATEGORICAL:
                categorical_values[variable].update(
                    cleaned[variable].dropna().astype(str).str.strip().tolist()
                )
            else:
                observed = cleaned[variable].dropna().to_numpy(dtype=np.float64)
                if len(observed):
                    numeric_values[variable].append(observed)

    stats: dict[str, dict[str, float | int]] = {}
    for variable in NUMERIC:
        arrays = numeric_values[variable]
        values = np.concatenate(arrays) if arrays else np.array([], dtype=np.float64)
        if len(values):
            mean = float(values.mean())
            std = float(values.std())
            if std < 1e-8:
                std = 1.0
        else:
            mean, std = 0.0, 1.0
        stats[variable] = {"mean": mean, "std": std, "count": int(len(values))}

    vocab = {
        variable: {value: index + 1 for index, value in enumerate(sorted(values))}
        for variable, values in categorical_values.items()
    }
    return {
        "pipeline_version": PIPELINE_VERSION,
        "variables": VARIABLES,
        "categorical_variables": sorted(CATEGORICAL),
        "numeric_stats": stats,
        "categorical_vocab": vocab,
        "expected_units": EXPECTED_UNITS,
        "range_policy": "MedMod variable_ranges.csv: outliers->missing, valid-range edges->clip",
        "normalization": "repaired_train_only_zscore_then_clip_10",
        "fit_split": "train",
        "fit_stays": int(len(train)),
        "fit_rows_within_48h": int(rows_in_window),
        "observation_window": OBSERVATION_HOURS,
        "cleaning_counts": {
            variable: dict(counts) for variable, counts in cleaning_totals.items()
        },
    }


def _encode_numeric(variable: str, value: Any, fitted: dict[str, Any]) -> float:
    if pd.isna(value):
        return 0.0
    stats = fitted["numeric_stats"][variable]
    return float(np.clip((float(value) - stats["mean"]) / stats["std"], -10.0, 10.0))


def build_stay(
    row: pd.Series,
    fitted: dict[str, Any],
    *,
    episode_loader: Callable[[Any], pd.DataFrame] = pd.read_csv,
) -> dict[str, Any]:
    """Build one model-ready stay using the exact cleaning used during fit."""
    if fitted.get("pipeline_version") != PIPELINE_VERSION or fitted.get("fit_split") != "train":
        raise ValueError("event cache requires the repaired train-fitted preprocessor")
    cleaned, _ = clean_episode(_window(episode_loader(row["ehr_path"])))
    cleaned = cleaned.sort_values("Hours")
    combined_rows = []
    for timestamp, group in cleaned.groupby("Hours", sort=True):
        item = {"Hours": float(timestamp)}
        for variable in VARIABLES:
            observed = group[variable].dropna()
            item[variable] = observed.iloc[-1] if len(observed) else np.nan
        combined_rows.append(item)
    if not combined_rows:
        raise ValueError(f"no repaired EHR events in [0,48] for stay {row['stay_id']}")
    data = pd.DataFrame(combined_rows)
    times = data.Hours.to_numpy(dtype=np.float32)
    length, variables = len(data), len(VARIABLES)
    numeric = np.zeros((length, variables), dtype=np.float32)
    categories = np.zeros((length, variables), dtype=np.int64)
    mask = np.zeros((length, variables), dtype=np.float32)
    delta = np.zeros((length, variables), dtype=np.float32)
    last = np.full(variables, np.nan, dtype=np.float32)

    categorical = set(fitted["categorical_variables"])
    for time_index, current_time in enumerate(times):
        for variable_index, variable in enumerate(VARIABLES):
            value = data.iloc[time_index][variable]
            observed = not pd.isna(value)
            if observed:
                mask[time_index, variable_index] = 1.0
                if variable in categorical:
                    categories[time_index, variable_index] = int(
                        fitted["categorical_vocab"][variable].get(str(value).strip(), 0)
                    )
                else:
                    numeric[time_index, variable_index] = _encode_numeric(variable, value, fitted)
            elapsed = current_time if np.isnan(last[variable_index]) else current_time - last[variable_index]
            delta[time_index, variable_index] = np.clip(elapsed, 0.0, OBSERVATION_HOURS) / OBSERVATION_HOURS
            if observed:
                last[variable_index] = current_time

    return {
        "pipeline_version": PIPELINE_VERSION,
        "subject_id": int(row["subject_id"]),
        "stay_id": int(row["stay_id"]),
        "label": int(row["label"]),
        "cxr_hour": float(row["cxr_hour"]),
        "cxr_age": float(row["cxr_age"]),
        "cxr_path": str(row["cxr_path"]),
        "times": torch.tensor(times, dtype=torch.float32),
        "normalized_time": torch.tensor(times / OBSERVATION_HOURS, dtype=torch.float32),
        "values": torch.tensor(numeric, dtype=torch.float32),
        "categories": torch.tensor(categories, dtype=torch.long),
        "mask": torch.tensor(mask, dtype=torch.float32),
        "delta": torch.tensor(delta, dtype=torch.float32),
    }
