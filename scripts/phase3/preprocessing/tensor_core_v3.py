"""Pure, testable core for the P11D V3 aggregate tensor audit."""

from __future__ import annotations

from collections import Counter
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd


ARRAY_FIELDS = ("times", "normalized_time", "values", "categories", "mask", "delta")
COUNT_FIELDS = (
    "samples_total", "samples_changed", "elements_compared", "values_changed",
    "masks_changed", "elapsed_time_changed", "sequence_structure_changed",
    "ehr_quality_features_changed", "shape_changed", "dtype_changed",
)
MAX_FIELDS = ("values", "elapsed_time", "ehr_quality_features")
FORBIDDEN_AGGREGATE_KEYS = {"stay_id", "stay_ids", "subject_id", "subject_ids", "patient_id", "patient_ids", "hadm_id", "raw_value", "raw_values", "tensor", "tensors", "prediction", "predictions"}


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def effective_transform(fitted: Mapping[str, Any]) -> dict[str, Any]:
    """Match the original P4E4B2B sharing definition exactly."""
    return {key: value for key, value in fitted.items() if key not in ("split_fingerprint", "preprocessing_hash")}


def semantic_sharing_groups(contexts: list[Mapping[str, Any]]) -> dict[tuple[Any, ...], list[Mapping[str, Any]]]:
    groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = {}
    for context in contexts:
        key = (context["fold"], context["effective"], context["role_identity"], context["tensor_store"])
        groups.setdefault(key, []).append(context)
    return groups


def fit_only_manifest(manifest: pd.DataFrame) -> pd.DataFrame:
    required = {"stay_id", "role"}
    if not required.issubset(manifest.columns):
        raise RuntimeError("MANIFEST_INVALID")
    selected = manifest.loc[manifest.role.eq("fit")].copy()
    if selected.empty or not selected.role.eq("fit").all():
        raise RuntimeError("FIT_CONTEXT_COVERAGE_MISMATCH")
    return pd.DataFrame({"stay_id": selected.stay_id.astype(str), "ehr_path": selected.stay_id.astype(str), "split": "train"})


def assert_aggregate_safe(payload: Any) -> None:
    if isinstance(payload, Mapping):
        for key, value in payload.items():
            if not isinstance(key, str) or key.casefold() in FORBIDDEN_AGGREGATE_KEYS:
                raise RuntimeError("UNSAFE_AGGREGATE_KEY")
            assert_aggregate_safe(value)
    elif isinstance(payload, list):
        if len(payload) > 10000:
            raise RuntimeError("UNSAFE_AGGREGATE_ARRAY")
        for value in payload:
            assert_aggregate_safe(value)
    elif payload is not None and not isinstance(payload, (str, int, float, bool)):
        raise RuntimeError("UNSAFE_AGGREGATE_TYPE")


def _aggregate_duplicate_hours(cleaned: pd.DataFrame, variables: list[str]) -> pd.DataFrame:
    ordered = cleaned.sort_values("Hours", kind="mergesort")
    hours = ordered["Hours"].to_numpy(dtype=np.float64)
    if len(hours) == len(np.unique(hours)):
        return ordered[["Hours", *variables]].reset_index(drop=True)
    rows: list[dict[str, Any]] = []
    for timestamp, group in ordered.groupby("Hours", sort=True):
        row: dict[str, Any] = {"Hours": float(timestamp)}
        for variable in variables:
            observed = group[variable].dropna()
            row[variable] = observed.iloc[-1] if len(observed) else np.nan
        rows.append(row)
    return pd.DataFrame(rows, columns=["Hours", *variables])


def fast_build_stay(frame: pd.DataFrame, fitted: Mapping[str, Any], ehr_source: Any) -> dict[str, np.ndarray]:
    """Vectorized equivalent of p1r.ehr.build_stay for the six stored arrays."""
    if fitted.get("pipeline_version") != ehr_source.PIPELINE_VERSION or fitted.get("fit_split") != "train":
        raise RuntimeError("PREPROCESSOR_INVALID")
    cleaned, _ = ehr_source.clean_episode(ehr_source._window(frame))
    variables = list(ehr_source.VARIABLES)
    data = _aggregate_duplicate_hours(cleaned, variables)
    if data.empty:
        raise RuntimeError("EMPTY_VALID_TENSOR")
    times = data["Hours"].to_numpy(dtype=np.float32)
    length, width = len(data), len(variables)
    values = np.zeros((length, width), dtype=np.float32)
    categories = np.zeros((length, width), dtype=np.int64)
    mask = np.zeros((length, width), dtype=np.float32)
    delta = np.zeros((length, width), dtype=np.float32)
    categorical = set(fitted["categorical_variables"])
    for column, variable in enumerate(variables):
        series = data[variable]
        observed = series.notna().to_numpy()
        mask[:, column] = observed.astype(np.float32)
        if variable in categorical:
            vocab = fitted["categorical_vocab"][variable]
            encoded = series.astype("string").str.strip().map(vocab).fillna(0).to_numpy(dtype=np.int64)
            categories[:, column] = np.where(observed, encoded, 0)
        else:
            numeric = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
            stats = fitted["numeric_stats"][variable]
            encoded = np.clip((numeric - float(stats["mean"])) / float(stats["std"]), -10.0, 10.0)
            values[:, column] = np.where(observed, encoded, 0.0).astype(np.float32)
        positions = np.flatnonzero(observed)
        last = np.float32(np.nan)
        for row, current in enumerate(times):
            elapsed = current if np.isnan(last) else current - last
            delta[row, column] = np.float32(np.clip(elapsed, 0.0, 48.0) / 48.0)
            if observed[row]:
                last = current
    return {
        "times": times,
        "normalized_time": (times / np.float32(48.0)).astype(np.float32, copy=False),
        "values": values,
        "categories": categories,
        "mask": mask,
        "delta": delta,
    }


def recompute_anchor_validity(frame: pd.DataFrame, ehr_source: Any) -> bool:
    cleaned, _ = ehr_source.clean_episode(ehr_source._window(frame))
    return bool(int(cleaned[list(ehr_source.VARIABLES)].notna().sum().sum()))


def _same_shape_dtype(left: np.ndarray, right: np.ndarray) -> tuple[bool, bool]:
    return left.shape == right.shape, left.dtype == right.dtype


def _finite_max(left: np.ndarray, right: np.ndarray) -> float | None:
    if left.shape != right.shape:
        return None
    if not left.size:
        return 0.0
    value = float(np.max(np.abs(left.astype(np.float64) - right.astype(np.float64))))
    if not np.isfinite(value):
        raise RuntimeError("NONFINITE_MAXIMUM")
    return value


def compare_events(
    reference: Mapping[str, np.ndarray],
    candidate: Mapping[str, np.ndarray],
    *,
    quality_fn: Callable[[Mapping[str, np.ndarray]], np.ndarray],
) -> dict[str, Any]:
    counts = Counter({name: 0 for name in COUNT_FIELDS})
    counts["samples_total"] = 1
    shape_change = False
    dtype_change = False
    unequal: dict[str, bool] = {}
    for name in ARRAY_FIELDS:
        left, right = np.asarray(reference[name]), np.asarray(candidate[name])
        same_shape, same_dtype = _same_shape_dtype(left, right)
        shape_change |= not same_shape
        dtype_change |= not same_dtype
        unequal[name] = not (same_shape and same_dtype and np.array_equal(left, right))
        if same_shape:
            counts["elements_compared"] += int(left.size)
    old_quality, new_quality = np.asarray(quality_fn(reference)), np.asarray(quality_fn(candidate))
    quality_shape, quality_dtype = _same_shape_dtype(old_quality, new_quality)
    quality_changed = not (quality_shape and quality_dtype and np.array_equal(old_quality, new_quality))
    shape_change |= not quality_shape
    dtype_change |= not quality_dtype
    counts.update({
        "values_changed": int(unequal["values"]),
        "masks_changed": int(unequal["mask"]),
        "elapsed_time_changed": int(unequal["delta"]),
        "sequence_structure_changed": int(any(unequal[name] for name in ("times", "normalized_time", "categories"))),
        "ehr_quality_features_changed": int(quality_changed),
        "shape_changed": int(shape_change),
        "dtype_changed": int(dtype_change),
    })
    counts["samples_changed"] = int(any(unequal.values()) or quality_changed)
    maxima = {
        "values": _finite_max(np.asarray(reference["values"]), np.asarray(candidate["values"])),
        "elapsed_time": _finite_max(np.asarray(reference["delta"]), np.asarray(candidate["delta"])),
        "ehr_quality_features": _finite_max(old_quality, new_quality),
    }
    return {"counts": {name: int(counts[name]) for name in COUNT_FIELDS}, "max_abs_diff": maxima}


class ComparisonAccumulator:
    def __init__(self) -> None:
        self.counts = Counter({name: 0 for name in COUNT_FIELDS})
        self.maxima: dict[str, float | None] = {name: None for name in MAX_FIELDS}

    def add(self, result: Mapping[str, Any]) -> None:
        self.counts.update(result["counts"])
        for name in MAX_FIELDS:
            value = result["max_abs_diff"][name]
            if value is not None:
                self.maxima[name] = value if self.maxima[name] is None else max(self.maxima[name], value)

    def result(self) -> dict[str, Any]:
        return {
            "counts": {name: int(self.counts[name]) for name in COUNT_FIELDS},
            "max_abs_diff": dict(self.maxima),
        }


def detect_tensor_schema(path: str | Path) -> str:
    resolved = Path(path).resolve(strict=True)
    with closing(sqlite3.connect(resolved.as_uri() + "?mode=ro&immutable=1", uri=True)) as connection:
        columns = {row[1] for row in connection.execute("PRAGMA table_info(tensors)")}
    if {"role", "ehr48", "ehrcxr"}.issubset(columns):
        return "development"
    if {"primary_member", "anchor_valid", "ehr48", "ehr_quality"}.issubset(columns):
        return "historical"
    if {"primary_member", "observed_cells", "ehr48"}.issubset(columns) and "ehrcxr" not in columns:
        return "genuine_no_ap"
    raise RuntimeError("TENSOR_SCHEMA_UNSUPPORTED")


def _checkpoint_envelope(binding: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    batches = payload.get("completed_batches", [])
    if not isinstance(batches, list) or len(batches) != len(set(batches)):
        raise RuntimeError("CHECKPOINT_DUPLICATE_BATCH")
    return {
        "artifact_type": "P11D_V3_BOUND_CHECKPOINT",
        "execution_binding_sha256": binding,
        "payload_sha256": canonical_hash(payload),
        "payload": dict(payload),
    }


def atomic_checkpoint(path: str | Path, binding: str, payload: Mapping[str, Any], *, replace: bool = False) -> None:
    target = Path(path)
    envelope = _checkpoint_envelope(binding, payload)
    partial = target.with_name(f"{target.name}.{os.getpid()}.partial")
    if target.exists() and not replace:
        raise RuntimeError("CHECKPOINT_EXISTS")
    text = json.dumps(envelope, indent=2, sort_keys=True, allow_nan=False) + "\n"
    try:
        with partial.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(text); handle.flush(); os.fsync(handle.fileno())
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)


def validate_checkpoint(path: str | Path, binding: str) -> dict[str, Any]:
    envelope = json.loads(Path(path).read_text(encoding="utf-8"))
    if envelope.get("artifact_type") != "P11D_V3_BOUND_CHECKPOINT":
        raise RuntimeError("CHECKPOINT_INVALID")
    if envelope.get("execution_binding_sha256") != binding:
        raise RuntimeError("CHECKPOINT_BINDING_MISMATCH")
    payload = envelope.get("payload")
    if not isinstance(payload, dict) or envelope.get("payload_sha256") != canonical_hash(payload):
        raise RuntimeError("CHECKPOINT_INVALID")
    _checkpoint_envelope(binding, payload)
    return payload
