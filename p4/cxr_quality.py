"""Deterministic CXR acquisition/preprocessing proxies (not diagnostic quality)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image

from p4.v2_protocol import canonical_hash


QUALITY_PROXY_FEATURE_VERSION = "p4-cxr-acquisition-proxy-v1"
QUALITY_PROXY_NAMES = (
    "rows",
    "columns",
    "shorter_side",
    "aspect_ratio",
    "p99_p1_range",
    "intensity_iqr",
    "near_black_fraction",
    "near_white_fraction",
    "gradient_energy",
    "histogram_entropy",
)


@dataclass(frozen=True)
class QualityProxies:
    proxy_names: tuple[str, ...]
    values: np.ndarray
    availability: np.ndarray
    raw: dict[str, float]


def _grayscale_array(image: str | Path | Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            array = np.asarray(opened.convert("L"), dtype=np.float32) / 255.0
    elif isinstance(image, Image.Image):
        array = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    else:
        source = np.asarray(image)
        integer_source = np.issubdtype(source.dtype, np.integer)
        integer_max = float(np.iinfo(source.dtype).max) if integer_source else None
        array = source
        if array.ndim == 3:
            if array.shape[2] < 3:
                raise ValueError("CXR image channel dimension is invalid")
            array = (0.299 * array[..., 0] + 0.587 * array[..., 1] + 0.114 * array[..., 2])
        array = array.astype(np.float32)
        if integer_source:
            array = array / integer_max
    if array.ndim != 2 or min(array.shape) < 1 or not np.isfinite(array).all():
        raise ValueError("CXR image must be a finite nonempty 2D or RGB array")
    maximum = float(array.max())
    if maximum > 1.0:
        array = array / 255.0
    return np.clip(array, 0.0, 1.0)


def compute_quality_proxies(image: str | Path | Image.Image | np.ndarray) -> QualityProxies:
    """Compute proxies on the original decoded image before any model transform."""
    array = _grayscale_array(image)
    rows, columns = array.shape
    p1, q25, q75, p99 = np.percentile(array, [1, 25, 75, 99])
    dx = np.diff(array, axis=1)
    dy = np.diff(array, axis=0)
    gradient_terms = []
    if dx.size:
        gradient_terms.append(float(np.mean(dx * dx)))
    if dy.size:
        gradient_terms.append(float(np.mean(dy * dy)))
    gradient_energy = float(np.mean(gradient_terms)) if gradient_terms else 0.0
    histogram, _ = np.histogram(array, bins=256, range=(0.0, 1.0))
    probability = histogram.astype(np.float64)
    probability = probability[probability > 0] / probability.sum()
    entropy = float(-(probability * np.log2(probability)).sum())
    raw = {
        "rows": float(rows),
        "columns": float(columns),
        "shorter_side": float(min(rows, columns)),
        "aspect_ratio": float(columns / rows),
        "p99_p1_range": float(p99 - p1),
        "intensity_iqr": float(q75 - q25),
        "near_black_fraction": float(np.mean(array <= (1.0 / 255.0))),
        "near_white_fraction": float(np.mean(array >= (254.0 / 255.0))),
        "gradient_energy": gradient_energy,
        "histogram_entropy": entropy,
    }
    values = np.asarray([raw[name] for name in QUALITY_PROXY_NAMES], dtype=np.float32)
    return QualityProxies(QUALITY_PROXY_NAMES, values, np.ones(len(values), dtype=np.float32), raw)


def missing_quality_proxies() -> QualityProxies:
    zeros = np.zeros(len(QUALITY_PROXY_NAMES), dtype=np.float32)
    return QualityProxies(
        QUALITY_PROXY_NAMES, zeros.copy(), zeros.copy(),
        {name: 0.0 for name in QUALITY_PROXY_NAMES},
    )


def fit_quality_normalizer(
    records: Sequence[QualityProxies],
    roles: Sequence[str],
) -> dict[str, Any]:
    if len(records) != len(roles) or not records:
        raise ValueError("quality records and roles must be aligned and nonempty")
    fit = [record for record, role in zip(records, roles, strict=True) if role == "fit"]
    if not fit:
        raise ValueError("quality normalizer requires fit records")
    if any(record.proxy_names != QUALITY_PROXY_NAMES for record in fit):
        raise ValueError("quality proxy version mismatch")
    values = np.stack([record.values for record in fit]).astype(np.float64)
    masks = np.stack([record.availability for record in fit]).astype(bool)
    means, stds = [], []
    for index, name in enumerate(QUALITY_PROXY_NAMES):
        observed = values[masks[:, index], index]
        if not len(observed):
            raise ValueError(f"quality proxy {name} is unavailable in all fit records")
        means.append(float(observed.mean()))
        std = float(observed.std())
        stds.append(std if std >= 1e-8 else 1.0)
    name_to_index = {name: index for index, name in enumerate(QUALITY_PROXY_NAMES)}
    lower_names = ("shorter_side", "p99_p1_range", "intensity_iqr", "gradient_energy")
    lower = {
        name: float(np.quantile(values[masks[:, name_to_index[name]], name_to_index[name]], 0.1))
        for name in lower_names
    }
    clipped = values[:, name_to_index["near_black_fraction"]] + values[:, name_to_index["near_white_fraction"]]
    clipped_available = masks[:, name_to_index["near_black_fraction"]] & masks[:, name_to_index["near_white_fraction"]]
    normalizer = {
        "feature_version": QUALITY_PROXY_FEATURE_VERSION,
        "proxy_names": list(QUALITY_PROXY_NAMES),
        "fit_roles": ["fit"],
        "mean": means,
        "std": stds,
        "low_tail_thresholds": lower,
        "clipped_fraction_upper_threshold": float(np.quantile(clipped[clipped_available], 0.9)),
        "interpretation": "acquisition/preprocessing proxies; not verified diagnostic quality",
    }
    normalizer["normalizer_hash"] = canonical_hash(normalizer)
    return normalizer


def transform_quality_proxies(
    record: QualityProxies,
    normalizer: Mapping[str, Any],
) -> dict[str, Any]:
    if normalizer.get("feature_version") != QUALITY_PROXY_FEATURE_VERSION:
        raise ValueError("quality feature version mismatch")
    if tuple(normalizer.get("proxy_names", ())) != record.proxy_names:
        raise ValueError("quality proxy list mismatch")
    unsigned = dict(normalizer)
    recorded_hash = unsigned.pop("normalizer_hash", None)
    if canonical_hash(unsigned) != recorded_hash:
        raise ValueError("quality normalizer hash mismatch")
    mean = np.asarray(normalizer["mean"], dtype=np.float32)
    std = np.asarray(normalizer["std"], dtype=np.float32)
    normalized = np.clip((record.values - mean) / std, -10.0, 10.0) * record.availability
    raw = record.raw
    low = any(raw[name] < float(limit) for name, limit in normalizer["low_tail_thresholds"].items())
    clipped = raw["near_black_fraction"] + raw["near_white_fraction"]
    low = low or clipped > float(normalizer["clipped_fraction_upper_threshold"])
    return {
        "normalized": normalized.astype(np.float32),
        "availability": record.availability.copy(),
        "low_proxy_reliability": float(low) if record.availability.any() else 0.0,
        "proxy_available": float(record.availability.any()),
    }

