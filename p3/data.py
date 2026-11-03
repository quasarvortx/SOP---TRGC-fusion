"""Corrected P1R inputs and training-derived development folds for P3."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


FEATURE_FIELDS = (
    "ehr_at_48", "ehr_at_cxr", "cxr", "cxr_age",
    "anchor_valid", "ehr_quality", "cxr_entropy",
)


@dataclass(frozen=True)
class FeatureBundle:
    features: dict[str, np.ndarray]
    stay_ids: np.ndarray
    subject_ids: np.ndarray
    labels: np.ndarray
    cache_path: Path


@dataclass(frozen=True)
class DevelopmentSplit:
    train_indices: np.ndarray
    dev_indices: np.ndarray
    fingerprint: str
    n_splits: int
    fold: int
    split_seed: int


def validate_corrected_artifact_root(artifact_root: str | Path) -> Path:
    root = Path(artifact_root).expanduser().resolve()
    marker_path = root / "p1r_run.json"
    if not marker_path.is_file():
        raise FileNotFoundError(f"corrected P1R marker is missing: {marker_path}")
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    if marker.get("pipeline_version") != "p1r-v1":
        raise ValueError("unsupported corrected P1R pipeline marker")
    if marker.get("historical_artifacts_reused") is not False:
        raise ValueError("corrected marker permits historical artifact reuse")
    if marker.get("historical_test_for_development") is not False:
        raise ValueError("corrected marker permits historical test use for development")
    return root


def _training_feature_path(root: Path, seed: int) -> Path:
    if seed not in {42, 43, 44, 45, 46}:
        raise ValueError("seed must be one of 42, 43, 44, 45, 46")
    stage = 12 if seed in {45, 46} else 11
    return root / "cache" / f"trcg_stage{stage}_seed{seed}_train_features.npz"


def load_corrected_training_features(
    artifact_root: str | Path,
    *,
    seed: int,
) -> FeatureBundle:
    """Load only the corrected P1R training feature cache for one encoder seed."""
    root = validate_corrected_artifact_root(artifact_root)
    path = _training_feature_path(root, seed)
    if not path.is_file():
        raise FileNotFoundError(path)
    required = set(FEATURE_FIELDS + ("stay_id", "subject_id", "label", "source_seed"))
    with np.load(path, allow_pickle=False) as source:
        missing = required - set(source.files)
        if missing:
            raise ValueError(f"training feature cache missing fields: {sorted(missing)}")
        if int(np.asarray(source["source_seed"]).reshape(-1)[0]) != seed:
            raise ValueError("training feature cache source_seed mismatch")
        stay_ids = np.asarray(source["stay_id"]).astype(str)
        subject_ids = np.asarray(source["subject_id"]).astype(str)
        labels = np.asarray(source["label"], dtype=np.int64).reshape(-1)
        features = {
            name: np.asarray(source[name], dtype=np.float32).copy()
            for name in FEATURE_FIELDS
        }
    n = len(stay_ids)
    if n == 0 or len(set(stay_ids)) != n:
        raise ValueError("training cache has empty or duplicate stay IDs")
    if len(subject_ids) != n or len(labels) != n or not np.isin(labels, [0, 1]).all():
        raise ValueError("training cache identifiers or labels are invalid")
    for name, values in features.items():
        if len(values) != n or not np.isfinite(values).all():
            raise ValueError(f"training cache contains invalid {name}")
    if features["ehr_at_48"].shape != (n, 128):
        raise ValueError("ehr_at_48 must have shape [N, 128]")
    if features["ehr_at_cxr"].shape != (n, 128):
        raise ValueError("ehr_at_cxr must have shape [N, 128]")
    if features["cxr"].shape != (n, 512):
        raise ValueError("cxr must have shape [N, 512]")
    if features["ehr_quality"].shape != (n, 5):
        raise ValueError("ehr_quality must have shape [N, 5]")

    manifest_path = root / "cache" / "trcg_manifest.csv"
    manifest = pd.read_csv(
        manifest_path,
        dtype={"stay_id": str, "subject_id": str},
        usecols=["stay_id", "subject_id", "label", "split", "cxr_hour"],
    )
    manifest = manifest.loc[manifest["split"] == "train"].set_index("stay_id")
    if manifest.index.has_duplicates or set(manifest.index) != set(stay_ids):
        raise ValueError("training cache stay IDs do not match corrected train manifest")
    aligned = manifest.loc[stay_ids]
    if not np.array_equal(aligned["subject_id"].astype(str).to_numpy(), subject_ids):
        raise ValueError("training cache subject IDs do not match corrected manifest")
    if not np.array_equal(aligned["label"].to_numpy(dtype=np.int64), labels):
        raise ValueError("training cache labels do not match corrected manifest")
    cxr_hour = aligned["cxr_hour"].to_numpy(dtype=float)
    if not np.isfinite(cxr_hour).all() or np.any((cxr_hour < 0) | (cxr_hour > 48)):
        raise ValueError("corrected training manifest contains CXR outside [0, 48] hours")
    if not np.allclose(features["cxr_age"].reshape(-1), 48.0 - cxr_hour, atol=1e-4):
        raise ValueError("cached Delta_t does not equal 48h prediction time minus CXR hour")
    return FeatureBundle(features, stay_ids, subject_ids, labels, path)


def make_development_split(
    subject_ids: np.ndarray,
    labels: np.ndarray,
    *,
    n_splits: int,
    fold: int,
    split_seed: int,
) -> DevelopmentSplit:
    """Create a reproducible subject-grouped fold from corrected training rows."""
    subjects = np.asarray(subject_ids).astype(str).reshape(-1)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    if len(subjects) != len(y) or len(y) == 0 or not np.isin(y, [0, 1]).all():
        raise ValueError("aligned nonempty binary labels and subject_ids are required")
    if n_splits < 2 or fold < 0 or fold >= n_splits:
        raise ValueError("fold must be in [0, n_splits)")
    if len(np.unique(subjects)) < n_splits:
        raise ValueError("fewer subjects than development folds")
    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=split_seed,
    )
    folds = list(splitter.split(np.zeros(len(y)), y, groups=subjects))
    train_indices, dev_indices = folds[fold]
    train_indices = np.asarray(train_indices, dtype=np.int64)
    dev_indices = np.asarray(dev_indices, dtype=np.int64)
    if set(subjects[train_indices]) & set(subjects[dev_indices]):
        raise RuntimeError("subject leakage across P3 train/development fold")
    if set(np.unique(y[train_indices])) != {0, 1} or set(np.unique(y[dev_indices])) != {0, 1}:
        raise ValueError("both P3 fold partitions must contain both outcome classes")
    digest = hashlib.sha256()
    digest.update(f"{n_splits}:{fold}:{split_seed}|".encode("ascii"))
    for index in dev_indices:
        digest.update(f"{index}:{subjects[index]}:{int(y[index])}|".encode("utf-8"))
    return DevelopmentSplit(
        train_indices=train_indices,
        dev_indices=dev_indices,
        fingerprint=digest.hexdigest(),
        n_splits=n_splits,
        fold=fold,
        split_seed=split_seed,
    )
