"""Subject-isolated split and provenance contracts for leakage-free P3 runs."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from p3.checkpointing import resolve_p3_output_dir
from p3.data import make_development_split


PROTOCOL_VERSION = "p3-clean-v1"
ROLES = ("fit", "monitor", "development")
REQUIRED_COLUMNS = {
    "subject_id", "stay_id", "split", "label", "ehr_path", "cxr_path",
    "cxr_hour", "cxr_age",
}


def _ordered_unique(values: Iterable[Any]) -> list[str]:
    return sorted({str(value) for value in values})


def subject_hash(values: Iterable[Any]) -> str:
    digest = hashlib.sha256()
    for value in _ordered_unique(values):
        digest.update(value.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def _fingerprint(frame: pd.DataFrame, settings: Mapping[str, Any]) -> str:
    digest = hashlib.sha256(
        json.dumps(dict(settings), sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    ordered = frame.sort_values(["role", "subject_id", "stay_id"])
    for row in ordered.itertuples(index=False):
        digest.update(
            f"{row.role}|{row.subject_id}|{row.stay_id}|{int(row.label)}\n".encode("utf-8")
        )
    return digest.hexdigest()


@dataclass(frozen=True)
class CleanSplit:
    manifest: pd.DataFrame
    fingerprint: str
    settings: dict[str, int]

    def subjects(self, role: str) -> list[str]:
        if role not in ROLES:
            raise ValueError(f"unknown clean P3 role: {role}")
        return _ordered_unique(self.manifest.loc[self.manifest.role.eq(role), "subject_id"])

    @property
    def inner_training_subjects(self) -> list[str]:
        return _ordered_unique(
            self.manifest.loc[self.manifest.role.ne("development"), "subject_id"]
        )


def _validated_training_manifest(manifest: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED_COLUMNS - set(manifest.columns)
    if missing:
        raise ValueError(f"clean P3 manifest missing columns: {sorted(missing)}")
    frame = manifest.copy()
    frame["subject_id"] = frame["subject_id"].astype(str)
    frame["stay_id"] = frame["stay_id"].astype(str)
    if frame.empty or not frame["split"].eq("train").all():
        raise ValueError("clean P3 may split only corrected P1R training rows")
    if frame.stay_id.duplicated().any():
        raise ValueError("clean P3 manifest has duplicate stay IDs")
    labels = frame.label.to_numpy(dtype=np.int64)
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("clean P3 labels must be binary")
    hours = frame.cxr_hour.to_numpy(dtype=float)
    ages = frame.cxr_age.to_numpy(dtype=float)
    if not np.isfinite(hours).all() or np.any((hours < 0) | (hours > 48)):
        raise ValueError("clean P3 CXR time lies outside [0,48]")
    if not np.allclose(ages, 48.0 - hours, atol=1e-4):
        raise ValueError("clean P3 Delta_t is not 48-cxr_hour")
    return frame.reset_index(drop=True)


def make_clean_split(
    manifest: pd.DataFrame,
    *,
    seed: int,
    split_seed: int,
    outer_folds: int,
    outer_fold: int,
    monitor_folds: int,
    monitor_fold: int,
) -> CleanSplit:
    """Split corrected training subjects before any learned preprocessing/fitting."""
    frame = _validated_training_manifest(manifest)
    outer = make_development_split(
        frame.subject_id.to_numpy(), frame.label.to_numpy(dtype=np.int64),
        n_splits=outer_folds, fold=outer_fold, split_seed=split_seed,
    )
    role = np.full(len(frame), "development", dtype=object)
    inner_indices = outer.train_indices
    nested = make_development_split(
        frame.subject_id.to_numpy()[inner_indices],
        frame.label.to_numpy(dtype=np.int64)[inner_indices],
        n_splits=monitor_folds, fold=monitor_fold, split_seed=split_seed + 1,
    )
    role[inner_indices[nested.train_indices]] = "fit"
    role[inner_indices[nested.dev_indices]] = "monitor"
    frame.insert(len(frame.columns), "role", role)

    role_subjects = {
        name: set(frame.loc[frame.role.eq(name), "subject_id"]) for name in ROLES
    }
    if any(role_subjects[a] & role_subjects[b]
           for index, a in enumerate(ROLES) for b in ROLES[index + 1:]):
        raise RuntimeError("subject leakage across clean P3 roles")
    if any(frame.loc[frame.role.eq(name), "label"].nunique() != 2 for name in ROLES):
        raise ValueError("every clean P3 role must contain both outcome classes")

    settings = {
        "seed": int(seed), "split_seed": int(split_seed),
        "outer_folds": int(outer_folds), "outer_fold": int(outer_fold),
        "monitor_folds": int(monitor_folds), "monitor_fold": int(monitor_fold),
    }
    return CleanSplit(frame, _fingerprint(frame, settings), settings)


def preprocessor_fit_manifest(manifest: pd.DataFrame) -> pd.DataFrame:
    """Map outer inner-training rows to P1R's train-only fitter contract."""
    frame = manifest.copy()
    if "role" not in frame or not set(frame.role.unique()).issubset(ROLES):
        raise ValueError("clean P3 role assignments are missing or invalid")
    frame["split"] = np.where(frame.role.eq("development"), "development", "train")
    if set(frame.loc[frame.split.eq("train"), "subject_id"]) & set(
        frame.loc[frame.split.eq("development"), "subject_id"]
    ):
        raise RuntimeError("preprocessing subject leakage")
    return frame


def save_clean_split(protocol: CleanSplit, root: str | Path) -> None:
    output = resolve_p3_output_dir(root)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "split_manifest.csv"
    metadata_path = output / "protocol.json"
    if manifest_path.exists() or metadata_path.exists():
        raise FileExistsError(f"clean P3 protocol already exists: {output}")
    temp_manifest = manifest_path.with_suffix(".csv.tmp")
    protocol.manifest.to_csv(temp_manifest, index=False)
    os.replace(temp_manifest, manifest_path)
    payload = {
        "protocol_version": PROTOCOL_VERSION,
        "split_fingerprint": protocol.fingerprint,
        "settings": protocol.settings,
        "role_subject_hashes": {
            role: subject_hash(protocol.subjects(role)) for role in ROLES
        },
        "inner_training_subject_hash": subject_hash(protocol.inner_training_subjects),
        "outer_development_labels_used_for_fitting": False,
        "historical_validation_accessed": False,
        "historical_test_accessed": False,
    }
    temporary = metadata_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, metadata_path)


def load_clean_split(root: str | Path) -> CleanSplit:
    output = resolve_p3_output_dir(root)
    metadata = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    if metadata.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError("unsupported clean P3 protocol version")
    frame = pd.read_csv(
        output / "split_manifest.csv", dtype={"subject_id": str, "stay_id": str},
    )
    frame = _validated_training_manifest(frame.drop(columns=["role"])).assign(
        role=frame["role"].astype(str).to_numpy()
    )
    if not set(frame.role.unique()).issubset(ROLES):
        raise ValueError("clean P3 protocol has unknown roles")
    expected = _fingerprint(frame, metadata["settings"])
    if expected != metadata.get("split_fingerprint"):
        raise ValueError("clean P3 split fingerprint mismatch")
    for role in ROLES:
        if subject_hash(frame.loc[frame.role.eq(role), "subject_id"]) != metadata[
            "role_subject_hashes"
        ][role]:
            raise ValueError(f"clean P3 {role} subject hash mismatch")
    return CleanSplit(frame, expected, dict(metadata["settings"]))


def checkpoint_provenance(
    protocol: CleanSplit,
    *,
    component: str,
    fitted_subject_ids: Iterable[Any],
    label_trained_subject_ids: Iterable[Any],
    initialization: Mapping[str, Any],
    selection_subject_ids: Iterable[Any] = (),
) -> dict[str, Any]:
    fitted = _ordered_unique(fitted_subject_ids)
    labelled = _ordered_unique(label_trained_subject_ids)
    selected = _ordered_unique(selection_subject_ids)
    return {
        "protocol_version": PROTOCOL_VERSION,
        "split_fingerprint": protocol.fingerprint,
        "component": str(component),
        "fitted_subject_ids": fitted,
        "fitted_subject_hash": subject_hash(fitted),
        "label_trained_subject_ids": labelled,
        "label_trained_subject_hash": subject_hash(labelled),
        "selection_subject_ids": selected,
        "selection_subject_hash": subject_hash(selected),
        "initialization": dict(initialization),
        "historical_validation_accessed": False,
        "historical_test_accessed": False,
    }


def assert_checkpoint_provenance(
    provenance: Mapping[str, Any],
    protocol: CleanSplit,
    *,
    component: str,
    supervised: bool,
) -> None:
    if provenance.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError("checkpoint has unsupported clean P3 provenance")
    if provenance.get("split_fingerprint") != protocol.fingerprint:
        raise ValueError("checkpoint split fingerprint differs from clean P3 protocol")
    if provenance.get("component") != component:
        raise ValueError("checkpoint component differs from requested component")
    fitted = _ordered_unique(provenance.get("fitted_subject_ids", ()))
    labelled = _ordered_unique(provenance.get("label_trained_subject_ids", ()))
    selected = _ordered_unique(provenance.get("selection_subject_ids", ()))
    if subject_hash(fitted) != provenance.get("fitted_subject_hash"):
        raise ValueError("checkpoint fitted-subject hash mismatch")
    if subject_hash(labelled) != provenance.get("label_trained_subject_hash"):
        raise ValueError("checkpoint label-trained-subject hash mismatch")
    if subject_hash(selected) != provenance.get("selection_subject_hash"):
        raise ValueError("checkpoint selection-subject hash mismatch")
    development = set(protocol.subjects("development"))
    if development & (set(fitted) | set(labelled) | set(selected)):
        raise ValueError("checkpoint has development-subject overlap")
    inner = set(protocol.inner_training_subjects)
    if (not set(fitted).issubset(inner) or not set(labelled).issubset(inner)
            or not set(selected).issubset(inner)):
        raise ValueError("checkpoint uses subjects outside outer inner-training")
    if supervised and not labelled:
        raise ValueError("supervised checkpoint has no declared label-trained subjects")
    initialization = provenance.get("initialization")
    if not isinstance(initialization, Mapping):
        raise ValueError("checkpoint initialization provenance is missing")
    if initialization.get("uses_development_labels") is not False:
        raise ValueError("checkpoint initialization may use development labels")
    if initialization.get("patient_overlap") != "none":
        raise ValueError("checkpoint initialization patient overlap is not proven absent")
    if initialization.get("kind") not in {
        "random", "imagenet_resnet34", "clean_p3_encoder", "clean_p3_alignment",
    }:
        raise ValueError("checkpoint initialization kind is not permitted")
    if initialization.get("kind") == "imagenet_resnet34":
        expected_url = "https://download.pytorch.org/models/resnet34-b627a593.pth"
        digest = str(initialization.get("source_sha256", ""))
        if not digest.startswith("b627a593") or initialization.get("source_url") != expected_url:
            raise ValueError("checkpoint ImageNet initialization provenance is not verified")
    if provenance.get("historical_validation_accessed") is not False or provenance.get(
        "historical_test_accessed"
    ) is not False:
        raise ValueError("checkpoint provenance permits historical evaluation access")
