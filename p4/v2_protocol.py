"""Subject-isolated p3-clean-v2 protocol and provenance contracts.

This module is additive: it never reads or writes p3-clean-v1 output roots.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import numpy as np
import pandas as pd

from p3.data import make_development_split


PROTOCOL_VERSION = "p3-clean-v2-p4-stage-a"
ROLES = ("fit", "monitor", "development")
EXAMINED_OUTER_FOLDS = frozenset({0})
REQUIRED_COLUMNS = {
    "subject_id", "stay_id", "split", "label", "ehr_path", "cxr_path",
    "cxr_hour", "cxr_age",
}
IMAGENET_RESNET34_URL = "https://download.pytorch.org/models/resnet34-b627a593.pth"


def _ordered_unique(values: Iterable[Any]) -> list[str]:
    return sorted({str(value) for value in values})


def canonical_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def subject_hash(values: Iterable[Any]) -> str:
    return canonical_hash(_ordered_unique(values))


def ordered_hash(values: Iterable[Any]) -> str:
    return canonical_hash([str(value) for value in values])


@dataclass(frozen=True)
class V2Split:
    manifest: pd.DataFrame
    fingerprint: str
    settings: dict[str, Any]

    def subjects(self, role: str) -> list[str]:
        if role not in ROLES:
            raise ValueError(f"unsupported V2 role: {role}")
        return _ordered_unique(self.manifest.loc[self.manifest.role.eq(role), "subject_id"])

    @property
    def inner_training_subjects(self) -> list[str]:
        return _ordered_unique(
            self.manifest.loc[self.manifest.role.ne("development"), "subject_id"]
        )


def _validate_training_manifest(manifest: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED_COLUMNS - set(manifest.columns)
    if missing:
        raise ValueError(f"V2 manifest missing columns: {sorted(missing)}")
    frame = manifest.copy()
    frame["subject_id"] = frame.subject_id.astype(str)
    frame["stay_id"] = frame.stay_id.astype(str)
    if frame.empty or not frame.split.eq("train").all():
        raise ValueError("V2 may use only corrected P1R training rows")
    if frame.stay_id.duplicated().any():
        raise ValueError("V2 manifest has duplicate stay IDs")
    labels = frame.label.to_numpy(dtype=np.int64)
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("V2 labels must be binary")
    hours = frame.cxr_hour.to_numpy(dtype=float)
    ages = frame.cxr_age.to_numpy(dtype=float)
    if not np.isfinite(hours).all() or np.any((hours < 0.0) | (hours > 48.0)):
        raise ValueError("V2 CXR hour lies outside [0,48]")
    if not np.allclose(ages, 48.0 - hours, atol=1e-4):
        raise ValueError("V2 Delta_t is not 48-cxr_hour")
    return frame.reset_index(drop=True)


def load_v2_source_manifest(artifact_root: str | Path) -> pd.DataFrame:
    """Load corrected P1R training rows without exposing historical splits to V2."""
    from p3.data import validate_corrected_artifact_root

    root = validate_corrected_artifact_root(artifact_root)
    source = root / "cache" / "trcg_manifest.csv"
    frame = pd.read_csv(source, dtype={"subject_id": str, "stay_id": str})
    if "prediction_hour" not in frame:
        raise ValueError("corrected P1R manifest lacks prediction-hour semantics")
    train = frame.loc[frame.split.eq("train")].reset_index(drop=True)
    prediction = pd.to_numeric(train.prediction_hour, errors="coerce").to_numpy(dtype=float)
    if len(prediction) == 0 or not np.isfinite(prediction).all() or not np.allclose(prediction, 48.0):
        raise ValueError("V2 requires corrected 48-hour prediction semantics")
    return _validate_training_manifest(train)


def _split_fingerprint(frame: pd.DataFrame, settings: Mapping[str, Any]) -> str:
    rows = frame[["subject_id", "stay_id", "label", "role", "cxr_hour", "cxr_age"]]
    return canonical_hash({
        "protocol_version": PROTOCOL_VERSION,
        "settings": dict(settings),
        "rows": rows.to_dict("records"),
    })


def make_v2_split(
    manifest: pd.DataFrame,
    *,
    seed: int,
    split_seed: int,
    outer_folds: int,
    outer_fold: int,
    monitor_folds: int,
    monitor_fold: int,
    examined_outer_folds: Iterable[int] = EXAMINED_OUTER_FOLDS,
) -> V2Split:
    """Assign subject-disjoint roles before any learned transformation."""
    examined = {int(value) for value in examined_outer_folds}
    if int(outer_fold) in examined:
        raise ValueError(f"examined outer fold {outer_fold} is not eligible for V2 development")
    frame = _validate_training_manifest(manifest)
    outer = make_development_split(
        frame.subject_id.to_numpy(), frame.label.to_numpy(dtype=np.int64),
        n_splits=outer_folds, fold=outer_fold, split_seed=split_seed,
    )
    role = np.full(len(frame), "development", dtype=object)
    inner = outer.train_indices
    nested = make_development_split(
        frame.subject_id.to_numpy()[inner], frame.label.to_numpy(dtype=np.int64)[inner],
        n_splits=monitor_folds, fold=monitor_fold, split_seed=split_seed + 1,
    )
    role[inner[nested.train_indices]] = "fit"
    role[inner[nested.dev_indices]] = "monitor"
    frame.insert(len(frame.columns), "role", role)
    role_subjects = {
        name: set(frame.loc[frame.role.eq(name), "subject_id"]) for name in ROLES
    }
    if any(role_subjects[left] & role_subjects[right]
           for index, left in enumerate(ROLES) for right in ROLES[index + 1:]):
        raise RuntimeError("subject leakage across V2 roles")
    if any(frame.loc[frame.role.eq(role_name), "label"].nunique() != 2
           for role_name in ROLES):
        raise ValueError("every V2 role must contain both outcome classes")
    settings = {
        "seed": int(seed), "split_seed": int(split_seed),
        "outer_folds": int(outer_folds), "outer_fold": int(outer_fold),
        "monitor_folds": int(monitor_folds), "monitor_fold": int(monitor_fold),
        "examined_outer_folds": sorted(examined),
        "prediction_hour": 48.0,
    }
    return V2Split(frame, _split_fingerprint(frame, settings), settings)


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def require_generated_path(path: str | Path, *, allowed_root: str | Path | None = None) -> Path:
    """Require patient-bearing output below the ignored p4/generated tree."""
    base = Path(allowed_root) if allowed_root is not None else Path(__file__).resolve().parent
    generated = (base / "generated").resolve()
    resolved = Path(path).expanduser().resolve()
    if not _is_relative_to(resolved, generated):
        raise ValueError(f"V2 patient-bearing output must remain under generated root: {generated}")
    return resolved


def environment_metadata() -> dict[str, Any]:
    packages = {}
    for name in ("numpy", "pandas", "scikit-learn", "Pillow", "torch", "torchvision"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "executable_name": Path(sys.executable).name,
        "packages": packages,
    }


def save_v2_split(
    protocol: V2Split,
    output_root: str | Path,
    *,
    allowed_root: str | Path | None = None,
) -> None:
    root = require_generated_path(output_root, allowed_root=allowed_root)
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "split_manifest.csv"
    metadata_path = root / "protocol.json"
    manifest_tmp = manifest_path.with_suffix(".csv.tmp")
    metadata_tmp = metadata_path.with_suffix(".json.tmp")
    protocol.manifest.to_csv(manifest_tmp, index=False)
    metadata = {
        "protocol_version": PROTOCOL_VERSION,
        "split_fingerprint": protocol.fingerprint,
        "settings": protocol.settings,
        "role_subject_hashes": {role: subject_hash(protocol.subjects(role)) for role in ROLES},
        "environment": environment_metadata(),
    }
    metadata_tmp.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(manifest_tmp, manifest_path)
    os.replace(metadata_tmp, metadata_path)


def load_v2_split(
    output_root: str | Path,
    *,
    allowed_root: str | Path | None = None,
) -> V2Split:
    root = require_generated_path(output_root, allowed_root=allowed_root)
    metadata = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    if metadata.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError("V2 protocol metadata has an incompatible protocol version")
    frame = pd.read_csv(
        root / "split_manifest.csv",
        dtype={"subject_id": str, "stay_id": str},
        float_precision="round_trip",
    )
    frame = _validate_training_manifest(frame.drop(columns="role")).assign(role=frame.role.to_numpy())
    if not set(frame.role.unique()).issubset(ROLES):
        raise ValueError("V2 protocol contains an invalid role")
    expected = _split_fingerprint(frame, metadata["settings"])
    if expected != metadata.get("split_fingerprint"):
        raise ValueError("V2 split fingerprint mismatch")
    protocol = V2Split(frame, expected, dict(metadata["settings"]))
    for role in ROLES:
        if subject_hash(protocol.subjects(role)) != metadata["role_subject_hashes"].get(role):
            raise ValueError(f"V2 {role} subject hash mismatch")
    return protocol


def fit_only_preprocessor_manifest(manifest: pd.DataFrame) -> pd.DataFrame:
    frame = manifest.copy()
    if "role" not in frame or not set(frame.role.unique()).issubset(ROLES):
        raise ValueError("V2 roles are missing or invalid")
    frame["split"] = np.where(frame.role.eq("fit"), "train", frame.role)
    fitted = set(frame.loc[frame.split.eq("train"), "subject_id"].astype(str))
    if fitted != set(frame.loc[frame.role.eq("fit"), "subject_id"].astype(str)):
        raise RuntimeError("V2 preprocessing scope differs from fit subjects")
    return frame


def fit_v2_ehr_preprocessor(
    protocol: V2Split,
    *,
    episode_loader: Callable[[Any], pd.DataFrame] = pd.read_csv,
) -> dict[str, Any]:
    from p1r.ehr import fit_preprocessor

    fitted = fit_preprocessor(
        fit_only_preprocessor_manifest(protocol.manifest), episode_loader=episode_loader,
    )
    fitted.update({
        "v2_protocol_version": PROTOCOL_VERSION,
        "split_fingerprint": protocol.fingerprint,
        "fit_roles": ["fit"],
        "fit_subject_hash": subject_hash(protocol.subjects("fit")),
        "monitor_or_development_used": False,
    })
    fitted["preprocessing_hash"] = canonical_hash(fitted)
    return fitted


def validate_v2_preprocessor(
    fitted: Mapping[str, Any],
    *,
    protocol: V2Split | None = None,
) -> str:
    if fitted.get("v2_protocol_version") != PROTOCOL_VERSION or fitted.get("fit_roles") != ["fit"]:
        raise ValueError("V2 preprocessor metadata is missing or incompatible")
    payload = dict(fitted)
    recorded = payload.pop("preprocessing_hash", None)
    if not isinstance(recorded, str) or canonical_hash(payload) != recorded:
        raise ValueError("V2 preprocessor hash mismatch")
    if fitted.get("monitor_or_development_used") is not False:
        raise ValueError("V2 preprocessor may include monitor/development covariates")
    if protocol is not None:
        if fitted.get("split_fingerprint") != protocol.fingerprint:
            raise ValueError("V2 preprocessor split fingerprint mismatch")
        if fitted.get("fit_subject_hash") != subject_hash(protocol.subjects("fit")):
            raise ValueError("V2 preprocessor fit-subject provenance mismatch")
    return recorded


def build_v2_stay(
    row: pd.Series,
    fitted: Mapping[str, Any],
    *,
    protocol: V2Split,
    episode_loader: Callable[[Any], pd.DataFrame] = pd.read_csv,
) -> dict[str, Any]:
    """Transform any role with one immutable fit-derived V2 preprocessor."""
    from p1r.ehr import build_stay

    validate_v2_preprocessor(fitted, protocol=protocol)
    return build_stay(row, dict(fitted), episode_loader=episode_loader)


def checkpoint_provenance(
    protocol: V2Split,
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
        "fitted_subject_hash": subject_hash(fitted),
        "label_trained_subject_hash": subject_hash(labelled),
        "selection_subject_hash": subject_hash(selected),
        "fitted_subject_ids": fitted,
        "label_trained_subject_ids": labelled,
        "selection_subject_ids": selected,
        "initialization": dict(initialization),
        "historical_validation_accessed": False,
        "historical_test_accessed": False,
    }


def assert_v2_checkpoint_provenance(
    provenance: Mapping[str, Any],
    protocol: V2Split,
    *,
    component: str,
    supervised: bool,
) -> None:
    if provenance.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError("V1 or incompatible protocol checkpoint reuse is forbidden")
    if provenance.get("split_fingerprint") != protocol.fingerprint:
        raise ValueError("checkpoint split fingerprint differs from V2 protocol")
    if provenance.get("component") != component:
        raise ValueError("checkpoint component differs from requested component")
    fitted = _ordered_unique(provenance.get("fitted_subject_ids", ()))
    labelled = _ordered_unique(provenance.get("label_trained_subject_ids", ()))
    selected = _ordered_unique(provenance.get("selection_subject_ids", ()))
    for name, values in (("fitted", fitted), ("label-trained", labelled), ("selection", selected)):
        if subject_hash(values) != provenance.get(f"{name.replace('-', '_')}_subject_hash"):
            raise ValueError(f"checkpoint {name} subject hash mismatch")
    development = set(protocol.subjects("development"))
    if development & (set(fitted) | set(labelled) | set(selected)):
        raise ValueError("checkpoint has development-subject overlap")
    inner = set(protocol.inner_training_subjects)
    if not set(fitted).issubset(inner) or not set(labelled).issubset(inner) or not set(selected).issubset(inner):
        raise ValueError("checkpoint uses subjects outside V2 inner training")
    if supervised and not labelled:
        raise ValueError("supervised checkpoint has no label-trained subjects")
    initialization = provenance.get("initialization")
    if not isinstance(initialization, Mapping):
        raise ValueError("checkpoint initialization provenance is missing")
    if initialization.get("uses_development_labels") is not False:
        raise ValueError("checkpoint initialization may use development labels")
    if initialization.get("patient_overlap") != "none":
        raise ValueError("checkpoint initialization patient overlap is not absent")
    if initialization.get("kind") not in {
        "random", "imagenet_resnet34", "p3_clean_v2_encoder", "p3_clean_v2_alignment",
    }:
        raise ValueError("checkpoint initialization kind is not permitted")
    if initialization.get("kind") == "imagenet_resnet34":
        digest = str(initialization.get("source_sha256", ""))
        if not digest.startswith("b627a593") or initialization.get("source_url") != IMAGENET_RESNET34_URL:
            raise ValueError("checkpoint ImageNet initialization is not verified")
    if provenance.get("historical_validation_accessed") is not False or provenance.get(
        "historical_test_accessed"
    ) is not False:
        raise ValueError("checkpoint provenance permits historical evaluation access")

