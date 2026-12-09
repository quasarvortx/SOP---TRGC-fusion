"""Patient-bearing Stage A context-cache contracts for p3-clean-v2."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from p4.v2_protocol import (
    PROTOCOL_VERSION,
    V2Split,
    canonical_hash,
    environment_metadata,
    ordered_hash,
    require_generated_path,
    subject_hash,
)


CACHE_SCHEMA_VERSION = "p4-stage-a-context-cache-v1"


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _role_frame(protocol: V2Split, role: str):
    if role not in {"fit", "monitor", "development"}:
        raise ValueError(f"unsupported V2 cache role: {role}")
    return protocol.manifest.loc[protocol.manifest.role.eq(role)].reset_index(drop=True)


def validate_context_arrays(
    arrays: Mapping[str, np.ndarray],
    protocol: V2Split,
    *,
    role: str,
) -> None:
    required = {"stay_id", "subject_id", "label"}
    missing = required - set(arrays)
    if missing:
        raise ValueError(f"V2 context cache missing fields: {sorted(missing)}")
    frame = _role_frame(protocol, role)
    expected_stays = frame.stay_id.astype(str).tolist()
    expected_subjects = frame.subject_id.astype(str).tolist()
    if np.asarray(arrays["stay_id"]).astype(str).tolist() != expected_stays:
        raise ValueError("V2 cache stay order differs from role manifest")
    if np.asarray(arrays["subject_id"]).astype(str).tolist() != expected_subjects:
        raise ValueError("V2 cache subject order differs from role manifest")
    labels = np.asarray(arrays["label"], dtype=np.int64).reshape(-1)
    if not np.array_equal(labels, frame.label.to_numpy(dtype=np.int64)):
        raise ValueError("V2 cache labels differ from role manifest")
    n = len(frame)
    for name, values in arrays.items():
        array = np.asarray(values)
        if len(array) != n:
            raise ValueError(f"V2 cache field {name} has incorrect length")
        if array.dtype.kind in "fci" and not np.isfinite(array).all():
            raise ValueError(f"V2 cache field {name} contains non-finite values")


def _sidecar_path(cache_path: Path) -> Path:
    return cache_path.with_suffix(".provenance.json")


def save_v2_feature_cache(
    path: str | Path,
    arrays: Mapping[str, np.ndarray],
    protocol: V2Split,
    *,
    role: str,
    preprocessing_hash: str,
    feature_versions: Mapping[str, str],
    resolved_config: Mapping[str, Any],
    allowed_root: str | Path | None = None,
) -> None:
    cache_path = require_generated_path(path, allowed_root=allowed_root)
    if cache_path.suffix.lower() != ".npz":
        raise ValueError("V2 feature cache must use .npz")
    if len(preprocessing_hash) != 64:
        raise ValueError("V2 preprocessing hash is invalid")
    if not feature_versions or any(not str(value) for value in feature_versions.values()):
        raise ValueError("V2 feature versions are missing")
    validate_context_arrays(arrays, protocol, role=role)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_name(cache_path.name + ".partial.npz")
    serializable = {}
    for name, value in arrays.items():
        array = np.asarray(value)
        # Pandas string columns commonly arrive as object arrays. Persist them
        # as Unicode so caches remain loadable with allow_pickle=False.
        if name in {"stay_id", "subject_id"}:
            array = array.astype(str)
        serializable[name] = array
    np.savez_compressed(temporary, **serializable)
    os.replace(temporary, cache_path)
    frame = _role_frame(protocol, role)
    provenance = {
        "status": "complete",
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "split_fingerprint": protocol.fingerprint,
        "role": role,
        "role_subject_hash": subject_hash(frame.subject_id),
        "ordered_stay_hash": ordered_hash(frame.stay_id),
        "ordered_subject_hash": ordered_hash(frame.subject_id),
        "ordered_label_hash": ordered_hash(frame.label.astype(int)),
        "preprocessing_hash": preprocessing_hash,
        "feature_versions": dict(sorted(feature_versions.items())),
        "resolved_config": dict(resolved_config),
        "resolved_config_hash": canonical_hash(dict(resolved_config)),
        "environment": environment_metadata(),
        "cache_sha256": _file_sha256(cache_path),
        "contains_patient_identifiers": True,
        "publication_safe": False,
        "historical_validation_accessed": False,
        "historical_test_accessed": False,
    }
    sidecar = _sidecar_path(cache_path)
    sidecar_tmp = sidecar.with_suffix(sidecar.suffix + ".tmp")
    sidecar_tmp.write_text(json.dumps(provenance, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(sidecar_tmp, sidecar)


def load_v2_feature_cache(
    path: str | Path,
    protocol: V2Split,
    *,
    role: str,
    preprocessing_hash: str,
    feature_versions: Mapping[str, str],
    allowed_root: str | Path | None = None,
) -> dict[str, np.ndarray]:
    cache_path = require_generated_path(path, allowed_root=allowed_root)
    provenance = json.loads(_sidecar_path(cache_path).read_text(encoding="utf-8"))
    if provenance.get("status") != "complete" or provenance.get("cache_schema_version") != CACHE_SCHEMA_VERSION:
        raise ValueError("V2 cache completion metadata is invalid")
    if provenance.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError("V2 cache protocol mismatch; V1 cache reuse is forbidden")
    if provenance.get("split_fingerprint") != protocol.fingerprint or provenance.get("role") != role:
        raise ValueError("V2 cache split or role provenance mismatch")
    if provenance.get("preprocessing_hash") != preprocessing_hash:
        raise ValueError("V2 cache preprocessing hash mismatch")
    if provenance.get("feature_versions") != dict(sorted(feature_versions.items())):
        raise ValueError("V2 cache feature version mismatch")
    resolved_config = provenance.get("resolved_config")
    if not isinstance(resolved_config, Mapping) or provenance.get(
        "resolved_config_hash"
    ) != canonical_hash(dict(resolved_config)):
        raise ValueError("V2 cache resolved configuration hash mismatch")
    frame = _role_frame(protocol, role)
    expected_hashes = {
        "role_subject_hash": subject_hash(frame.subject_id),
        "ordered_stay_hash": ordered_hash(frame.stay_id),
        "ordered_subject_hash": ordered_hash(frame.subject_id),
        "ordered_label_hash": ordered_hash(frame.label.astype(int)),
    }
    if any(provenance.get(name) != value for name, value in expected_hashes.items()):
        raise ValueError("V2 cache role/order/label provenance mismatch")
    if provenance.get("cache_sha256") != _file_sha256(cache_path):
        raise ValueError("V2 cache file hash mismatch")
    if provenance.get("historical_validation_accessed") is not False or provenance.get(
        "historical_test_accessed"
    ) is not False:
        raise ValueError("V2 cache provenance permits historical split access")
    with np.load(cache_path, allow_pickle=False) as source:
        arrays = {name: np.asarray(source[name]).copy() for name in source.files}
    validate_context_arrays(arrays, protocol, role=role)
    return arrays

