"""Read-only Task 3 overlay of authenticated clinical and P5 representations."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from p5.hashing import file_sha256
from p5.production_artifacts import verify_stage_completion
from professor_tasks.src.task3_clinical_cache import (
    CLINICAL_TENSOR_FIELDS,
    P5_PLACEHOLDER_FIELDS,
    CacheContextBinding,
    load_supplemental_cache,
    ordered_record_hash,
    p5_representation_contract,
)


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"Task 3 representation is missing: {path}")
    with np.load(path, allow_pickle=False) as source:
        return {name: np.asarray(source[name]).copy() for name in source.files}


def _require_placeholder_fields(representation: dict[str, np.ndarray]) -> None:
    missing = set(P5_PLACEHOLDER_FIELDS) - set(representation)
    if missing:
        raise ValueError(f"Task 3 P5 placeholder fields are missing: {sorted(missing)}")
    if any(np.count_nonzero(np.asarray(representation[name])) for name in P5_PLACEHOLDER_FIELDS):
        raise ValueError("Task 3 representation contains conflicting nonplaceholder clinical fields")


def overlay_clinical_features(
    representation_path: str | Path,
    representation_completion_path: str | Path,
    supplemental_cache_path: str | Path,
    supplemental_marker_path: str | Path,
    *,
    seed: int,
    role: str,
    expected_context: CacheContextBinding,
    expected_scaler_hash: str,
    allowed_root: str | Path | None = None,
) -> dict[str, np.ndarray]:
    """Return an in-memory overlay without altering either authenticated file."""
    clinical, metadata = load_supplemental_cache(
        supplemental_cache_path, supplemental_marker_path, expected_role=role,
        expected_context=expected_context, expected_scaler_hash=expected_scaler_hash,
        allowed_root=allowed_root,
    )
    bindings = metadata.get("representation_bindings")
    if not isinstance(bindings, dict) or str(seed) not in bindings:
        raise ValueError("Task 3 supplemental cache has no binding for this seed")
    binding = bindings[str(seed)]
    if binding.get("role") != role:
        raise ValueError("Task 3 representation binding role mismatch")
    representation_file = Path(representation_path).resolve()
    completion_file = Path(representation_completion_path).resolve()
    if file_sha256(representation_file) != binding.get("cache_sha256"):
        raise ValueError("Task 3 P5 representation hash mismatch")
    if file_sha256(completion_file) != binding.get("completion_marker_sha256"):
        raise ValueError("Task 3 P5 representation completion-marker hash mismatch")
    contract = p5_representation_contract(expected_context, seed=seed, role=role)
    if contract.fingerprint != binding.get("completion_contract_sha256"):
        raise ValueError("Task 3 P5 representation completion contract mismatch")
    verify_stage_completion(
        completion_file, payload_paths={"cache": representation_file},
        expected_contract=contract,
    )
    representation = _load_npz(representation_file)
    representation_hash = ordered_record_hash(representation)
    if representation_hash != binding.get("ordered_records_sha256"):
        raise ValueError("Task 3 P5 representation ordered identity hash mismatch")
    if representation_hash != metadata.get("ordered_records_sha256"):
        raise ValueError("Task 3 clinical/P5 order and identity mismatch; reordering is forbidden")
    for name in ("stay_id", "subject_id", "label"):
        if not np.array_equal(np.asarray(representation[name]), np.asarray(clinical[name])):
            raise ValueError(f"Task 3 clinical/P5 identity mismatch: {name}")
    _require_placeholder_fields(representation)
    merged = {name: np.asarray(value).copy() for name, value in representation.items()}
    for name in CLINICAL_TENSOR_FIELDS:
        merged[name] = np.asarray(clinical[name]).copy()
    return merged

