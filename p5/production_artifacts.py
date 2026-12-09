"""Hash-verified P5 Phase 2B completion and prediction artifacts."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from p4.evaluation_statistics import validate_population
from p5.evaluation import PredictionRun
from p5.hashing import canonical_hash, file_sha256, seal_record, verify_record_seal


COMPLETION_VERSION = "p5-phase2b-completion-v1"
PREDICTION_VERSION = "p5-phase2b-predictions-v1"
_ROLES = {"fit", "monitor", "calibration", "outer_evaluation", "none"}


def _is_sha256(value: Any) -> bool:
    text = str(value).lower()
    return len(text) == 64 and all(character in "0123456789abcdef" for character in text)


@dataclass(frozen=True)
class CompletionContract:
    protocol_seal_sha256: str
    ledger_sha256: str
    split_fingerprint: str
    configuration_sha256: str
    source_manifest_sha256: str
    ordered_source_rows_sha256: str
    outer_assignment_sha256: str
    outer_fold: int
    seed: int
    stage: str
    role: str = "none"
    model: str = "none"

    @property
    def fingerprint(self) -> str:
        return canonical_hash(asdict(self))

    def validate(self) -> None:
        hashes = (
            self.protocol_seal_sha256, self.ledger_sha256, self.split_fingerprint,
            self.configuration_sha256, self.source_manifest_sha256,
            self.ordered_source_rows_sha256, self.outer_assignment_sha256,
        )
        if any(not _is_sha256(value) for value in hashes):
            raise ValueError("P5 Phase 2B completion contract has an invalid hash")
        if self.outer_fold not in (2, 3, 4) or self.seed not in (42, 43, 44):
            raise ValueError("P5 Phase 2B completion fold/seed is not predeclared")
        if not self.stage.strip() or self.role not in _ROLES:
            raise ValueError("P5 Phase 2B completion stage/role is invalid")
        if self.stage == "outer_predictions" and self.model not in {
            "ehr", "frozen_mlp", "safe_trcg", "p4_null_w", "p4_a_w", "p5_null_u",
        }:
            raise ValueError("P5 outer prediction contract model is invalid")


def _atomic_json(payload: Mapping[str, Any], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(json.dumps(dict(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, destination)


def _atomic_npz(destination: Path, arrays: Mapping[str, Any]) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **{name: np.asarray(value) for name, value in arrays.items()})
    os.replace(temporary, destination)


def write_stage_completion(
    marker_path: str | Path,
    *,
    payload_paths: Mapping[str, str | Path],
    contract: CompletionContract,
    details: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    contract.validate()
    if not payload_paths:
        raise ValueError("P5 Phase 2B completion requires at least one payload")
    hashes = {}
    for name, value in payload_paths.items():
        path = Path(value)
        if not path.is_file():
            raise FileNotFoundError(f"P5 Phase 2B completion payload is missing: {name}")
        hashes[str(name)] = file_sha256(path)
    record = seal_record({
        "status": "complete",
        "completion_version": COMPLETION_VERSION,
        "contract": asdict(contract),
        "contract_sha256": contract.fingerprint,
        "payload_sha256": hashes,
        "details": dict(details or {}),
        "historical_validation_accessed": False,
        "historical_test_accessed": False,
        "outer_evaluation_used_for_selection": False,
    })
    destination = Path(marker_path)
    if destination.exists():
        raise FileExistsError(f"P5 Phase 2B completion marker already exists: {destination}")
    _atomic_json(record, destination)
    return record


def verify_stage_completion(
    marker_path: str | Path,
    *,
    payload_paths: Mapping[str, str | Path],
    expected_contract: CompletionContract,
) -> dict[str, Any]:
    expected_contract.validate()
    marker = Path(marker_path)
    if not marker.is_file():
        raise FileNotFoundError("P5 Phase 2B completion marker is missing")
    record = json.loads(marker.read_text(encoding="utf-8"))
    verify_record_seal(record, label="P5 Phase 2B completion")
    if record.get("status") != "complete" or record.get("completion_version") != COMPLETION_VERSION:
        raise ValueError("P5 Phase 2B completion marker is incompatible")
    if record.get("contract") != asdict(expected_contract) or record.get(
        "contract_sha256"
    ) != expected_contract.fingerprint:
        raise ValueError("P5 Phase 2B completion contract mismatch")
    expected_hashes = {str(name): file_sha256(Path(path)) for name, path in payload_paths.items()}
    if record.get("payload_sha256") != expected_hashes:
        raise ValueError("P5 Phase 2B completion payload hash mismatch")
    if record.get("historical_validation_accessed") is not False or record.get(
        "historical_test_accessed"
    ) is not False or record.get("outer_evaluation_used_for_selection") is not False:
        raise ValueError("P5 Phase 2B completion provenance permits evaluation leakage")
    return record


def write_prediction_artifact(
    prediction_path: str | Path,
    marker_path: str | Path,
    *,
    arrays: Mapping[str, Any],
    contract: CompletionContract,
    raw_checkpoint_sha256: str,
    calibrator_sha256: str,
) -> None:
    contract.validate()
    if contract.stage != "outer_predictions" or contract.role != "outer_evaluation":
        raise ValueError("P5 prediction contract must be outer_predictions/outer_evaluation")
    if not _is_sha256(raw_checkpoint_sha256) or not _is_sha256(calibrator_sha256):
        raise ValueError("P5 prediction checkpoint/calibrator hash is invalid")
    required = {
        "stay_id", "subject_id", "label", "raw_probability", "calibrated_probability",
    }
    if set(arrays) != required:
        raise ValueError("P5 prediction arrays are incomplete or unexpected")
    stays, subjects, labels = validate_population(
        arrays["stay_id"], arrays["subject_id"], arrays["label"],
    )
    raw = np.asarray(arrays["raw_probability"], dtype=np.float64).reshape(-1)
    calibrated = np.asarray(arrays["calibrated_probability"], dtype=np.float64).reshape(-1)
    if any(len(values) != len(stays) for values in (raw, calibrated)) or any(
        not np.isfinite(values).all() or np.any((values < 0) | (values > 1))
        for values in (raw, calibrated)
    ):
        raise ValueError("P5 prediction probabilities are invalid")
    destination, marker = Path(prediction_path), Path(marker_path)
    if destination.exists() or marker.exists():
        raise FileExistsError("P5 prediction artifact already exists")
    _atomic_npz(destination, {
        "stay_id": stays.astype(str), "subject_id": subjects.astype(str),
        "label": labels.astype(np.int64), "raw_probability": raw,
        "calibrated_probability": calibrated,
    })
    record = seal_record({
        "status": "complete",
        "prediction_version": PREDICTION_VERSION,
        "contract": asdict(contract),
        "contract_sha256": contract.fingerprint,
        "prediction_file_sha256": file_sha256(destination),
        "population_sha256": canonical_hash({
            "stays": stays.astype(str).tolist(), "subjects": subjects.astype(str).tolist(),
            "labels": labels.astype(int).tolist(),
        }),
        "raw_checkpoint_sha256": raw_checkpoint_sha256,
        "calibrator_sha256": calibrator_sha256,
        "outer_evaluation_used_for_selection": False,
        "contains_patient_identifiers": True,
        "publication_safe": False,
    })
    _atomic_json(record, marker)


def load_prediction_artifact(
    prediction_path: str | Path,
    marker_path: str | Path,
    *,
    expected_contract: CompletionContract,
) -> PredictionRun:
    expected_contract.validate()
    destination, marker = Path(prediction_path), Path(marker_path)
    if not destination.is_file() or not marker.is_file():
        raise FileNotFoundError("P5 prediction artifact pair is incomplete")
    record = json.loads(marker.read_text(encoding="utf-8"))
    verify_record_seal(record, label="P5 prediction artifact")
    required = {
        "status": "complete", "prediction_version": PREDICTION_VERSION,
        "contract": asdict(expected_contract), "contract_sha256": expected_contract.fingerprint,
        "prediction_file_sha256": file_sha256(destination),
        "outer_evaluation_used_for_selection": False,
    }
    for name, expected in required.items():
        if record.get(name) != expected:
            raise ValueError(f"P5 prediction artifact mismatch: {name}")
    if not _is_sha256(record.get("raw_checkpoint_sha256")) or not _is_sha256(
        record.get("calibrator_sha256")
    ):
        raise ValueError("P5 prediction artifact provenance hash is invalid")
    with np.load(destination, allow_pickle=False) as source:
        if set(source.files) != {
            "stay_id", "subject_id", "label", "raw_probability", "calibrated_probability",
        }:
            raise ValueError("P5 prediction NPZ fields are incompatible")
        stays = np.asarray(source["stay_id"]).astype(str)
        subjects = np.asarray(source["subject_id"]).astype(str)
        labels = np.asarray(source["label"], dtype=np.int64)
        raw = np.asarray(source["raw_probability"], dtype=np.float64)
        calibrated = np.asarray(source["calibrated_probability"], dtype=np.float64)
    population_hash = canonical_hash({
        "stays": stays.tolist(), "subjects": subjects.tolist(), "labels": labels.astype(int).tolist(),
    })
    if population_hash != record.get("population_sha256"):
        raise ValueError("P5 prediction population hash mismatch")
    return PredictionRun.create(
        fold=expected_contract.outer_fold, seed=expected_contract.seed,
        model=expected_contract.model,
        stays=stays, subjects=subjects, labels=labels,
        raw_probabilities=raw, calibrated_probabilities=calibrated,
        split_fingerprint=expected_contract.split_fingerprint,
        configuration_sha256=expected_contract.configuration_sha256,
        protocol_seal_sha256=expected_contract.protocol_seal_sha256,
        raw_checkpoint_sha256=record["raw_checkpoint_sha256"],
        calibrator_sha256=record["calibrator_sha256"],
    )

