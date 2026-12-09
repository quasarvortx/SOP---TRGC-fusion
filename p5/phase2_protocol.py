"""Hash-final P5 Phase 2A successor protocol, intentionally PENDING.

This module never mutates or approves the sealed Phase 1 protocol or examined-
fold ledger.  A future reviewed successor must be a new artifact.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from p5.hashing import canonical_hash, file_sha256, seal_record, verify_record_seal
from p5.ledger import authorize_fold, validate_examined_fold_ledger
from p5.protocol import (
    CALIBRATION_SPEC,
    CANDIDATE_OUTER_FOLDS,
    CHECKPOINT_SELECTION_SPEC,
    DATA_SOURCE_SPEC,
    EVALUATION_SPEC,
    EXPERIMENT_SPEC,
    MODEL_RECIPES,
    MODEL_SEEDS,
    PRIMARY_MODELS,
    PROTOCOL_VERSION as PHASE1_PROTOCOL_VERSION,
    SPLIT_SPEC,
    UPSTREAM_TRAINING,
    load_protocol_manifest,
)


PHASE2_PROTOCOL_VERSION = "p5-clean-v1-phase2a"
PENDING = "PENDING"
APPROVED = "APPROVED"
REPO_ROOT = Path(__file__).resolve().parent.parent
PHASE1_DRAFT_PATH = REPO_ROOT / "p5" / "protocol" / "p5-clean-v1.PENDING.json"
PHASE2_DRAFT_PATH = REPO_ROOT / "p5" / "protocol" / "p5-clean-v1-phase2a.PENDING.json"
PHASE2_SOURCE_FILES = (
    "p5/calibration.py",
    "p5/modeling.py",
    "p5/training.py",
    "p5/evaluation.py",
    "p5/synthetic_dry_run.py",
    "p5/phase2_protocol.py",
)
FROZEN_DEPENDENCY_FILES = (
    "p3/models.py",
    "p3/metrics.py",
    "p4/reliability_models.py",
    "p4/evaluation_statistics.py",
    "p4/protocol_lock.py",
)


def _is_sha256(value: Any) -> bool:
    text = str(value).lower()
    return len(text) == 64 and all(c in "0123456789abcdef" for c in text)


def _hash_files(paths: tuple[str, ...]) -> dict[str, str]:
    return {relative: file_sha256(REPO_ROOT / relative) for relative in paths}


def current_phase2_source_hashes() -> dict[str, str]:
    return _hash_files(PHASE2_SOURCE_FILES)


def current_frozen_dependency_hashes() -> dict[str, str]:
    return _hash_files(FROZEN_DEPENDENCY_FILES)


def _configuration_payload(manifest: Mapping[str, Any]) -> dict[str, Any]:
    return {
        name: manifest[name]
        for name in (
            "protocol_version", "parent_protocol", "data_source", "experiment", "split",
            "upstream_training", "models", "model_recipes", "calibration",
            "checkpoint_selection", "evaluation", "phase2a_interfaces",
            "clinical_feature_governance", "ledger",
        )
    }


def build_phase2_pending_protocol(*, ledger_sha256: str) -> dict[str, Any]:
    parent = load_protocol_manifest(PHASE1_DRAFT_PATH)
    parent_seal = str(parent["seal_sha256"])
    calibration = {
        **CALIBRATION_SPEC,
        "implementation_version": "p5-positive-affine-platt-v1",
        "optimizer": "deterministic_cpu_scipy_lbfgsb",
        "slope_constraint": "a_greater_than_zero",
        "extreme_logit_strategy": "logaddexp_and_expit",
        "row_order": "canonical_subject_then_stay",
    }
    phase2a_interfaces = {
        "training_checkpoint_version": "p5-training-checkpoint-v1",
        "training_completion_version": "p5-training-completion-v1",
        "evaluation_version": "p5-sealed-evaluation-v1",
        "preprocessing_contract": "fit_subject_hash_must_equal_preprocessing_fit_subject_hash",
        "training_roles": ["fit"],
        "checkpoint_selection_roles": ["monitor"],
        "calibration_roles": ["calibration"],
        "outer_evaluation_during_fitting": False,
        "resume_requires_exact_contract": True,
        "real_data_adapter_status": "NOT_IMPLEMENTED_PHASE2A",
    }
    document: dict[str, Any] = {
        "protocol_version": PHASE2_PROTOCOL_VERSION,
        "status": "DRAFT_NOT_EXECUTABLE",
        "parent_protocol": {
            "protocol_version": PHASE1_PROTOCOL_VERSION,
            "manifest_path": "p5/protocol/p5-clean-v1.PENDING.json",
            "manifest_file_sha256": file_sha256(PHASE1_DRAFT_PATH),
            "manifest_seal_sha256": parent_seal,
            "mutated_in_place": False,
        },
        "data_source": DATA_SOURCE_SPEC,
        "experiment": EXPERIMENT_SPEC,
        "split": SPLIT_SPEC,
        "upstream_training": UPSTREAM_TRAINING,
        "models": list(PRIMARY_MODELS),
        "model_recipes": MODEL_RECIPES,
        "calibration": calibration,
        "checkpoint_selection": CHECKPOINT_SELECTION_SPEC,
        "evaluation": EVALUATION_SPEC,
        "phase2a_interfaces": phase2a_interfaces,
        "clinical_feature_governance": {
            "approval_status": PENDING,
            "approval_claimed": False,
            "primary_models_require_clinical_change": False,
        },
        "ledger": {
            "version": "p5-examined-fold-ledger-v1",
            "sha256": str(ledger_sha256),
            "candidate_fold_status": {"2": PENDING, "3": PENDING, "4": PENDING},
        },
        "approval": {
            "status": PENDING,
            "approved_by": None,
            "approved_at": None,
            "approval_reference": None,
            "reviewed_pending_manifest_sha256": None,
        },
        "hashes": {
            "phase2_source_files": current_phase2_source_hashes(),
            "frozen_dependency_files": current_frozen_dependency_hashes(),
            "source_code_sha256": None,
            "frozen_dependencies_sha256": None,
            "configuration_sha256": None,
            "source_artifacts": {
                "corrected_p1r_run_marker_sha256": None,
                "corrected_training_manifest_sha256": None,
            },
        },
    }
    document["hashes"]["source_code_sha256"] = canonical_hash(
        document["hashes"]["phase2_source_files"]
    )
    document["hashes"]["frozen_dependencies_sha256"] = canonical_hash(
        document["hashes"]["frozen_dependency_files"]
    )
    document["hashes"]["configuration_sha256"] = canonical_hash(
        _configuration_payload(document)
    )
    return seal_record(document)


def validate_phase2_protocol(
    manifest: Mapping[str, Any],
    ledger: Mapping[str, Any],
    ledger_sha256: str,
    *,
    require_approved: bool,
) -> str:
    seal = verify_record_seal(manifest, label="P5 Phase 2A protocol")
    validate_examined_fold_ledger(ledger)
    if manifest.get("protocol_version") != PHASE2_PROTOCOL_VERSION:
        raise ValueError("P5 Phase 2A protocol version mismatch")
    if manifest.get("ledger", {}).get("sha256") != ledger_sha256:
        raise ValueError("P5 Phase 2A ledger hash mismatch")
    expected_pending = build_phase2_pending_protocol(ledger_sha256=ledger_sha256)
    for name in (
        "parent_protocol", "data_source", "experiment", "split", "upstream_training",
        "models", "model_recipes", "calibration", "checkpoint_selection", "evaluation",
        "phase2a_interfaces", "clinical_feature_governance", "ledger",
    ):
        if manifest.get(name) != expected_pending.get(name):
            raise ValueError(f"P5 Phase 2A protocol field mismatch: {name}")
    hashes = manifest.get("hashes", {})
    expected_hashes = expected_pending["hashes"]
    for name in (
        "phase2_source_files", "frozen_dependency_files", "source_code_sha256",
        "frozen_dependencies_sha256", "configuration_sha256",
    ):
        if hashes.get(name) != expected_hashes.get(name):
            raise ValueError(f"P5 Phase 2A source/configuration hash mismatch: {name}")
    approval = manifest.get("approval", {})
    if not require_approved:
        if approval != expected_pending["approval"]:
            raise ValueError("P5 Phase 2A pending approval record changed")
        return seal
    if approval.get("status") != APPROVED:
        raise PermissionError("P5 Phase 2A protocol approval is PENDING or absent")
    required = ("approved_by", "approved_at", "approval_reference", "reviewed_pending_manifest_sha256")
    if any(not str(approval.get(name, "")).strip() for name in required):
        raise PermissionError("P5 Phase 2A reviewer approval record is incomplete")
    if approval["reviewed_pending_manifest_sha256"] != expected_pending["seal_sha256"]:
        raise PermissionError("P5 Phase 2A approval does not bind the exact pending draft")
    source_artifacts = hashes.get("source_artifacts", {})
    if any(not _is_sha256(source_artifacts.get(name)) for name in (
        "corrected_p1r_run_marker_sha256", "corrected_training_manifest_sha256",
    )):
        raise PermissionError("P5 Phase 2A corrected-source hashes are incomplete")
    for fold in CANDIDATE_OUTER_FOLDS:
        authorize_fold(ledger, ledger_sha256, fold)
    return seal


def require_phase2_training_authorization(
    manifest: Mapping[str, Any],
    ledger: Mapping[str, Any],
    ledger_sha256: str,
    *,
    outer_fold: int,
    seed: int,
    source_artifact_hashes: Mapping[str, str],
) -> None:
    validate_phase2_protocol(
        manifest, ledger, ledger_sha256, require_approved=True,
    )
    if int(outer_fold) not in CANDIDATE_OUTER_FOLDS:
        raise PermissionError("P5 Phase 2A outer fold is not predeclared")
    if int(seed) not in MODEL_SEEDS:
        raise PermissionError("P5 Phase 2A seed is not predeclared")
    expected = manifest.get("hashes", {}).get("source_artifacts")
    if dict(source_artifact_hashes) != expected:
        raise ValueError("P5 Phase 2A runtime source-artifact hash mismatch")
    authorize_fold(ledger, ledger_sha256, int(outer_fold))


def load_phase2_protocol(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"P5 Phase 2A protocol is missing: {source}")
    document = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError("P5 Phase 2A protocol must be a JSON object")
    verify_record_seal(document, label="P5 Phase 2A protocol")
    return document

