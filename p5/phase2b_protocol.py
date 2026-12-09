"""Immutable pending successor for P5 Phase 2B production integration."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from p5.hashing import canonical_hash, file_sha256, seal_record, verify_record_seal
from p5.ledger import authorize_fold, validate_examined_fold_ledger
from p5.protocol import MODEL_SEEDS, PRIMARY_MODELS
PHASE2B_V3_PROTOCOL_VERSION = "p5-clean-v3-phase2b-production"
PHASE2B_V4_PROTOCOL_VERSION = "p5-clean-v4-pretraining-verified"
PHASE2B_V5_PROTOCOL_VERSION = "p5-clean-v5-approval-validation-fixed"
PHASE2B_PROTOCOL_VERSION = "p5-clean-v6-training-path-fixed"
PENDING = "PENDING"
APPROVED = "APPROVED"
REPO_ROOT = Path(__file__).resolve().parent.parent
PHASE2B_DRAFT_PATH = REPO_ROOT / "p5" / "protocol" / f"{PHASE2B_PROTOCOL_VERSION}.PENDING.json"
PHASE2B_V3_PATH = REPO_ROOT / "p5" / "protocol" / f"{PHASE2B_V3_PROTOCOL_VERSION}.PENDING.json"
PHASE2B_V4_PATH = REPO_ROOT / "p5" / "protocol" / f"{PHASE2B_V4_PROTOCOL_VERSION}.PENDING.json"
PHASE2B_V5_APPROVED_PATH = (
    REPO_ROOT / "p5" / "protocol" / f"{PHASE2B_V5_PROTOCOL_VERSION}.APPROVED.json"
)
PHASE2B_SOURCE_FILES = (
    "p5/production_context.py",
    "p5/production_artifacts.py",
    "p5/production_runtime.py",
    "p5/production_execution.py",
    "p5/production_evaluation.py",
    "p5/phase2_pipeline.py",
    "p5/phase2b_protocol.py",
    "p5/approval_workflow.py",
    "p5/ledger.py",
    "p5/calibration.py",
    "p5/evaluation.py",
    "p5/modeling.py",
    "p5/training.py",
    "p5/historical_outer.py",
    "p5/v2_splitting.py",
    "p5/v2_training.py",
)
CANDIDATE_FOLDS = (2, 3, 4)


def _is_sha256(value: Any) -> bool:
    text = str(value).lower()
    return len(text) == 64 and all(character in "0123456789abcdef" for character in text)


def current_phase2b_source_hashes() -> dict[str, str]:
    result: dict[str, str] = {}
    for relative in PHASE2B_SOURCE_FILES:
        path = REPO_ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(f"P5 Phase 2B source is missing: {relative}")
        result[relative] = file_sha256(path)
    return result


def _validate_source_binding(binding: Mapping[str, Any]) -> dict[str, Any]:
    required_hashes = (
        "corrected_p1r_run_marker_sha256", "corrected_training_manifest_sha256",
        "ordered_training_rows_sha256", "full_outer_assignment_sha256",
    )
    if any(not _is_sha256(binding.get(name)) for name in required_hashes):
        raise ValueError("P5 Phase 2B source binding has an invalid hash")
    per_fold = binding.get("per_fold_subject_hashes")
    if not isinstance(per_fold, Mapping) or set(per_fold) != {"0", "1", "2", "3", "4"} or any(
        not _is_sha256(value) for value in per_fold.values()
    ):
        raise ValueError("P5 Phase 2B source binding lacks frozen per-fold subject hashes")
    if int(binding.get("source_row_count", 0)) < 1 or int(binding.get("subject_count", 0)) < 1:
        raise ValueError("P5 Phase 2B source binding has invalid cohort counts")
    if binding.get("historical_equivalence") != {"p3_fold0": True, "p4_fold1": True}:
        raise ValueError("P5 Phase 2B historical fold identity is absent")
    if binding.get("historical_validation_accessed") is not False or binding.get(
        "historical_test_accessed"
    ) is not False:
        raise ValueError("P5 Phase 2B source binding permits historical evaluation access")
    return json.loads(json.dumps(dict(binding), sort_keys=True))


def _candidate_status(ledger: Mapping[str, Any]) -> dict[str, str]:
    return {str(fold): str(ledger["folds"][str(fold)]["status"]) for fold in CANDIDATE_FOLDS}


def _configuration_payload(document: Mapping[str, Any]) -> dict[str, Any]:
    names = (
        "protocol_version", "parent_protocol", "source_binding", "experiment", "split",
        "upstream_training", "models", "model_recipes", "calibration",
        "checkpoint_selection", "evaluation", "execution", "ledger",
    )
    return {name: document[name] for name in names}


def build_phase2b_pending_protocol(
    *,
    ledger_sha256: str,
    source_binding: Mapping[str, Any],
    candidate_fold_status: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    if not _is_sha256(ledger_sha256):
        raise ValueError("P5 Phase 2B ledger file hash is invalid")
    source = _validate_source_binding(source_binding)
    statuses = {str(k): str(v) for k, v in (candidate_fold_status or {
        "2": PENDING, "3": PENDING, "4": PENDING,
    }).items()}
    if set(statuses) != {"2", "3", "4"}:
        raise ValueError("P5 Phase 2B candidate-fold statuses are incomplete")
    if not PHASE2B_V5_APPROVED_PATH.is_file():
        raise FileNotFoundError("P5 Phase 2B v5 approved parent protocol is missing")
    parent = json.loads(PHASE2B_V5_APPROVED_PATH.read_text(encoding="utf-8"))
    verify_record_seal(parent, label="P5 Phase 2B v5 approved parent protocol")
    if (
        parent.get("protocol_version") != PHASE2B_V5_PROTOCOL_VERSION
        or parent.get("status") != "APPROVED_EXECUTABLE"
        or parent.get("approval", {}).get("status") != APPROVED
    ):
        raise ValueError("P5 Phase 2B v5 approved parent protocol is incompatible")
    source_hashes = current_phase2b_source_hashes()
    document: dict[str, Any] = {
        "protocol_version": PHASE2B_PROTOCOL_VERSION,
        "status": "DRAFT_NOT_EXECUTABLE",
        "parent_protocol": {
            "protocol_version": parent["protocol_version"],
            "manifest_path": "p5/protocol/p5-clean-v5-approval-validation-fixed.APPROVED.json",
            "manifest_file_sha256": file_sha256(PHASE2B_V5_APPROVED_PATH),
            "manifest_seal_sha256": parent["seal_sha256"],
            "mutated_in_place": False,
        },
        "source_binding": source,
        "experiment": {
            "candidate_outer_folds": list(CANDIDATE_FOLDS),
            "seeds": list(MODEL_SEEDS),
            "historical_outer_seed": 12046,
            "inner_role_seed": 42005,
            "full_schedule_required_before_evaluation": True,
        },
        "split": {
            "outer_assignment": "frozen_historical_assignment_only",
            "roles": ["fit", "monitor", "calibration", "outer_evaluation"],
            "inner_subject_ratios": {"fit": 0.6, "monitor": 0.2, "calibration": 0.2},
            "preprocessing_fit_role": "fit",
            "subject_disjoint": True,
            "historical_validation_test_inaccessible": True,
        },
        "upstream_training": parent["upstream_training"],
        "models": list(PRIMARY_MODELS),
        "model_recipes": parent["model_recipes"],
        "calibration": parent["calibration"],
        "checkpoint_selection": parent["checkpoint_selection"],
        "evaluation": parent["evaluation"],
        "execution": {
            "context_version": "p5-phase2b-four-role-context-v1",
            "completion_version": "p5-phase2b-completion-v1",
            "prediction_version": "p5-phase2b-predictions-v1",
            "patient_bearing_root": "p5/generated",
            "resume_requires_exact_contract": True,
            "legacy_supervised_checkpoint_reuse": False,
            "raw_and_calibrated_predictions_required": True,
            "evaluation_outcome_embargo_until_complete_schedule": True,
        },
        "ledger": {
            "version": "p5-examined-fold-ledger-v1",
            "sha256": str(ledger_sha256),
            "candidate_fold_status": statuses,
        },
        "approval": {
            "status": PENDING,
            "approved_by": None,
            "approved_at": None,
            "approval_reference": None,
            "reviewed_pending_manifest_sha256": None,
        },
        "hashes": {
            "source_files": source_hashes,
            "source_code_sha256": canonical_hash(source_hashes),
            "configuration_sha256": None,
        },
    }
    document["hashes"]["configuration_sha256"] = canonical_hash(_configuration_payload(document))
    return seal_record(document)


def validate_phase2b_protocol(
    manifest: Mapping[str, Any],
    ledger: Mapping[str, Any],
    ledger_sha256: str,
    *,
    source_binding: Mapping[str, Any],
    require_approved: bool,
) -> str:
    seal = verify_record_seal(manifest, label="P5 Phase 2B protocol")
    validate_examined_fold_ledger(ledger)
    if manifest.get("protocol_version") != PHASE2B_PROTOCOL_VERSION:
        raise ValueError("P5 Phase 2B protocol version mismatch")
    if manifest.get("ledger", {}).get("sha256") != ledger_sha256:
        raise ValueError("P5 Phase 2B ledger hash mismatch")
    statuses = _candidate_status(ledger)
    review_binding = ledger.get("review_binding")
    if review_binding is not None:
        if review_binding.get("full_outer_assignment_sha256") != source_binding.get(
            "full_outer_assignment_sha256"
        ) or review_binding.get("per_fold_subject_hashes") != source_binding.get(
            "per_fold_subject_hashes"
        ):
            raise ValueError("P5 reviewed ledger does not bind the frozen outer subject hashes")
    expected = build_phase2b_pending_protocol(
        ledger_sha256=ledger_sha256,
        source_binding=source_binding,
        candidate_fold_status=statuses,
    )
    for name in (
        "parent_protocol", "source_binding", "experiment", "split", "upstream_training",
        "models", "model_recipes", "calibration", "checkpoint_selection", "evaluation",
        "execution", "ledger", "hashes",
    ):
        if manifest.get(name) != expected.get(name):
            raise ValueError(f"P5 Phase 2B protocol field/hash mismatch: {name}")
    approval = manifest.get("approval", {})
    if not require_approved:
        if approval != expected["approval"] or manifest.get("status") != "DRAFT_NOT_EXECUTABLE":
            raise ValueError("P5 Phase 2B pending approval record changed")
        return seal
    if approval.get("status") != APPROVED:
        raise PermissionError("P5 Phase 2B protocol approval is PENDING or absent")
    if manifest.get("status") != "APPROVED_EXECUTABLE":
        raise PermissionError("P5 Phase 2B approved protocol status is not executable")
    # Delayed import avoids a module cycle while ensuring creation and runtime
    # gates apply the same strict human-input validation.
    from p5.approval_workflow import (
        validate_protocol_approval_input, validate_reviewed_ledger,
    )
    validate_protocol_approval_input(
        approval, expected_pending_sha256=expected["seal_sha256"],
    )
    if review_binding is None:
        raise PermissionError("P5 Phase 2B approval requires a separately reviewed ledger")
    validate_reviewed_ledger(ledger, outer_binding={
        "full_outer_assignment_sha256": source_binding.get("full_outer_assignment_sha256"),
        "per_fold_subject_hashes": source_binding.get("per_fold_subject_hashes"),
    })
    for fold in CANDIDATE_FOLDS:
        authorize_fold(ledger, ledger_sha256, fold)
    return seal


def require_phase2b_authorization(
    manifest: Mapping[str, Any],
    ledger: Mapping[str, Any],
    ledger_sha256: str,
    *,
    source_binding: Mapping[str, Any],
    outer_fold: int | None = None,
    seed: int | None = None,
) -> None:
    validate_phase2b_protocol(
        manifest, ledger, ledger_sha256,
        source_binding=source_binding, require_approved=True,
    )
    if outer_fold is not None:
        if int(outer_fold) not in CANDIDATE_FOLDS:
            raise PermissionError("P5 Phase 2B outer fold is not predeclared")
        authorize_fold(ledger, ledger_sha256, int(outer_fold))
    if seed is not None and int(seed) not in MODEL_SEEDS:
        raise PermissionError("P5 Phase 2B seed is not predeclared")


def load_phase2b_protocol(path: str | Path = PHASE2B_DRAFT_PATH) -> dict[str, Any]:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"P5 Phase 2B protocol is missing: {source}")
    document = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError("P5 Phase 2B protocol must be a JSON object")
    verify_record_seal(document, label="P5 Phase 2B protocol")
    return document

