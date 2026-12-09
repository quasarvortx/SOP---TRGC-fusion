"""Pending protocol successor for the repaired P5 historical outer partition."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from p5.hashing import canonical_hash, file_sha256, seal_record, verify_record_seal
from p5.ledger import authorize_fold, validate_examined_fold_ledger
from p5.phase2_protocol import PHASE2_DRAFT_PATH, load_phase2_protocol
from p5.protocol import MODEL_SEEDS, PRIMARY_MODELS
from p5.historical_outer import CANDIDATE_FOLDS, HISTORICAL_OUTER_SEED
from p5.v2_splitting import INNER_ROLE_SEED


PROTOCOL_VERSION = "p5-clean-v2-fold-identity"
PENDING = "PENDING"
APPROVED = "APPROVED"
REPO_ROOT = Path(__file__).resolve().parent.parent
V2_DRAFT_PATH = REPO_ROOT / "p5" / "protocol" / f"{PROTOCOL_VERSION}.PENDING.json"
V2_SOURCE_FILES = (
    "p5/hashing.py",
    "p5/historical_outer.py",
    "p5/v2_splitting.py",
    "p5/v2_provenance.py",
    "p5/v2_protocol.py",
    "p5/v2_training.py",
    "p5/training.py",
)


def _is_sha256(value: Any) -> bool:
    text = str(value).lower()
    return len(text) == 64 and all(character in "0123456789abcdef" for character in text)


def _source_hashes() -> dict[str, str]:
    return {relative: file_sha256(REPO_ROOT / relative) for relative in V2_SOURCE_FILES}


def _outer_binding(metadata: Mapping[str, Any]) -> dict[str, Any]:
    required = (
        "assignment_version", "source_manifest_sha256", "ordered_source_rows_sha256",
        "source_row_count", "subject_count", "splitter", "full_outer_assignment_sha256",
        "per_fold_subject_hashes", "per_fold_subject_counts", "per_fold_stay_counts",
        "historical_evidence", "historical_equivalence", "pairwise_subject_disjoint",
        "all_subjects_assigned_once", "candidate_examined_intersections",
        "historical_validation_accessed", "historical_test_accessed",
    )
    if any(name not in metadata for name in required):
        raise ValueError("P5 v2 outer-assignment metadata is incomplete")
    binding = {name: metadata[name] for name in required}
    if binding["splitter"].get("random_state") != HISTORICAL_OUTER_SEED:
        raise ValueError("P5 v2 outer-assignment seed is incompatible")
    if binding["historical_equivalence"] != {"p3_fold0": True, "p4_fold1": True}:
        raise ValueError("P5 v2 outer-assignment historical equivalence is absent")
    if binding["pairwise_subject_disjoint"] is not True or binding[
        "all_subjects_assigned_once"
    ] is not True:
        raise ValueError("P5 v2 outer assignment is not a complete subject partition")
    if any(int(value) for value in binding["candidate_examined_intersections"].values()):
        raise ValueError("P5 v2 candidate fold overlaps examined subjects")
    hashes = (
        binding["source_manifest_sha256"], binding["ordered_source_rows_sha256"],
        binding["full_outer_assignment_sha256"],
        *binding["per_fold_subject_hashes"].values(),
        *binding["historical_evidence"].values(),
    )
    if any(not _is_sha256(value) for value in hashes):
        raise ValueError("P5 v2 outer-assignment hash is invalid")
    return json.loads(json.dumps(binding, sort_keys=True))


def _configuration_payload(manifest: Mapping[str, Any]) -> dict[str, Any]:
    return {
        name: manifest[name]
        for name in (
            "protocol_version", "parent_protocol", "data_source", "experiment", "split",
            "outer_assignment", "upstream_training", "models", "model_recipes",
            "calibration", "checkpoint_selection", "evaluation", "training_interfaces",
            "clinical_feature_governance", "ledger",
        )
    }


def build_v2_pending_protocol(
    *,
    ledger_sha256: str,
    outer_metadata: Mapping[str, Any],
    corrected_p1r_run_marker_sha256: str,
) -> dict[str, Any]:
    if not _is_sha256(corrected_p1r_run_marker_sha256):
        raise ValueError("P5 v2 corrected P1R marker hash is invalid")
    parent = load_phase2_protocol(PHASE2_DRAFT_PATH)
    outer = _outer_binding(outer_metadata)
    source_hashes = _source_hashes()
    document: dict[str, Any] = {
        "protocol_version": PROTOCOL_VERSION,
        "status": "DRAFT_NOT_EXECUTABLE",
        "parent_protocol": {
            "protocol_version": parent["protocol_version"],
            "manifest_path": "p5/protocol/p5-clean-v1-phase2a.PENDING.json",
            "manifest_file_sha256": file_sha256(PHASE2_DRAFT_PATH),
            "manifest_seal_sha256": parent["seal_sha256"],
            "mutated_in_place": False,
        },
        "data_source": {
            **parent["data_source"],
            "source_order": "corrected_p1r_train_rows_in_exact_historical_order",
        },
        "experiment": {
            "candidate_outer_folds": list(CANDIDATE_FOLDS),
            "seeds": list(MODEL_SEEDS),
            "historical_outer_seed": HISTORICAL_OUTER_SEED,
            "inner_role_seed": INNER_ROLE_SEED,
        },
        "split": {
            **parent["split"],
            "outer_assignment_mode": "frozen_historical_assignment_only",
            "outer_seed_independent_of_model_and_inner_seeds": True,
        },
        "outer_assignment": outer,
        "upstream_training": parent["upstream_training"],
        "models": list(PRIMARY_MODELS),
        "model_recipes": parent["model_recipes"],
        "calibration": parent["calibration"],
        "checkpoint_selection": parent["checkpoint_selection"],
        "evaluation": parent["evaluation"],
        "training_interfaces": {
            **parent["phase2a_interfaces"],
            "real_data_adapter_status": "OUTER_IDENTITY_REPAIRED_PHASE2B_NOT_IMPLEMENTED",
            "outer_assignment_required_in_checkpoint_contract": True,
            "legacy_p5_v1_production_contracts_accepted": False,
        },
        "clinical_feature_governance": parent["clinical_feature_governance"],
        "ledger": {
            "version": "p5-examined-fold-ledger-v1",
            "sha256": str(ledger_sha256),
            "candidate_fold_status": {str(fold): PENDING for fold in CANDIDATE_FOLDS},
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
            "source_artifacts": {
                "corrected_p1r_run_marker_sha256": str(corrected_p1r_run_marker_sha256),
                "corrected_training_manifest_sha256": outer["source_manifest_sha256"],
                "ordered_training_rows_sha256": outer["ordered_source_rows_sha256"],
                "full_outer_assignment_sha256": outer["full_outer_assignment_sha256"],
            },
        },
    }
    document["hashes"]["configuration_sha256"] = canonical_hash(
        _configuration_payload(document)
    )
    return seal_record(document)


def validate_v2_protocol(
    manifest: Mapping[str, Any],
    ledger: Mapping[str, Any],
    ledger_sha256: str,
    *,
    outer_metadata: Mapping[str, Any],
    require_approved: bool,
) -> str:
    seal = verify_record_seal(manifest, label="P5 v2 fold-identity protocol")
    validate_examined_fold_ledger(ledger)
    if manifest.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError("P5 v2 fold-identity protocol version mismatch")
    if manifest.get("ledger", {}).get("sha256") != ledger_sha256:
        raise ValueError("P5 v2 examined-fold ledger hash mismatch")
    marker_hash = manifest.get("hashes", {}).get("source_artifacts", {}).get(
        "corrected_p1r_run_marker_sha256"
    )
    expected = build_v2_pending_protocol(
        ledger_sha256=ledger_sha256,
        outer_metadata=outer_metadata,
        corrected_p1r_run_marker_sha256=marker_hash,
    )
    for name in (
        "parent_protocol", "data_source", "experiment", "split", "outer_assignment",
        "upstream_training", "models", "model_recipes", "calibration",
        "checkpoint_selection", "evaluation", "training_interfaces",
        "clinical_feature_governance", "ledger", "hashes",
    ):
        if manifest.get(name) != expected.get(name):
            raise ValueError(f"P5 v2 protocol field/hash mismatch: {name}")
    approval = manifest.get("approval", {})
    if not require_approved:
        if approval != expected["approval"]:
            raise ValueError("P5 v2 pending approval record changed")
        return seal
    if approval.get("status") != APPROVED:
        raise PermissionError("P5 v2 protocol approval is PENDING or absent")
    required = ("approved_by", "approved_at", "approval_reference", "reviewed_pending_manifest_sha256")
    if any(not str(approval.get(name, "")).strip() for name in required):
        raise PermissionError("P5 v2 reviewer approval record is incomplete")
    if approval["reviewed_pending_manifest_sha256"] != expected["seal_sha256"]:
        raise PermissionError("P5 v2 approval does not bind the exact pending protocol")
    for fold in CANDIDATE_FOLDS:
        authorize_fold(ledger, ledger_sha256, fold)
    return seal


def require_v2_training_authorization(
    manifest: Mapping[str, Any],
    ledger: Mapping[str, Any],
    ledger_sha256: str,
    *,
    outer_fold: int,
    seed: int,
    outer_metadata: Mapping[str, Any],
) -> None:
    validate_v2_protocol(
        manifest, ledger, ledger_sha256,
        outer_metadata=outer_metadata, require_approved=True,
    )
    if int(outer_fold) not in CANDIDATE_FOLDS:
        raise PermissionError("P5 v2 outer fold is not predeclared")
    if int(seed) not in MODEL_SEEDS:
        raise PermissionError("P5 v2 model seed is not predeclared")
    authorize_fold(ledger, ledger_sha256, int(outer_fold))


def load_v2_protocol(path: str | Path = V2_DRAFT_PATH) -> dict[str, Any]:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"P5 v2 protocol is missing: {source}")
    document = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError("P5 v2 protocol must be a JSON object")
    verify_record_seal(document, label="P5 v2 fold-identity protocol")
    return document

