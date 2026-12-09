"""Versioned p5-clean-v1 protocol manifest and training authorization gate."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from p5.hashing import canonical_hash, file_sha256, seal_record, verify_record_seal
from p5.ledger import (
    LEDGER_VERSION,
    FoldAuthorization,
    authorize_fold,
    validate_examined_fold_ledger,
)


PROTOCOL_VERSION = "p5-clean-v1"
PENDING = "PENDING"
APPROVED = "APPROVED"
PRIMARY_MODELS = (
    "ehr", "frozen_mlp", "safe_trcg", "p4_null_w", "p4_a_w", "p5_null_u",
)
CANDIDATE_OUTER_FOLDS = (2, 3, 4)
MODEL_SEEDS = (42, 43, 44)
SPLIT_SEED = 42005
METRICS = ("auroc", "auprc", "brier", "log_loss")
SOURCE_FILES = (
    "p5/__main__.py",
    "p5/cli.py",
    "p5/hashing.py",
    "p5/ledger.py",
    "p5/splitting.py",
    "p5/provenance.py",
    "p5/protocol.py",
)
REPO_ROOT = Path(__file__).resolve().parent.parent


def _is_sha256(value: Any) -> bool:
    text = str(value)
    return len(text) == 64 and all(character in "0123456789abcdef" for character in text.lower())


UPSTREAM_TRAINING = {
    "ehr_encoder": {
        "initialization": "random",
        "optimizer": "adamw",
        "learning_rate": 3e-4,
        "weight_decay": 1e-4,
        "batch_size": 16,
        "accumulation_steps": 8,
        "epoch_limit": 50,
        "patience": 8,
        "amp_on_cuda": True,
        "fit_role": "fit",
        "selection_role": "monitor",
    },
    "cxr_encoder": {
        "initialization": "verified_imagenet_resnet34_b627a593",
        "optimizer": "adamw",
        "learning_rate": 2e-5,
        "weight_decay": 1e-4,
        "batch_size": 1,
        "accumulation_steps": 8,
        "epoch_limit": 50,
        "patience": 8,
        "amp_on_cuda": True,
        "freeze_batchnorm_running_statistics": True,
        "fit_role": "fit",
        "selection_role": "monitor",
    },
    "temporal_alignment": {
        "optimizer": "adamw",
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,
        "requested_batch_size": 128,
        "small_anchor_batch_policy": "reduce_batch_and_disable_drop_last",
        "epoch_limit": 50,
        "patience": 8,
        "fit_role": "fit",
        "selection_role": "monitor",
    },
}

MODEL_RECIPES = {
    "ehr": {
        "loss": "fit_weighted_bce",
        "checkpoint_selection": "monitor_auprc_then_auroc",
    },
    "frozen_mlp": {
        "learning_rate": 3e-4, "batch_size": 128, "epoch_limit": 30,
        "patience": 6, "weight_decay": 1e-4, "hidden_dim": 256,
        "fusion_dim": 128, "dropout": 0.2, "loss": "fit_weighted_bce",
        "checkpoint_selection": "monitor_auprc_then_auroc",
    },
    "safe_trcg": {
        "learning_rate": 3e-5, "batch_size": 128, "epoch_limit": 30,
        "patience": 6, "weight_decay": 1e-4,
        "loss": "fit_weighted_bce_plus_predeclared_safe_age_penalty",
        "checkpoint_selection": "monitor_auprc_then_auroc",
    },
    "p4_null_w": {
        "learning_rate": 3e-5, "batch_size": 128, "accumulation_steps": 1,
        "epoch_limit": 30, "patience": 6, "weight_decay": 1e-4,
        "dropout": 0.2, "hidden_dim": 128, "loss": "fit_weighted_bce",
        "checkpoint_selection": "monitor_auprc_then_auroc",
    },
    "p4_a_w": {
        "learning_rate": 3e-5, "batch_size": 128, "accumulation_steps": 1,
        "epoch_limit": 30, "patience": 6, "weight_decay": 1e-4,
        "dropout": 0.2, "hidden_dim": 128, "loss": "fit_weighted_bce",
        "checkpoint_selection": "monitor_auprc_then_auroc",
    },
    "p5_null_u": {
        "learning_rate": 3e-5, "batch_size": 128, "accumulation_steps": 1,
        "epoch_limit": 30, "patience": 6, "weight_decay": 1e-4,
        "dropout": 0.2, "hidden_dim": 128, "loss": "unweighted_bce",
        "checkpoint_selection": "monitor_auprc_then_auroc",
    },
}

CALIBRATION_SPEC = {
    "method": "positive_slope_affine_platt",
    "fit_role": "calibration",
    "objective": "unweighted_binary_log_loss",
    "sample_weighting": "equal_total_weight_per_subject",
    "input": "frozen_raw_logits",
    "selection_uses_outer_evaluation": False,
}

EVALUATION_SPEC = {
    "classification": "internal_outer_fold_replication_not_independent_final_test",
    "metrics": list(METRICS),
    "bootstrap": {
        "unit": "subject",
        "paired": True,
        "replicates": 2000,
        "seed": 4242,
        "confidence_level": 0.95,
    },
    "outer_evaluation_used_for_model_selection": False,
    "historical_validation_accessed": False,
    "historical_test_accessed": False,
}

DATA_SOURCE_SPEC = {
    "cohort": "corrected_p1r_train_only",
    "prediction_hour": 48.0,
    "historical_validation_accessed": False,
    "historical_test_accessed": False,
}

EXPERIMENT_SPEC = {
    "candidate_outer_folds": list(CANDIDATE_OUTER_FOLDS),
    "seeds": list(MODEL_SEEDS),
    "split_seed": SPLIT_SEED,
}

SPLIT_SPEC = {
    "outer_folds": 5,
    "assign_outer_evaluation_first": True,
    "inner_roles": ["fit", "monitor", "calibration"],
    "inner_subject_ratios": {"fit": 0.6, "monitor": 0.2, "calibration": 0.2},
    "subject_disjoint": True,
    "outcome_aware_grouping": "stratified_group_kfold",
    "preprocessing_fit_role": "fit",
}

CHECKPOINT_SELECTION_SPEC = {
    "role": "monitor",
    "primary": "auprc",
    "tie_break": "auroc",
    "outer_evaluation_selection": False,
}


def current_source_hashes() -> dict[str, str]:
    result: dict[str, str] = {}
    for relative in SOURCE_FILES:
        path = REPO_ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(f"P5 protocol source file is missing: {path}")
        result[relative] = file_sha256(path)
    return result


def _configuration_payload(record: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "protocol_version": record.get("protocol_version"),
        "data_source": record.get("data_source"),
        "experiment": record.get("experiment"),
        "split": record.get("split"),
        "upstream_training": record.get("upstream_training"),
        "models": record.get("models"),
        "model_recipes": record.get("model_recipes"),
        "calibration": record.get("calibration"),
        "checkpoint_selection": record.get("checkpoint_selection"),
        "evaluation": record.get("evaluation"),
    }


def build_pending_protocol(
    ledger: Mapping[str, Any], ledger_sha256: str,
) -> dict[str, Any]:
    validate_examined_fold_ledger(ledger)
    sources = current_source_hashes()
    document: dict[str, Any] = {
        "protocol_version": PROTOCOL_VERSION,
        "data_source": DATA_SOURCE_SPEC,
        "ledger": {
            "version": LEDGER_VERSION,
            "sha256": str(ledger_sha256),
        },
        "experiment": EXPERIMENT_SPEC,
        "split": SPLIT_SPEC,
        "upstream_training": UPSTREAM_TRAINING,
        "models": list(PRIMARY_MODELS),
        "model_recipes": MODEL_RECIPES,
        "calibration": CALIBRATION_SPEC,
        "checkpoint_selection": CHECKPOINT_SELECTION_SPEC,
        "evaluation": EVALUATION_SPEC,
        "approval": {
            "status": PENDING,
            "approved_by": None,
            "approved_at": None,
            "approval_reference": None,
            "reviewed_manifest_sha256": None,
        },
        "hashes": {
            "source_files": sources,
            "source_code_sha256": canonical_hash(sources),
            "source_artifacts": {
                "corrected_p1r_run_marker_sha256": None,
                "corrected_training_manifest_sha256": None,
            },
        },
    }
    document["hashes"]["configuration_sha256"] = canonical_hash(
        _configuration_payload(document)
    )
    return seal_record(document)


def validate_protocol_manifest(
    manifest: Mapping[str, Any],
    ledger: Mapping[str, Any],
    ledger_sha256: str,
    *,
    require_approved: bool,
) -> str:
    seal = verify_record_seal(manifest, label="P5 protocol manifest")
    validate_examined_fold_ledger(ledger)
    if manifest.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError("P5 protocol version is incompatible")
    if manifest.get("models") != list(PRIMARY_MODELS):
        raise ValueError("P5 primary model set changed")
    if manifest.get("data_source") != DATA_SOURCE_SPEC:
        raise ValueError("P5 corrected data-source specification changed")
    if manifest.get("experiment") != EXPERIMENT_SPEC:
        raise ValueError("P5 experiment fold/seed specification changed")
    if manifest.get("split") != SPLIT_SPEC:
        raise ValueError("P5 four-role split specification changed")
    if manifest.get("upstream_training") != UPSTREAM_TRAINING:
        raise ValueError("P5 upstream training settings changed")
    if manifest.get("model_recipes") != MODEL_RECIPES:
        raise ValueError("P5 model recipes changed")
    if manifest.get("calibration") != CALIBRATION_SPEC:
        raise ValueError("P5 calibration specification changed")
    if manifest.get("checkpoint_selection") != CHECKPOINT_SELECTION_SPEC:
        raise ValueError("P5 checkpoint-selection specification changed")
    if manifest.get("evaluation") != EVALUATION_SPEC:
        raise ValueError("P5 evaluation specification changed")
    ledger_record = manifest.get("ledger", {})
    if ledger_record.get("version") != LEDGER_VERSION or ledger_record.get(
        "sha256"
    ) != ledger_sha256:
        raise ValueError("P5 protocol examined-fold ledger hash mismatch")

    hashes = manifest.get("hashes", {})
    actual_sources = current_source_hashes()
    if hashes.get("source_files") != actual_sources or hashes.get(
        "source_code_sha256"
    ) != canonical_hash(actual_sources):
        raise ValueError("P5 protocol source hash mismatch")
    if hashes.get("configuration_sha256") != canonical_hash(_configuration_payload(manifest)):
        raise ValueError("P5 protocol configuration hash mismatch")

    approval = manifest.get("approval", {})
    if require_approved:
        if approval.get("status") != APPROVED:
            raise PermissionError("P5 protocol approval is PENDING or absent")
        required = (
            "approved_by", "approved_at", "approval_reference", "reviewed_manifest_sha256",
        )
        if any(not str(approval.get(name, "")).strip() for name in required):
            raise PermissionError("P5 protocol reviewer approval record is incomplete")
        if len(str(approval["reviewed_manifest_sha256"])) != 64:
            raise PermissionError("P5 reviewed pending-manifest hash is invalid")
        pending_basis = json.loads(json.dumps(dict(manifest), sort_keys=True))
        pending_basis.pop("seal_sha256", None)
        pending_basis["approval"] = {
            "status": PENDING,
            "approved_by": None,
            "approved_at": None,
            "approval_reference": None,
            "reviewed_manifest_sha256": None,
        }
        expected_reviewed = canonical_hash(pending_basis)
        if approval["reviewed_manifest_sha256"] != expected_reviewed:
            raise PermissionError("P5 approval does not bind the exact reviewed pending-manifest")
        source_artifacts = hashes.get("source_artifacts", {})
        required_artifacts = (
            "corrected_p1r_run_marker_sha256",
            "corrected_training_manifest_sha256",
        )
        if any(not _is_sha256(source_artifacts.get(name)) for name in required_artifacts):
            raise PermissionError("P5 corrected-source artifact hashes are incomplete or invalid")
        for fold in CANDIDATE_OUTER_FOLDS:
            authorize_fold(ledger, ledger_sha256, fold)
    elif approval.get("status") == PENDING:
        if any(approval.get(name) is not None for name in (
            "approved_by", "approved_at", "approval_reference", "reviewed_manifest_sha256",
        )):
            raise ValueError("P5 pending protocol contains a partial approval record")
    elif approval.get("status") != APPROVED:
        raise ValueError("P5 protocol approval state is invalid")
    return seal


def require_training_authorization(
    manifest: Mapping[str, Any],
    ledger: Mapping[str, Any],
    ledger_sha256: str,
    *,
    outer_fold: int,
    seed: int,
    source_artifact_hashes: Mapping[str, str] | None = None,
) -> FoldAuthorization:
    validate_protocol_manifest(
        manifest, ledger, ledger_sha256, require_approved=True,
    )
    if int(outer_fold) not in CANDIDATE_OUTER_FOLDS:
        raise PermissionError("P5 outer fold is not predeclared")
    if int(seed) not in MODEL_SEEDS:
        raise PermissionError("P5 model seed is not predeclared")
    expected_sources = manifest.get("hashes", {}).get("source_artifacts")
    if not isinstance(source_artifact_hashes, Mapping) or dict(
        source_artifact_hashes
    ) != expected_sources:
        raise ValueError("P5 runtime corrected-source hash mismatch")
    return authorize_fold(ledger, ledger_sha256, int(outer_fold))


def load_protocol_manifest(path: str | Path) -> dict[str, Any]:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"P5 protocol manifest is missing: {source}")
    document = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError("P5 protocol manifest must be a JSON object")
    verify_record_seal(document, label="P5 protocol manifest")
    return document

