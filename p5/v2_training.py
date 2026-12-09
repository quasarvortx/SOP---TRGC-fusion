"""Assignment-bound training contracts for p5-clean-v2-fold-identity.

The Phase-2A trainer remains frozen.  This module composes its checkpoint and
resume primitives while binding every v2 contract to the historical outer
assignment through reserved, hash-validated upstream fields.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn

from p5.hashing import canonical_hash
from p5.modeling import MODEL_SPECS
from p5.training import (
    TrainingContract,
    restore_training_checkpoint,
    save_training_checkpoint,
    validate_training_contract,
)
from p5.v2_protocol import PROTOCOL_VERSION, require_v2_training_authorization


OUTER_ASSIGNMENT_KEY = "p5_v2_historical_outer_assignment"
ORDERED_SOURCE_KEY = "p5_v2_ordered_source_rows"
SPLIT_CONTRACT_KEY = "p5_v2_split_contract"


def _split_contract_hash(
    *, outer_assignment_sha256: str, ordered_source_rows_sha256: str,
    outer_fold: int, inner_role_seed: int,
) -> str:
    return canonical_hash({
        "protocol_version": PROTOCOL_VERSION,
        "outer_assignment_sha256": outer_assignment_sha256,
        "ordered_source_rows_sha256": ordered_source_rows_sha256,
        "outer_fold": int(outer_fold),
        "inner_role_seed": int(inner_role_seed),
    })


def bind_v2_training_contract(
    base: TrainingContract,
    *,
    outer_metadata: Mapping[str, Any],
    outer_fold: int,
    inner_role_seed: int,
) -> TrainingContract:
    """Return a contract whose fingerprint includes the frozen outer identity."""

    if not base.protocol_version.startswith(PROTOCOL_VERSION):
        raise ValueError("P5 v2 training contract protocol version mismatch")
    assignment = str(outer_metadata.get("full_outer_assignment_sha256", ""))
    ordered = str(outer_metadata.get("ordered_source_rows_sha256", ""))
    upstream = dict(base.upstream_hashes)
    upstream.update({
        OUTER_ASSIGNMENT_KEY: assignment,
        ORDERED_SOURCE_KEY: ordered,
        SPLIT_CONTRACT_KEY: _split_contract_hash(
            outer_assignment_sha256=assignment,
            ordered_source_rows_sha256=ordered,
            outer_fold=outer_fold,
            inner_role_seed=inner_role_seed,
        ),
    })
    bound = replace(base, upstream_hashes=upstream)
    validate_v2_training_contract(
        bound, outer_metadata=outer_metadata, outer_fold=outer_fold,
        inner_role_seed=inner_role_seed,
    )
    return bound


def validate_v2_training_contract(
    contract: TrainingContract,
    *,
    outer_metadata: Mapping[str, Any],
    outer_fold: int,
    inner_role_seed: int,
) -> str:
    validate_training_contract(
        contract, expected_model=contract.model_name, expected_seed=contract.seed,
    )
    if not contract.protocol_version.startswith(PROTOCOL_VERSION):
        raise ValueError("P5 v2 training contract protocol version mismatch")
    assignment = str(outer_metadata.get("full_outer_assignment_sha256", ""))
    ordered = str(outer_metadata.get("ordered_source_rows_sha256", ""))
    required = {
        OUTER_ASSIGNMENT_KEY: assignment,
        ORDERED_SOURCE_KEY: ordered,
        SPLIT_CONTRACT_KEY: _split_contract_hash(
            outer_assignment_sha256=assignment,
            ordered_source_rows_sha256=ordered,
            outer_fold=outer_fold,
            inner_role_seed=inner_role_seed,
        ),
    }
    for name, expected in required.items():
        if contract.upstream_hashes.get(name) != expected:
            raise ValueError(f"P5 v2 training contract frozen split mismatch: {name}")
    return contract.fingerprint


def _settings(model_name: str, manifest: Mapping[str, Any]) -> dict[str, Any]:
    recipe = (
        manifest["upstream_training"]["ehr_encoder"]
        if model_name == "ehr" else manifest["model_recipes"][model_name]
    )
    return {
        "learning_rate": float(recipe["learning_rate"]),
        "weight_decay": float(recipe["weight_decay"]),
        "batch_size": int(recipe["batch_size"]),
        "accumulation_steps": int(recipe.get("accumulation_steps", 1)),
        "epoch_limit": int(recipe["epoch_limit"]),
        "patience": int(recipe["patience"]),
    }


def build_v2_authorized_training_contract(
    manifest: Mapping[str, Any],
    ledger: Mapping[str, Any],
    ledger_sha256: str,
    *,
    outer_metadata: Mapping[str, Any],
    outer_fold: int,
    inner_role_seed: int,
    seed: int,
    model_name: str,
    split_fingerprint: str,
    fit_subject_hash: str,
    monitor_subject_hash: str,
    preprocessing_fit_subject_hash: str,
    upstream_hashes: Mapping[str, str],
    source_artifact_hashes: Mapping[str, str],
) -> TrainingContract:
    require_v2_training_authorization(
        manifest, ledger, ledger_sha256, outer_fold=outer_fold, seed=seed,
        outer_metadata=outer_metadata,
    )
    if model_name not in MODEL_SPECS or model_name not in manifest.get("models", ()):
        raise ValueError("P5 v2 model is not declared")
    if dict(source_artifact_hashes) != manifest.get("hashes", {}).get("source_artifacts", {}):
        raise ValueError("P5 v2 runtime source/outer artifact hash mismatch")
    base = TrainingContract(
        protocol_version=PROTOCOL_VERSION,
        protocol_seal_sha256=str(manifest["seal_sha256"]),
        ledger_sha256=str(ledger_sha256),
        split_fingerprint=str(split_fingerprint),
        source_code_sha256=str(manifest["hashes"]["source_code_sha256"]),
        configuration_sha256=str(manifest["hashes"]["configuration_sha256"]),
        upstream_hashes=dict(upstream_hashes),
        training_settings=_settings(model_name, manifest),
        model_name=model_name, seed=int(seed),
        loss_mode=str(manifest["model_recipes"][model_name]["loss"]),
        preprocessing_fit_subject_hash=str(preprocessing_fit_subject_hash),
        fit_subject_hash=str(fit_subject_hash), monitor_subject_hash=str(monitor_subject_hash),
        historical_validation_accessed=False, historical_test_accessed=False,
        outer_evaluation_accessed=False, authorization_status="APPROVED",
        synthetic_test_only=False,
    )
    return bind_v2_training_contract(
        base, outer_metadata=outer_metadata, outer_fold=outer_fold,
        inner_role_seed=inner_role_seed,
    )


def save_v2_training_checkpoint(
    checkpoint_path: str | Path,
    sidecar_path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    contract: TrainingContract,
    training_state: Mapping[str, Any],
    outer_metadata: Mapping[str, Any],
    outer_fold: int,
    inner_role_seed: int,
) -> None:
    validate_v2_training_contract(
        contract, outer_metadata=outer_metadata, outer_fold=outer_fold,
        inner_role_seed=inner_role_seed,
    )
    save_training_checkpoint(
        checkpoint_path, sidecar_path, model=model, optimizer=optimizer,
        contract=contract, training_state=training_state,
    )


def restore_v2_training_checkpoint(
    checkpoint_path: str | Path,
    sidecar_path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    expected_contract: TrainingContract,
    outer_metadata: Mapping[str, Any],
    outer_fold: int,
    inner_role_seed: int,
) -> dict[str, Any]:
    validate_v2_training_contract(
        expected_contract, outer_metadata=outer_metadata, outer_fold=outer_fold,
        inner_role_seed=inner_role_seed,
    )
    return restore_training_checkpoint(
        checkpoint_path, sidecar_path, model=model, optimizer=optimizer,
        expected_contract=expected_contract,
    )

