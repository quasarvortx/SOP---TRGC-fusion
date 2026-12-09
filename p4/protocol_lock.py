"""Immutable, patient-free protocol locks for P4 Stage C experiments."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from p4.reliability_models import FACTORIAL_VARIANTS


LOCK_VERSION = "p4-stage-c-protocol-lock-v1"
STAGE_C_VERSION = "p4-stage-c-factorial-v2-locked"
PENDING = "PENDING"
APPROVED = "APPROVED"

VARIANT_ORDER = tuple(FACTORIAL_VARIANTS)
TRAINING_FIELDS = (
    "learning_rate", "batch_size", "accumulation_steps", "epoch_limit",
    "patience", "weight_decay", "dropout", "hidden_dim",
)
SELECTION_SPEC = {
    "fit_role": "fit",
    "selection_role": "monitor",
    "development_used_for_selection": False,
    "primary_metric": "auprc",
    "tie_break_metric": "auroc",
    "improvement_epsilon": 1e-6,
}
EVALUATION_SPEC = {
    "development_use": "one_time_evaluation_only",
    "metrics": ["auroc", "auprc", "brier", "log_loss"],
    "metric_direction": {
        "auroc": "higher_is_better", "auprc": "higher_is_better",
        "brier": "lower_is_better", "log_loss": "lower_is_better",
    },
    "comparators": ["ehr_only_v2", "frozen_mlp_v2", "safe_trcg_v2", "p4_null"],
    "uncertainty": "subject_clustered_paired_bootstrap_95ci",
    "bootstrap_replicates": 2000,
    "bootstrap_seed": 4242,
    "confidence_interval": "percentile_2.5_97.5",
    "matching": ["stay_id", "subject_id", "label"],
    "subgroups": {
        "image_age_hours": ["0_to_6", "gt6_to_12", "gt12_to_24", "gt24_to_48"],
        "clinical_change": ["unavailable", "fit_tertile_1", "fit_tertile_2", "fit_tertile_3"],
        "quality_proxy": ["unavailable", "available_low_proxy_reliability", "available_other"],
    },
    "development_driven_model_selection": False,
}


def _canonical_hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _json_copy(value: Any) -> Any:
    return json.loads(json.dumps(value, sort_keys=True))


def _sealed(payload: Mapping[str, Any]) -> dict[str, Any]:
    result = _json_copy(dict(payload))
    result.pop("manifest_sha256", None)
    result["manifest_sha256"] = _canonical_hash(result)
    return result


def _verify_hash(manifest: Mapping[str, Any]) -> str:
    payload = _json_copy(dict(manifest))
    recorded = payload.pop("manifest_sha256", None)
    actual = _canonical_hash(payload)
    if not isinstance(recorded, str) or recorded != actual:
        raise ValueError("P4 protocol-lock manifest hash mismatch")
    return recorded


def _positive_int_list(values: Sequence[int], name: str, *, allow_zero: bool) -> list[int]:
    normalized = sorted({int(value) for value in values})
    lower = 0 if allow_zero else 1
    if not normalized or any(value < lower for value in normalized):
        raise ValueError(f"P4 protocol-lock {name} must be a nonempty valid integer list")
    return normalized


def _validated_training(training: Mapping[str, Any]) -> dict[str, Any]:
    if set(training) != set(TRAINING_FIELDS):
        raise ValueError("P4 protocol-lock training fields are incomplete or unexpected")
    result = {name: training[name] for name in TRAINING_FIELDS}
    integer_fields = ("batch_size", "accumulation_steps", "epoch_limit", "patience", "hidden_dim")
    float_fields = ("learning_rate", "weight_decay", "dropout")
    for name in integer_fields:
        if isinstance(result[name], bool) or int(result[name]) != result[name] or int(result[name]) < 1:
            raise ValueError(f"P4 protocol-lock training field is invalid: {name}")
        result[name] = int(result[name])
    for name in float_fields:
        result[name] = float(result[name])
    if result["learning_rate"] <= 0 or result["weight_decay"] < 0:
        raise ValueError("P4 protocol-lock optimizer values are invalid")
    if not 0 <= result["dropout"] < 1:
        raise ValueError("P4 protocol-lock dropout is invalid")
    return result


def build_draft_protocol_manifest(
    *,
    p4_protocol_version: str,
    clinical_feature_version: str,
    clinical_variable_names: Sequence[str],
    quality_feature_version: str,
    selected_outer_folds: Sequence[int],
    selected_seeds: Sequence[int],
    split_fingerprint: str,
    context_transform_hash: str,
    resolved_config_hash: str,
    source_hashes: Mapping[str, str],
    upstream_hashes: Mapping[str, str],
    initialization_seed: int,
    initial_state_sha256: str,
    training: Mapping[str, Any],
    stage_c_code_sha256: str,
) -> dict[str, Any]:
    """Build a hash-sealed draft. This function never grants approval."""
    names = [str(name) for name in clinical_variable_names]
    if not names or len(names) != len(set(names)):
        raise ValueError("P4 clinical-variable specification must be ordered, nonempty, and unique")
    folds = _positive_int_list(selected_outer_folds, "outer folds", allow_zero=False)
    seeds = _positive_int_list(selected_seeds, "seeds", allow_zero=True)
    seed = int(initialization_seed)
    if seed not in seeds:
        raise ValueError("P4 shared initialization seed is not in the predeclared seed schedule")
    payload = {
        "lock_version": LOCK_VERSION,
        "stage_c_version": STAGE_C_VERSION,
        "p4_protocol_version": str(p4_protocol_version),
        "clinical_specification": {
            "feature_version": str(clinical_feature_version),
            "variable_names": names,
            "approval_status": PENDING,
        },
        "quality_feature_version": str(quality_feature_version),
        "experiment": {
            "selected_outer_folds": folds,
            "selected_seeds": seeds,
            "factorial_variants": list(VARIANT_ORDER),
        },
        "context": {
            "split_fingerprint": str(split_fingerprint),
            "context_transform_hash": str(context_transform_hash),
            "resolved_config_hash": str(resolved_config_hash),
            "source_hashes": dict(source_hashes),
        },
        "upstream_hashes": dict(upstream_hashes),
        "initialization": {
            "seed": seed,
            "trainable_state_sha256": str(initial_state_sha256),
        },
        "training": _validated_training(training),
        "checkpoint_selection": copy.deepcopy(SELECTION_SPEC),
        "evaluation": copy.deepcopy(EVALUATION_SPEC),
        "code": {"stage_c_source_sha256": str(stage_c_code_sha256)},
        "approval": {
            "status": PENDING,
            "approved_by": None,
            "approval_reference": None,
            "approved_at": None,
        },
    }
    if any(not str(value) for value in (
        p4_protocol_version, clinical_feature_version, quality_feature_version,
        split_fingerprint, context_transform_hash, resolved_config_hash,
        initial_state_sha256, stage_c_code_sha256,
    )):
        raise ValueError("P4 protocol-lock contains an empty required provenance value")
    return _sealed(payload)


def approve_protocol_manifest(
    draft: Mapping[str, Any], *, approved_by: str,
    approval_reference: str, approved_at: str,
) -> dict[str, Any]:
    """Record an explicit external approval; never infer or auto-create one."""
    _verify_hash(draft)
    if draft.get("approval", {}).get("status") != PENDING:
        raise ValueError("only a PENDING P4 protocol-lock draft may be approved")
    if any(not str(value).strip() for value in (approved_by, approval_reference, approved_at)):
        raise ValueError("explicit approver, approval reference, and approval timestamp are required")
    approved = _json_copy(dict(draft))
    approved.pop("manifest_sha256", None)
    approved["approval"] = {
        "status": APPROVED,
        "approved_by": str(approved_by).strip(),
        "approval_reference": str(approval_reference).strip(),
        "approved_at": str(approved_at).strip(),
    }
    approved["clinical_specification"]["approval_status"] = APPROVED
    return _sealed(approved)


def initial_trainable_state_sha256(model: torch.nn.Module) -> str:
    """Hash trainable names, shapes, dtypes, and exact initial tensor bytes."""
    digest = hashlib.sha256()
    trainable = [(name, parameter) for name, parameter in model.named_parameters()
                 if parameter.requires_grad]
    if not trainable:
        raise ValueError("P4 model has no trainable parameters to fingerprint")
    for name, parameter in trainable:
        tensor = parameter.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(json.dumps(list(tensor.shape), separators=(",", ":")).encode("ascii"))
        digest.update(tensor.numpy().tobytes(order="C"))
    return digest.hexdigest()


def stage_c_source_sha256(paths: Sequence[str | Path] | None = None) -> str:
    """Hash the Stage C implementation files that define locked behavior."""
    root = Path(__file__).resolve().parent
    selected = [root / name for name in (
        "protocol_lock.py", "reliability_models.py", "factorial_pipeline.py",
    )] if paths is None else [Path(path).resolve() for path in paths]
    digest = hashlib.sha256()
    for path in sorted(selected, key=lambda item: item.name):
        if not path.is_file():
            raise FileNotFoundError(f"P4 Stage C source file is missing: {path}")
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def validate_protocol_manifest(
    manifest: Mapping[str, Any], runtime: Mapping[str, Any],
) -> str:
    """Require an approved, untampered manifest that exactly matches runtime state."""
    fingerprint = _verify_hash(manifest)
    if manifest.get("lock_version") != LOCK_VERSION or manifest.get(
        "stage_c_version"
    ) != STAGE_C_VERSION:
        raise ValueError("P4 protocol-lock version is incompatible")
    approval = manifest.get("approval")
    clinical = manifest.get("clinical_specification")
    if not isinstance(approval, Mapping) or approval.get("status") != APPROVED:
        raise ValueError("P4 protocol-lock is PENDING or not explicitly approved")
    if not isinstance(clinical, Mapping) or clinical.get("approval_status") != APPROVED:
        raise ValueError("P4 clinical-variable specification is not approved")
    if any(not str(approval.get(name, "")).strip()
           for name in ("approved_by", "approval_reference", "approved_at")):
        raise ValueError("P4 protocol-lock approval record is incomplete")
    experiment = manifest.get("experiment")
    if not isinstance(experiment, Mapping) or experiment.get("factorial_variants") != list(VARIANT_ORDER):
        raise ValueError("P4 protocol-lock factorial variant set or order changed")
    if manifest.get("checkpoint_selection") != SELECTION_SPEC:
        raise ValueError("P4 monitor-only checkpoint selection rule changed")
    if manifest.get("evaluation") != EVALUATION_SPEC:
        raise ValueError("P4 prespecified evaluation definition changed")
    expected_training = _validated_training(runtime.get("training", {}))
    if manifest.get("training") != expected_training:
        raise ValueError("P4 runtime training hyperparameters differ from the protocol lock")
    if int(runtime.get("outer_fold", -1)) not in experiment.get("selected_outer_folds", []):
        raise ValueError("P4 runtime outer fold is not predeclared")
    initialization = manifest.get("initialization")
    if not isinstance(initialization, Mapping):
        raise ValueError("P4 protocol-lock initialization is missing")
    runtime_seed = int(runtime.get("seed", -1))
    if runtime_seed not in experiment.get("selected_seeds", []) or runtime_seed != int(
        initialization.get("seed", -2)
    ):
        raise ValueError("P4 runtime seed differs from the shared initialization seed")
    exact = {
        "p4_protocol_version": manifest.get("p4_protocol_version"),
        "clinical_feature_version": clinical.get("feature_version"),
        "clinical_variable_names": clinical.get("variable_names"),
        "quality_feature_version": manifest.get("quality_feature_version"),
        "split_fingerprint": manifest.get("context", {}).get("split_fingerprint"),
        "context_transform_hash": manifest.get("context", {}).get("context_transform_hash"),
        "resolved_config_hash": manifest.get("context", {}).get("resolved_config_hash"),
        "source_hashes": manifest.get("context", {}).get("source_hashes"),
        "upstream_hashes": manifest.get("upstream_hashes"),
        "initialization_seed": initialization.get("seed"),
        "initial_state_sha256": initialization.get("trainable_state_sha256"),
        "stage_c_code_sha256": manifest.get("code", {}).get("stage_c_source_sha256"),
    }
    mismatched = [name for name, expected in exact.items() if runtime.get(name) != expected]
    if mismatched:
        raise ValueError(f"P4 protocol-lock runtime provenance mismatch: {', '.join(mismatched)}")
    return fingerprint


def require_approved_protocol_manifest(manifest: Mapping[str, Any]) -> str:
    """Reject unsealed or pending manifests before any patient-bearing context access."""
    fingerprint = _verify_hash(manifest)
    approval = manifest.get("approval")
    clinical = manifest.get("clinical_specification")
    if not isinstance(approval, Mapping) or approval.get("status") != APPROVED:
        raise ValueError("P4 protocol-lock is PENDING or not explicitly approved")
    if not isinstance(clinical, Mapping) or clinical.get("approval_status") != APPROVED:
        raise ValueError("P4 clinical-variable specification is not approved")
    return fingerprint


def load_protocol_manifest(path: str | Path) -> dict[str, Any]:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"P4 protocol-lock manifest is missing: {source}")
    payload = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("P4 protocol-lock manifest must be a JSON object")
    _verify_hash(payload)
    return payload


def write_protocol_manifest(manifest: Mapping[str, Any], path: str | Path) -> Path:
    """Write a sealed manifest once; existing locks are immutable."""
    _verify_hash(manifest)
    destination = Path(path).expanduser().resolve()
    if destination.exists():
        raise FileExistsError(f"P4 protocol-lock manifest already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, destination)
    return destination
