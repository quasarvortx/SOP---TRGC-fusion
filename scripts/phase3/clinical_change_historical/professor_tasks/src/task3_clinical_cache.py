"""Task 3 supplemental clinical-change caches with fail-closed provenance.

This module reuses the frozen P1R/P4 formulas.  It never modifies P5
representations and does not expose training or evaluation functionality.
"""
from __future__ import annotations

import csv
import json
import hashlib
import os
import re
import shutil
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from p1r.ehr import VARIABLES
from p4.clinical_change import (
    CLINICAL_CHANGE_FEATURE_VERSION,
    PRIMARY_CHANGE_VARIABLES,
    RawClinicalChange,
    extract_raw_clinical_change,
    fit_clinical_change_scaler,
    transform_clinical_change,
)
from p5.hashing import (
    canonical_hash,
    file_sha256,
    ordered_string_hash,
    seal_record,
    verify_record_seal,
)
from p5.production_artifacts import CompletionContract, verify_stage_completion


TASK3_ROLES = ("fit", "monitor", "calibration", "outer_evaluation")
TASK3_SEEDS = (42, 43, 44)
CACHE_VERSION = "task3-clinical-supplement-v1"
TASK3_AUTHORIZATION_SCHEMA_VERSION = "task3-clinical-change-authorization-v1"
TASK3_ANALYSIS_VERSION = "trcg-professor-task3-clinical-change-v1"
GENERATED_ROOT = Path(__file__).resolve().parents[1] / "generated"
REPO_ROOT = Path(__file__).resolve().parents[2]

CLINICAL_TENSOR_FIELDS = (
    "clinical_pre_values",
    "clinical_post_values",
    "clinical_pre_available",
    "clinical_post_available",
    "clinical_pair_mask",
    "clinical_signed_raw",
    "clinical_signed_standardized",
    "clinical_absolute_standardized",
    "clinical_change_magnitude",
    "clinical_change_coverage",
    "clinical_post_observation_count",
    "clinical_post_variable_count",
    "clinical_post_observation_count_raw",
    "clinical_post_variable_count_raw",
    "clinical_change_available",
    "clinical_vector",
)
CACHE_FIELDS = (
    "stay_id", "subject_id", "label", "role", "cxr_hour", "cxr_age",
    *CLINICAL_TENSOR_FIELDS,
)
P5_PLACEHOLDER_FIELDS = (
    "clinical_signed_standardized",
    "clinical_absolute_standardized",
    "clinical_pair_mask",
    "clinical_change_magnitude",
    "clinical_change_coverage",
    "clinical_post_observation_count",
    "clinical_post_variable_count",
    "clinical_change_available",
)
CACHE_SCHEMA_SHA256 = canonical_hash({
    "cache_version": CACHE_VERSION,
    "feature_version": CLINICAL_CHANGE_FEATURE_VERSION,
    "variables": list(PRIMARY_CHANGE_VARIABLES),
    "fields": list(CACHE_FIELDS),
    "vector_width": 35,
    "roles": list(TASK3_ROLES),
    "seeds": list(TASK3_SEEDS),
})
GENERATION_CONTRACT_VERSION = "task3-clinical-generation-v1"
UPSTREAM_INVENTORY_VERSION = "task3-p5-upstream-inventory-v1"

_SHA256 = re.compile(r"^[0-9a-fA-F]{64}$")
_CACHE_TRAINING_SCOPE = {
    "cache_generation": True, "training": True, "evaluation": False,
}
_EVALUATION_SCOPE = {
    "cache_generation": False, "training": False, "evaluation": True,
}
_AUTHORIZATION_TOKEN = object()


class _VerifiedTask3Authorization(dict):
    """In-memory proof that the sealed artifact passed the live validator."""

    def __init__(self, value: Mapping[str, Any], *, creator_seal: str, path: Path) -> None:
        super().__init__(value)
        self._task3_authorization_token = _AUTHORIZATION_TOKEN
        self._task3_creator_seal = _require_sha256(creator_seal, "creator authorization seal")
        self._task3_authorization_path = path.resolve()


def verified_creator_authorization_seal(authorization: Mapping[str, Any]) -> str:
    """Return creator seal only for a record produced by the live validator."""
    if (
        not isinstance(authorization, _VerifiedTask3Authorization)
        or getattr(authorization, "_task3_authorization_token", None) is not _AUTHORIZATION_TOKEN
    ):
        raise TypeError("Task 3 authorization was not produced by the authenticated validator")
    return authorization._task3_creator_seal


def _require_sha256(value: str, name: str) -> str:
    text = str(value)
    if not _SHA256.fullmatch(text):
        raise ValueError(f"Task 3 {name} is not a SHA-256 value")
    return text.lower()


@dataclass(frozen=True)
class CacheContextBinding:
    task3_authorization_seal_sha256: str
    protocol_seal_sha256: str
    p5_ledger_sha256: str
    p5_configuration_sha256: str
    corrected_source_manifest_sha256: str
    ordered_source_rows_sha256: str
    outer_assignment_sha256: str
    fold: int
    split_fingerprint: str
    role_subject_hashes: Mapping[str, str]
    ehr_preprocessing_hash: str
    configuration_sha256: str
    source_code_sha256: str

    def __post_init__(self) -> None:
        if int(self.fold) not in (2, 3, 4):
            raise ValueError("Task 3 fold must be one of 2, 3, or 4")
        for name in (
            "task3_authorization_seal_sha256", "protocol_seal_sha256",
            "p5_ledger_sha256", "p5_configuration_sha256",
            "corrected_source_manifest_sha256",
            "ordered_source_rows_sha256", "outer_assignment_sha256",
            "split_fingerprint", "ehr_preprocessing_hash",
            "configuration_sha256", "source_code_sha256",
        ):
            _require_sha256(getattr(self, name), name)
        if set(self.role_subject_hashes) != set(TASK3_ROLES):
            raise ValueError("Task 3 role-subject hashes are incomplete")
        for role, value in self.role_subject_hashes.items():
            _require_sha256(value, f"{role} subject hash")

    def normalized(self) -> dict[str, Any]:
        value = asdict(self)
        value["fold"] = int(self.fold)
        value["role_subject_hashes"] = {
            role: str(self.role_subject_hashes[role]).lower() for role in TASK3_ROLES
        }
        for name, item in tuple(value.items()):
            if name.endswith("sha256") or name.endswith("fingerprint"):
                value[name] = str(item).lower()
        return value


@dataclass(frozen=True)
class RepresentationCacheBinding:
    seed: int
    role: str
    cache_sha256: str
    completion_marker_sha256: str
    ordered_records_sha256: str
    completion_contract_sha256: str
    inventory_entry_sha256: str

    def __post_init__(self) -> None:
        if int(self.seed) not in TASK3_SEEDS:
            raise ValueError("Task 3 representation seed is not predeclared")
        if self.role not in TASK3_ROLES:
            raise ValueError("Task 3 representation role is invalid")
        for name in (
            "cache_sha256", "completion_marker_sha256", "ordered_records_sha256",
            "completion_contract_sha256",
            "inventory_entry_sha256",
        ):
            _require_sha256(getattr(self, name), name)

    def normalized(self) -> dict[str, Any]:
        return {
            "seed": int(self.seed), "role": self.role,
            "cache_sha256": self.cache_sha256.lower(),
            "completion_marker_sha256": self.completion_marker_sha256.lower(),
            "ordered_records_sha256": self.ordered_records_sha256.lower(),
            "completion_contract_sha256": self.completion_contract_sha256.lower(),
            "inventory_entry_sha256": self.inventory_entry_sha256.lower(),
        }


def _resolve_bound_record(
    reference: Mapping[str, Any], *, base: Path, label: str,
) -> tuple[Path, dict[str, Any]]:
    if not isinstance(reference, Mapping) or set(reference) != {"path", "sha256"}:
        raise ValueError(f"Task 3 {label} binding is incomplete")
    raw_path = Path(str(reference["path"]))
    candidates = [raw_path] if raw_path.is_absolute() else [REPO_ROOT / raw_path, base / raw_path]
    path = next((item.resolve() for item in candidates if item.is_file()), None)
    if path is None:
        raise FileNotFoundError(f"Task 3 {label} file is missing")
    if file_sha256(path) != _require_sha256(reference["sha256"], f"{label} hash"):
        raise ValueError(f"Task 3 {label} file hash mismatch")
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"Task 3 {label} must be a JSON object")
    return path, document


def _load_bound_record(reference: Mapping[str, Any], *, base: Path, label: str) -> dict[str, Any]:
    return _resolve_bound_record(reference, base=base, label=label)[1]


def _current_implementation_files() -> dict[str, str]:
    paths = (
        "professor_tasks/src/task3_clinical_cache.py",
        "professor_tasks/src/task3_representation_overlay.py",
    )
    return {name: file_sha256(REPO_ROOT / name) for name in paths}


def _current_all_task3_source_files() -> dict[str, str]:
    source_root = REPO_ROOT / "professor_tasks" / "src"
    return {
        path.relative_to(REPO_ROOT).as_posix(): file_sha256(path)
        for path in sorted(source_root.glob("task3_*.py"))
    }


def _current_formula_files() -> dict[str, str]:
    paths = ("p1r/ehr.py", "p4/clinical_change.py", "p5/production_artifacts.py")
    return {name: file_sha256(REPO_ROOT / name) for name in paths}


def _validate_upstream_inventory(
    inventory: Mapping[str, Any], *, parent: Mapping[str, Any],
) -> dict[str, Mapping[str, Any]]:
    if (
        inventory.get("inventory_version") != UPSTREAM_INVENTORY_VERSION
        or inventory.get("status") != "VERIFIED"
        or inventory.get("p5_provenance") != dict(parent)
    ):
        raise ValueError("Task 3 upstream inventory provenance is incompatible")
    entries = inventory.get("entries")
    expected_keys = {
        f"fold{fold}/seed{seed}/{role}"
        for fold in (2, 3, 4) for seed in TASK3_SEEDS for role in TASK3_ROLES
    }
    if not isinstance(entries, Mapping) or set(entries) != expected_keys:
        raise ValueError("Task 3 upstream inventory schedule is incomplete")
    required_hashes = {
        "representation_sha256", "completion_marker_sha256",
        "completion_contract_sha256", "ehr_checkpoint_sha256",
        "cxr_checkpoint_sha256", "alignment_checkpoint_sha256",
    }
    required_paths = {
        "representation_path", "completion_marker_path", "ehr_checkpoint_path",
        "cxr_checkpoint_path", "alignment_checkpoint_path",
    }
    normalized: dict[str, Mapping[str, Any]] = {}
    for key, raw in entries.items():
        if not isinstance(raw, Mapping):
            raise ValueError("Task 3 upstream inventory entry is invalid")
        entry = dict(raw)
        fold_text, seed_text, role = key.split("/", 2)
        if (
            entry.get("fold") != int(fold_text.removeprefix("fold"))
            or entry.get("seed") != int(seed_text.removeprefix("seed"))
            or entry.get("role") != role
            or any(name not in entry for name in required_paths)
            or any(not _SHA256.fullmatch(str(entry.get(name, ""))) for name in required_hashes)
        ):
            raise ValueError("Task 3 upstream inventory entry binding is invalid")
        normalized[key] = entry
    return normalized


def _source_inventory_lineage(readiness: Mapping[str, Any]) -> dict[str, Any]:
    """Select immutable implementation/inventory fields shared across approvals."""
    fixed = {
        "implementation_present", "supplemental_cache_schema_sha256",
        "upstream_run_inventory",
    }
    return {
        key: value for key, value in readiness.items()
        if key in fixed or "source" in key or "inventory" in key
    }


def _reviewed_protocol_immutable_view(record: Mapping[str, Any]) -> dict[str, Any]:
    """Return every protocol field that approval is forbidden to change."""
    value = json.loads(json.dumps(dict(record)))
    for name in (
        "seal_sha256", "status", "executable", "approval",
        "approval_requirements", "authorization_lineage",
    ):
        value.pop(name, None)
    readiness = value.get("implementation_readiness")
    if not isinstance(readiness, dict):
        raise ValueError("Task 3 reviewed pending implementation binding is missing")
    for name in ("operation_scope", "training_authorized", "evaluation_authorized"):
        readiness.pop(name, None)
    return value


def _validate_reviewed_pending_equivalence(
    approved: Mapping[str, Any], pending: Mapping[str, Any],
) -> None:
    if _reviewed_protocol_immutable_view(approved) != _reviewed_protocol_immutable_view(pending):
        approved_science = (
            approved.get("scientific_configuration"),
            approved.get("scientific_configuration_sha256"),
        )
        pending_science = (
            pending.get("scientific_configuration"),
            pending.get("scientific_configuration_sha256"),
        )
        if approved_science != pending_science:
            raise ValueError("Task 3 reviewed pending scientific configuration mismatch")
        raise ValueError("Task 3 approved record differs from immutable reviewed pending fields")


def _authenticate_training_completion_evidence(
    protocol: Mapping[str, Any], *, path: Path,
    predecessor: Mapping[str, Any], reference: Mapping[str, Any],
) -> dict[str, Any]:
    evidence_path, evidence = _resolve_bound_record(
        reference, base=path.parent, label="training completion evidence",
    )
    verify_record_seal(evidence, label="Task 3 training completion evidence")
    expected = {
        "version": "task3-training-completion-evidence-v1",
        "status": "COMPLETE_TRAINING_GRID_METADATA_VERIFIED",
        "training_runs": 72,
        "outer_outcomes_accessed": False,
        "creator_authorization_seal_sha256": predecessor.get("seal_sha256"),
        "scientific_configuration_sha256": predecessor.get(
            "scientific_configuration_sha256"
        ),
        "parent_bindings": predecessor.get("parent_bindings"),
        "upstream_run_inventory": predecessor.get(
            "implementation_readiness", {}
        ).get("upstream_run_inventory"),
    }
    for name, expected_value in expected.items():
        if evidence.get(name) != expected_value:
            raise ValueError(f"Task 3 training completion evidence mismatch: {name}")
    training_approval = evidence.get("training_approval")
    if not isinstance(training_approval, Mapping) or training_approval != {
        "path": str(predecessor._task3_authorization_path),
        "sha256": file_sha256(predecessor._task3_authorization_path),
        "seal_sha256": predecessor.get("seal_sha256"),
    }:
        raise ValueError("Task 3 training completion evidence approval binding mismatch")
    return evidence


def _validate_operation_scope(readiness: Mapping[str, Any], *, operation: str) -> None:
    scope = readiness.get("operation_scope")
    expected = _EVALUATION_SCOPE if operation == "evaluation" else _CACHE_TRAINING_SCOPE
    if not isinstance(scope, Mapping) or dict(scope) != expected:
        raise PermissionError(f"Task 3 {operation} is not authorized")
    if operation == "evaluation":
        if (
            readiness.get("evaluation_authorized") is not True
            or readiness.get("training_authorized") is not False
        ):
            raise PermissionError("Task 3 evaluation-only authorization flags are invalid")
    elif (
        readiness.get("training_authorized") is not True
        or readiness.get("evaluation_authorized") is not False
    ):
        raise PermissionError("Task 3 cache/training authorization flags are invalid")


def _authenticate_evaluation_predecessor(
    protocol: Mapping[str, Any], *, path: Path,
    expected_context: CacheContextBinding,
    inventory_entries: Mapping[str, Mapping[str, Any]],
) -> _VerifiedTask3Authorization:
    lineage = protocol.get("authorization_lineage")
    if not isinstance(lineage, Mapping) or set(lineage) != {
        "predecessor_cache_training_approval", "training_completion_evidence",
    }:
        raise ValueError("Task 3 evaluation predecessor approval binding is missing")
    reference = lineage["predecessor_cache_training_approval"]
    if not isinstance(reference, Mapping) or set(reference) != {
        "path", "sha256", "seal_sha256",
    }:
        raise ValueError("Task 3 evaluation predecessor approval binding is incomplete")
    predecessor_path, _ = _resolve_bound_record(
        {"path": reference["path"], "sha256": reference["sha256"]},
        base=path.parent, label="evaluation predecessor approval",
    )
    predecessor = require_task3_authorization(
        predecessor_path, operation="training", expected_context=expected_context,
    )
    claimed_seal = _require_sha256(
        reference["seal_sha256"], "evaluation predecessor record seal",
    )
    if predecessor.get("seal_sha256") != claimed_seal:
        raise ValueError("Task 3 evaluation predecessor canonical seal mismatch")
    predecessor_readiness = predecessor.get("implementation_readiness", {})
    current_readiness = protocol.get("implementation_readiness", {})
    if protocol.get("scientific_configuration") != predecessor.get("scientific_configuration"):
        raise ValueError("Task 3 evaluation scientific configuration lineage mismatch")
    if protocol.get("scientific_configuration_sha256") != predecessor.get(
        "scientific_configuration_sha256"
    ):
        raise ValueError("Task 3 evaluation scientific configuration lineage mismatch")
    if protocol.get("parent_bindings") != predecessor.get("parent_bindings"):
        raise ValueError("Task 3 evaluation P5 parent lineage mismatch")
    if protocol.get("source_formula_bindings") != predecessor.get("source_formula_bindings"):
        raise ValueError("Task 3 evaluation formula-source lineage mismatch")
    if _source_inventory_lineage(current_readiness) != _source_inventory_lineage(
        predecessor_readiness,
    ):
        raise ValueError("Task 3 evaluation source or inventory lineage mismatch")
    current_pending = protocol.get("approval", {}).get("reviewed_pending_manifest")
    predecessor_pending = predecessor.get("approval", {}).get("reviewed_pending_manifest")
    if current_pending != predecessor_pending:
        raise ValueError("Task 3 evaluation reviewed-pending lineage mismatch")
    predecessor_inventory = predecessor.get("_verified_upstream_inventory_entries")
    if canonical_hash(inventory_entries) != canonical_hash(predecessor_inventory):
        raise ValueError("Task 3 evaluation upstream inventory lineage mismatch")
    current_approval = protocol.get("approval", {}).get("approval_reference")
    predecessor_approval = predecessor.get("approval", {}).get("approval_reference")
    if current_approval == predecessor_approval:
        raise ValueError("Task 3 evaluation requires a distinct approval reference")
    _authenticate_training_completion_evidence(
        protocol, path=path, predecessor=predecessor,
        reference=lineage["training_completion_evidence"],
    )
    return predecessor


def require_task3_authorization(
    protocol_path: str | Path,
    *,
    operation: str,
    expected_context: CacheContextBinding | None = None,
) -> dict[str, Any]:
    if operation not in {"cache_generation", "training", "evaluation"}:
        raise ValueError("Task 3 operation is unsupported")
    if isinstance(protocol_path, Mapping):
        raise TypeError("Task 3 authorization must be a sealed artifact path, not a dictionary")
    path = Path(protocol_path).expanduser().resolve()
    if not path.is_file() or not path.name.endswith(".APPROVED.json"):
        raise FileNotFoundError("Task 3 approved authorization artifact is missing")
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(protocol, dict):
        raise ValueError("Task 3 authorization artifact must be a JSON object")
    seal = verify_record_seal(protocol, label="Task 3 authorization")
    if (
        protocol.get("authorization_schema_version") != TASK3_AUTHORIZATION_SCHEMA_VERSION
        or protocol.get("analysis_version") != TASK3_ANALYSIS_VERSION
    ):
        raise ValueError("Task 3 authorization version mismatch")
    if protocol.get("status") != "APPROVED_EXECUTABLE" or protocol.get("executable") is not True:
        raise PermissionError(f"Task 3 {operation} is not authorized")
    if expected_context is None:
        raise ValueError("Task 3 authorization requires the expected provenance context")
    parent = protocol.get("parent_bindings")
    expected_parent = {
        "p5_protocol_seal_sha256": expected_context.protocol_seal_sha256,
        "p5_ledger_sha256": expected_context.p5_ledger_sha256,
        "p5_configuration_sha256": expected_context.p5_configuration_sha256,
        "corrected_training_manifest_sha256": expected_context.corrected_source_manifest_sha256,
        "ordered_training_rows_sha256": expected_context.ordered_source_rows_sha256,
        "frozen_outer_assignment_sha256": expected_context.outer_assignment_sha256,
    }
    if parent != expected_parent:
        raise ValueError("Task 3 authorization P5 provenance binding mismatch")
    scientific = protocol.get("scientific_configuration")
    if not isinstance(scientific, Mapping) or protocol.get(
        "scientific_configuration_sha256"
    ) != canonical_hash(scientific):
        raise ValueError("Task 3 scientific configuration hash mismatch")
    cohort = scientific.get("cohort_and_roles", {})
    clinical = scientific.get("clinical_change_features", {})
    if (
        cohort.get("outer_folds") != [2, 3, 4]
        or cohort.get("model_seeds") != list(TASK3_SEEDS)
        or cohort.get("roles") != list(TASK3_ROLES)
        or cohort.get("subject_disjoint") is not True
        or clinical.get("feature_version") != CLINICAL_CHANGE_FEATURE_VERSION
        or clinical.get("variables") != list(PRIMARY_CHANGE_VARIABLES)
        or float(clinical.get("prediction_hour", -1.0)) != 48.0
    ):
        raise ValueError("Task 3 scientific configuration is incompatible")
    if protocol.get("source_formula_bindings") != _current_formula_files():
        raise ValueError("Task 3 source-formula binding mismatch")
    readiness = protocol.get("implementation_readiness")
    if not isinstance(readiness, Mapping):
        raise PermissionError(f"Task 3 {operation} is not authorized")
    source_files = _current_implementation_files()
    all_source_files = _current_all_task3_source_files()
    if (
        readiness.get("implementation_present") is not True
        or readiness.get("source_files") != source_files
        or readiness.get("implementation_code_sha256") != canonical_hash(source_files)
        or readiness.get("supplemental_cache_schema_sha256") != CACHE_SCHEMA_SHA256
        or readiness.get("all_task3_source_files") != all_source_files
        or readiness.get("all_task3_source_sha256") != canonical_hash(all_source_files)
    ):
        raise ValueError("Task 3 implementation binding mismatch")
    inventory = _load_bound_record(
        readiness.get("upstream_run_inventory", {}), base=path.parent,
        label="upstream run inventory",
    )
    verify_record_seal(inventory, label="Task 3 upstream run inventory")
    inventory_entries = _validate_upstream_inventory(inventory, parent=expected_parent)
    _validate_operation_scope(readiness, operation=operation)
    approval = protocol.get("approval")
    if not isinstance(approval, Mapping) or approval.get("status") != "APPROVED":
        raise PermissionError("Task 3 human approval is absent")
    for name in ("approved_by", "approver_role", "approved_at"):
        if not isinstance(approval.get(name), str) or not approval[name].strip():
            raise PermissionError(f"Task 3 human approval field is incomplete: {name}")
    approval_record = approval.get("approval_reference", {})
    approval_path = Path(str(approval_record.get("path", "")))
    candidates = [approval_path] if approval_path.is_absolute() else [
        REPO_ROOT / approval_path, path.parent / approval_path,
    ]
    approval_file = next((item.resolve() for item in candidates if item.is_file()), None)
    if approval_file is None or file_sha256(approval_file) != _require_sha256(
        approval_record.get("sha256", ""), "approval reference hash",
    ):
        raise ValueError("Task 3 approval reference binding mismatch")
    pending = _load_bound_record(
        approval.get("reviewed_pending_manifest", {}), base=path.parent,
        label="reviewed pending manifest",
    )
    verify_record_seal(pending, label="Task 3 reviewed pending manifest")
    if pending.get("status") != "PENDING" or pending.get("executable") is not False:
        raise ValueError("Task 3 reviewed pending manifest is incompatible")
    _validate_reviewed_pending_equivalence(protocol, pending)
    if expected_context.configuration_sha256.lower() != protocol.get(
        "scientific_configuration_sha256"
    ):
        raise ValueError("Task 3 context configuration hash differs from approved science")
    complete_source_hash = readiness.get("all_task3_source_sha256")
    if (
        not isinstance(complete_source_hash, str)
        or expected_context.source_code_sha256.lower() != complete_source_hash.lower()
    ):
        raise ValueError("Task 3 context source hash differs from approved implementation")
    creator_seal = seal
    if operation == "evaluation":
        predecessor = _authenticate_evaluation_predecessor(
            protocol, path=path, expected_context=expected_context,
            inventory_entries=inventory_entries,
        )
        creator_seal = verified_creator_authorization_seal(predecessor)
    if creator_seal != expected_context.task3_authorization_seal_sha256:
        raise ValueError("Task 3 creator authorization seal differs from cache context")
    verified = dict(protocol)
    verified["_verified_upstream_inventory_entries"] = inventory_entries
    return _VerifiedTask3Authorization(verified, creator_seal=creator_seal, path=path)


def _validate_manifest(frame: pd.DataFrame, *, require_all_roles: bool) -> pd.DataFrame:
    required = {
        "stay_id", "subject_id", "label", "role", "ehr_path", "cxr_hour", "cxr_age",
    }
    missing = required - set(frame)
    if missing:
        raise ValueError(f"Task 3 manifest fields missing: {sorted(missing)}")
    value = frame.copy().reset_index(drop=True)
    value["stay_id"] = value.stay_id.astype(str)
    value["subject_id"] = value.subject_id.astype(str)
    value["role"] = value.role.astype(str)
    if value.empty or value.stay_id.eq("").any() or value.subject_id.eq("").any():
        raise ValueError("Task 3 manifest identities must be nonempty")
    if value.stay_id.duplicated().any():
        raise ValueError("Task 3 manifest contains duplicate stays")
    roles = set(value.role)
    if not roles.issubset(TASK3_ROLES) or (require_all_roles and roles != set(TASK3_ROLES)):
        raise ValueError("Task 3 manifest roles are incomplete or invalid")
    if value.groupby("subject_id", sort=False).role.nunique().gt(1).any():
        raise ValueError("Task 3 subject appears in multiple roles")
    labels = pd.to_numeric(value.label, errors="coerce")
    if labels.isna().any() or not labels.isin((0, 1)).all():
        raise ValueError("Task 3 manifest labels must be binary")
    value["label"] = labels.astype(np.int64)
    hour = pd.to_numeric(value.cxr_hour, errors="coerce")
    age = pd.to_numeric(value.cxr_age, errors="coerce")
    if hour.isna().any() or age.isna().any() or not hour.between(0, 48, inclusive="both").all():
        raise ValueError("Task 3 CXR timing is invalid")
    if not np.allclose(age.to_numpy(float), 48.0 - hour.to_numpy(float), atol=1e-5):
        raise ValueError("Task 3 CXR age differs from the 48-hour prediction boundary")
    value["cxr_hour"], value["cxr_age"] = hour.astype(float), age.astype(float)
    return value


def compute_role_subject_hashes(manifest: pd.DataFrame) -> dict[str, str]:
    """Match P5 validate_four_role_split: sorted unique subject sets per role."""
    frame = _validate_manifest(manifest, require_all_roles=True)
    return {
        role: ordered_string_hash(set(frame.loc[frame.role.eq(role), "subject_id"].astype(str)))
        for role in TASK3_ROLES
    }


def _validate_preprocessor(value: Mapping[str, Any]) -> str:
    plain = dict(value)
    recorded = plain.pop("preprocessing_hash", None)
    if not isinstance(recorded, str) or canonical_hash(plain) != recorded:
        raise ValueError("Task 3 EHR preprocessing hash mismatch")
    if value.get("fit_roles") != ["fit"]:
        raise ValueError("Task 3 EHR preprocessing was not fit-only")
    stats = value.get("numeric_stats")
    if not isinstance(stats, Mapping):
        raise ValueError("Task 3 EHR numeric statistics are missing")
    for name in PRIMARY_CHANGE_VARIABLES:
        current = stats.get(name)
        if not isinstance(current, Mapping):
            raise ValueError(f"Task 3 EHR statistic is missing: {name}")
        std = float(current.get("std", np.nan))
        if not np.isfinite(std) or std <= 0:
            raise ValueError(f"Task 3 EHR statistic is invalid: {name}")
    return recorded


def _extract(row: Any, episode_loader: Callable[[Any], pd.DataFrame]) -> RawClinicalChange:
    episode = episode_loader(row.ehr_path)
    if not isinstance(episode, pd.DataFrame):
        raise TypeError("Task 3 episode loader must return a DataFrame")
    if {"Hours", *VARIABLES} - set(episode):
        raise ValueError("Task 3 episode lacks the P1R variable schema")
    return extract_raw_clinical_change(episode, cxr_hour=float(row.cxr_hour))


def fit_supplemental_scaler(
    manifest: pd.DataFrame,
    *,
    episode_loader: Callable[[Any], pd.DataFrame],
    ehr_preprocessor: Mapping[str, Any],
) -> dict[str, Any]:
    """Fit only from rows explicitly assigned to the fit role."""
    frame = _validate_manifest(manifest, require_all_roles=False)
    _validate_preprocessor(ehr_preprocessor)
    fit = frame.loc[frame.role.eq("fit")]
    if fit.empty:
        raise ValueError("Task 3 clinical scaler requires fit-role records")
    records = [_extract(row, episode_loader) for row in fit.itertuples(index=False)]
    return fit_clinical_change_scaler(records, ehr_preprocessor["numeric_stats"])


def _clinical_vector(values: Mapping[str, np.ndarray]) -> np.ndarray:
    return np.concatenate((
        np.asarray(values["clinical_signed_standardized"], dtype=np.float32),
        np.asarray(values["clinical_absolute_standardized"], dtype=np.float32),
        np.asarray(values["clinical_pair_mask"], dtype=np.float32),
        np.asarray(values["clinical_change_magnitude"], dtype=np.float32)[:, None],
        np.asarray(values["clinical_change_coverage"], dtype=np.float32)[:, None],
        np.asarray(values["clinical_post_observation_count"], dtype=np.float32)[:, None],
        np.asarray(values["clinical_post_variable_count"], dtype=np.float32)[:, None],
        np.asarray(values["clinical_change_available"], dtype=np.float32)[:, None],
    ), axis=1).astype(np.float32)


def build_role_clinical_arrays(
    role_manifest: pd.DataFrame,
    *,
    episode_loader: Callable[[Any], pd.DataFrame],
    scaler: Mapping[str, Any],
) -> dict[str, np.ndarray]:
    frame = _validate_manifest(role_manifest, require_all_roles=False)
    if frame.role.nunique() != 1:
        raise ValueError("Task 3 role cache must contain exactly one role")
    raw = [_extract(row, episode_loader) for row in frame.itertuples(index=False)]
    transformed = [transform_clinical_change(item, scaler) for item in raw]
    arrays: dict[str, np.ndarray] = {
        "stay_id": frame.stay_id.to_numpy(dtype=str),
        "subject_id": frame.subject_id.to_numpy(dtype=str),
        "label": frame.label.to_numpy(dtype=np.int64),
        "role": frame.role.to_numpy(dtype=str),
        "cxr_hour": frame.cxr_hour.to_numpy(dtype=np.float32),
        "cxr_age": frame.cxr_age.to_numpy(dtype=np.float32),
        "clinical_pre_values": np.stack([item.pre_values for item in transformed]),
        "clinical_post_values": np.stack([item.post_values for item in transformed]),
        "clinical_pre_available": np.stack([item.pre_available for item in transformed]),
        "clinical_post_available": np.stack([item.post_available for item in transformed]),
        "clinical_pair_mask": np.stack([item.pair_mask for item in transformed]),
        "clinical_signed_raw": np.stack([item.signed_raw for item in transformed]),
        "clinical_signed_standardized": np.stack([
            item.signed_standardized for item in transformed
        ]),
        "clinical_absolute_standardized": np.stack([
            item.absolute_standardized for item in transformed
        ]),
        "clinical_change_magnitude": np.asarray([
            item.change_magnitude for item in transformed
        ], dtype=np.float32),
        "clinical_change_coverage": np.asarray([
            item.change_coverage for item in transformed
        ], dtype=np.float32),
        "clinical_post_observation_count": np.asarray([
            item.post_observation_count for item in transformed
        ], dtype=np.float32),
        "clinical_post_variable_count": np.asarray([
            item.post_variable_count for item in transformed
        ], dtype=np.float32),
        "clinical_post_observation_count_raw": np.asarray([
            item.post_observation_count for item in raw
        ], dtype=np.int64),
        "clinical_post_variable_count_raw": np.asarray([
            item.post_variable_count for item in raw
        ], dtype=np.int64),
        "clinical_change_available": np.asarray([
            item.change_available for item in transformed
        ], dtype=np.float32),
    }
    arrays["clinical_vector"] = _clinical_vector(arrays)
    validate_role_clinical_arrays(arrays, expected_role=str(frame.role.iloc[0]))
    return arrays


def validate_role_clinical_arrays(
    arrays: Mapping[str, np.ndarray], *, expected_role: str,
) -> None:
    if expected_role not in TASK3_ROLES:
        raise ValueError("Task 3 expected role is invalid")
    missing = set(CACHE_FIELDS) - set(arrays)
    if missing:
        raise ValueError(f"Task 3 clinical cache fields missing: {sorted(missing)}")
    n = len(np.asarray(arrays["label"]))
    if n < 1 or any(len(np.asarray(arrays[name])) != n for name in CACHE_FIELDS):
        raise ValueError("Task 3 clinical cache lengths disagree")
    if set(np.asarray(arrays["role"]).astype(str)) != {expected_role}:
        raise ValueError("Task 3 clinical cache role mismatch")
    if any(value == "" for value in np.asarray(arrays["stay_id"]).astype(str)) or any(
        value == "" for value in np.asarray(arrays["subject_id"]).astype(str)
    ):
        raise ValueError("Task 3 clinical cache identities are blank")
    labels = np.asarray(arrays["label"], dtype=np.int64)
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("Task 3 clinical cache labels are not binary")
    vector_fields = (
        "clinical_pre_values", "clinical_post_values", "clinical_pre_available",
        "clinical_post_available", "clinical_pair_mask", "clinical_signed_raw",
        "clinical_signed_standardized", "clinical_absolute_standardized",
    )
    if any(np.asarray(arrays[name]).shape != (n, 10) for name in vector_fields):
        raise ValueError("Task 3 clinical variable tensor shape mismatch")
    if np.asarray(arrays["clinical_vector"]).shape != (n, 35):
        raise ValueError("Task 3 clinical vector must have width 35")
    for name in CLINICAL_TENSOR_FIELDS:
        values = np.asarray(arrays[name])
        if values.dtype.kind in "fci" and not np.isfinite(values).all():
            raise ValueError(f"Task 3 clinical cache contains nonfinite values: {name}")
    pre = np.asarray(arrays["clinical_pre_available"], dtype=np.float32)
    post = np.asarray(arrays["clinical_post_available"], dtype=np.float32)
    pair = np.asarray(arrays["clinical_pair_mask"], dtype=np.float32)
    available = np.asarray(arrays["clinical_change_available"], dtype=np.float32)
    for name, value in (("pre", pre), ("post", post), ("pair", pair), ("available", available)):
        if not np.isin(value, (0.0, 1.0)).all():
            raise ValueError(f"Task 3 {name} availability is not binary")
    if not np.array_equal(pair, pre * post):
        raise ValueError("Task 3 pair mask differs from pre/post availability")
    expected_available = (pair.sum(1) > 0).astype(np.float32)
    if not np.array_equal(available, expected_available):
        raise ValueError("Task 3 global availability differs from pair masks")
    signed_raw = np.asarray(arrays["clinical_signed_raw"], dtype=np.float32)
    pre_values = np.asarray(arrays["clinical_pre_values"], dtype=np.float32)
    post_values = np.asarray(arrays["clinical_post_values"], dtype=np.float32)
    if not np.allclose(signed_raw, (post_values - pre_values) * pair, atol=1e-6):
        raise ValueError("Task 3 signed raw changes are inconsistent")
    signed = np.asarray(arrays["clinical_signed_standardized"], dtype=np.float32)
    absolute = np.asarray(arrays["clinical_absolute_standardized"], dtype=np.float32)
    if not np.allclose(absolute, np.abs(signed), atol=1e-6):
        raise ValueError("Task 3 absolute changes differ from signed changes")
    if not np.allclose(signed * (1.0 - pair), 0.0, atol=1e-7):
        raise ValueError("Task 3 missing signed changes are not zero-filled")
    counts = pair.sum(1)
    expected_magnitude = np.divide(
        absolute.sum(1), counts, out=np.zeros(n, dtype=np.float32), where=counts > 0,
    )
    if not np.allclose(arrays["clinical_change_magnitude"], expected_magnitude, atol=1e-6):
        raise ValueError("Task 3 change magnitude dependency failed")
    if not np.allclose(arrays["clinical_change_coverage"], counts / 10.0, atol=1e-7):
        raise ValueError("Task 3 change coverage dependency failed")
    raw_post_vars = np.asarray(arrays["clinical_post_variable_count_raw"], dtype=np.int64)
    raw_post_obs = np.asarray(arrays["clinical_post_observation_count_raw"], dtype=np.int64)
    if (raw_post_vars < counts).any() or (raw_post_vars < 0).any() or (raw_post_obs < 0).any():
        raise ValueError("Task 3 raw post-count dependency failed")
    expected_vector = _clinical_vector(arrays)
    if not np.allclose(arrays["clinical_vector"], expected_vector, atol=1e-7):
        raise ValueError("Task 3 35-element clinical vector is inconsistent")
    hour = np.asarray(arrays["cxr_hour"], dtype=float)
    age = np.asarray(arrays["cxr_age"], dtype=float)
    if (
        not np.isfinite(hour).all() or not np.isfinite(age).all()
        or np.any((hour < 0.0) | (hour > 48.0))
        or np.any((age < 0.0) | (age > 48.0))
        or not np.allclose(age, 48.0 - hour, atol=1e-5)
    ):
        raise ValueError("Task 3 cache timing differs from the 48-hour boundary")


def ordered_record_hash(arrays: Mapping[str, np.ndarray]) -> str:
    required = ("stay_id", "subject_id", "label")
    if any(name not in arrays for name in required):
        raise ValueError("Task 3 ordered-record identity fields are missing")
    stays = np.asarray(arrays["stay_id"]).astype(str)
    subjects = np.asarray(arrays["subject_id"]).astype(str)
    labels = np.asarray(arrays["label"], dtype=np.int64)
    if not (len(stays) == len(subjects) == len(labels)):
        raise ValueError("Task 3 ordered-record identity lengths disagree")
    return canonical_hash([
        {"stay_id": stay, "subject_id": subject, "label": int(label)}
        for stay, subject, label in zip(stays, subjects, labels, strict=True)
    ])


def _clinical_array_hash(arrays: Mapping[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    for name in CACHE_FIELDS:
        value = np.asarray(arrays[name])
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(canonical_hash(list(value.shape)).encode("ascii"))
        if value.dtype.kind in "OUS":
            digest.update(canonical_hash(value.astype(str).tolist()).encode("ascii"))
        else:
            digest.update(np.ascontiguousarray(value).tobytes())
    return digest.hexdigest()


def build_clinical_generation_contract(
    arrays: Mapping[str, np.ndarray],
    *,
    role: str,
    context: CacheContextBinding,
    scaler_hash: str,
) -> dict[str, Any]:
    """Bind computed arrays to the approved formulas and private source context."""
    validate_role_clinical_arrays(arrays, expected_role=role)
    return seal_record({
        "status": "computed",
        "generation_contract_version": GENERATION_CONTRACT_VERSION,
        "source_kind": "computed_from_p1r_ehr_episodes",
        "feature_version": CLINICAL_CHANGE_FEATURE_VERSION,
        "variable_names": list(PRIMARY_CHANGE_VARIABLES),
        "role": role,
        "fold": int(context.fold),
        "context_binding_sha256": canonical_hash(context.normalized()),
        "clinical_scaler_sha256": _require_sha256(scaler_hash, "clinical scaler hash"),
        "ordered_records_sha256": ordered_record_hash(arrays),
        "clinical_arrays_sha256": _clinical_array_hash(arrays),
        "formula_source_sha256": {
            "p1r/ehr.py": file_sha256(REPO_ROOT / "p1r/ehr.py"),
            "p4/clinical_change.py": file_sha256(REPO_ROOT / "p4/clinical_change.py"),
        },
    })


def _verify_generation_contract(
    contract: Mapping[str, Any] | None,
    arrays: Mapping[str, np.ndarray],
    *,
    role: str,
    context: CacheContextBinding,
    scaler_hash: str,
) -> dict[str, Any]:
    if not isinstance(contract, Mapping):
        raise ValueError("Task 3 computed clinical generation contract is required")
    value = dict(contract)
    verify_record_seal(value, label="Task 3 clinical generation contract")
    expected = build_clinical_generation_contract(
        arrays, role=role, context=context, scaler_hash=scaler_hash,
    )
    if value != expected:
        raise ValueError("Task 3 clinical generation contract mismatch")
    return value


def p5_representation_contract(
    context: CacheContextBinding, *, seed: int, role: str,
) -> CompletionContract:
    contract = CompletionContract(
        protocol_seal_sha256=context.protocol_seal_sha256,
        ledger_sha256=context.p5_ledger_sha256,
        split_fingerprint=context.split_fingerprint,
        configuration_sha256=context.p5_configuration_sha256,
        source_manifest_sha256=context.corrected_source_manifest_sha256,
        ordered_source_rows_sha256=context.ordered_source_rows_sha256,
        outer_assignment_sha256=context.outer_assignment_sha256,
        outer_fold=int(context.fold), seed=int(seed), stage="representations", role=role,
    )
    contract.validate()
    return contract


def _private_path(path: str | Path, *, allowed_root: str | Path | None) -> Path:
    root = (Path(allowed_root) if allowed_root is not None else GENERATED_ROOT).resolve()
    value = Path(path).resolve()
    if value == root or not value.is_relative_to(root):
        raise ValueError("Task 3 patient-bearing cache must remain under its generated root")
    return value


def _atomic_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **{name: np.asarray(value) for name, value in arrays.items()})
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(dict(value), stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def write_supplemental_cache(
    cache_path: str | Path,
    arrays: Mapping[str, np.ndarray],
    *,
    role: str,
    context: CacheContextBinding,
    representation_bindings: Sequence[RepresentationCacheBinding],
    scaler_hash: str,
    generation_contract: Mapping[str, Any] | None = None,
    artifact_creation_authorization_seal_sha256: str | None = None,
    allowed_root: str | Path | None = None,
) -> Path:
    validate_role_clinical_arrays(arrays, expected_role=role)
    _require_sha256(scaler_hash, "clinical scaler hash")
    active_authorization_seal = _require_sha256(
        artifact_creation_authorization_seal_sha256
        or context.task3_authorization_seal_sha256,
        "artifact creation authorization seal",
    )
    verified_generation = _verify_generation_contract(
        generation_contract, arrays, role=role, context=context, scaler_hash=scaler_hash,
    )
    bindings = tuple(representation_bindings)
    if {item.seed for item in bindings} != set(TASK3_SEEDS) or len(bindings) != len(TASK3_SEEDS):
        raise ValueError("Task 3 cache requires exactly the three seeds 42, 43, and 44")
    record_hash = ordered_record_hash(arrays)
    for item in bindings:
        if item.role != role:
            raise ValueError("Task 3 representation binding role mismatch")
        if item.ordered_records_sha256.lower() != record_hash:
            raise ValueError("Task 3 representation order/identity differs from clinical cache")
    cache = _private_path(cache_path, allowed_root=allowed_root)
    marker = cache.with_suffix(".complete.json")
    if cache.exists() or marker.exists():
        raise FileExistsError(f"Task 3 cache output already exists: {cache}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    claim = cache.with_name(cache.name + ".lock")
    try:
        descriptor = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as error:
        raise FileExistsError(f"Task 3 cache path is claimed by a concurrent writer: {cache}") from error
    os.close(descriptor)
    try:
        if cache.exists() or marker.exists():
            raise FileExistsError(f"Task 3 cache output already exists: {cache}")
        _atomic_npz(cache, arrays)
        metadata = seal_record({
            "status": "complete",
            "cache_version": CACHE_VERSION,
            "feature_version": CLINICAL_CHANGE_FEATURE_VERSION,
            "variable_names": list(PRIMARY_CHANGE_VARIABLES),
            "vector_layout_version": "task3-clinical-vector-35-v1",
            "role": role,
            "fold": int(context.fold),
            "record_count": int(len(np.asarray(arrays["label"]))),
            "ordered_records_sha256": record_hash,
            "clinical_scaler_sha256": scaler_hash.lower(),
            "generation_contract": verified_generation,
            "context_binding": context.normalized(),
            "artifact_creation_authorization_seal_sha256": active_authorization_seal,
            "representation_bindings": {
                str(item.seed): item.normalized() for item in sorted(bindings, key=lambda x: x.seed)
            },
            "cache_sha256": file_sha256(cache),
            "implementation_source_sha256": file_sha256(__file__),
            "contains_patient_identifiers": True,
            "publication_safe": False,
        })
        _atomic_json(marker, metadata)
    except Exception:
        if cache.exists() and not marker.exists():
            cache.unlink()
        for temporary in (
            cache.with_name(cache.name + ".tmp"), marker.with_name(marker.name + ".tmp"),
        ):
            temporary.unlink(missing_ok=True)
        raise
    finally:
        claim.unlink(missing_ok=True)
    return marker


def load_supplemental_cache(
    cache_path: str | Path,
    marker_path: str | Path,
    *,
    expected_role: str,
    expected_context: CacheContextBinding,
    expected_scaler_hash: str,
    expected_creation_authorization_seal_sha256: str | None = None,
    allowed_root: str | Path | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    cache = _private_path(cache_path, allowed_root=allowed_root)
    marker = _private_path(marker_path, allowed_root=allowed_root)
    if marker != cache.with_suffix(".complete.json") or not cache.is_file() or not marker.is_file():
        raise FileNotFoundError("Task 3 cache or completion marker is missing")
    metadata = json.loads(marker.read_text(encoding="utf-8"))
    verify_record_seal(metadata, label="Task 3 supplemental clinical cache")
    expected = {
        "status": "complete", "cache_version": CACHE_VERSION,
        "feature_version": CLINICAL_CHANGE_FEATURE_VERSION,
        "variable_names": list(PRIMARY_CHANGE_VARIABLES), "role": expected_role,
        "fold": int(expected_context.fold),
        "clinical_scaler_sha256": _require_sha256(expected_scaler_hash, "scaler hash"),
        "context_binding": expected_context.normalized(),
        "artifact_creation_authorization_seal_sha256": _require_sha256(
            expected_creation_authorization_seal_sha256
            or expected_context.task3_authorization_seal_sha256,
            "expected artifact creation authorization seal",
        ),
        "implementation_source_sha256": file_sha256(__file__),
    }
    for name, value in expected.items():
        if metadata.get(name) != value:
            raise ValueError(f"Task 3 supplemental cache mismatch: {name}")
    if metadata.get("cache_sha256") != file_sha256(cache):
        raise ValueError("Task 3 supplemental cache hash mismatch")
    with np.load(cache, allow_pickle=False) as source:
        arrays = {name: np.asarray(source[name]).copy() for name in source.files}
    validate_role_clinical_arrays(arrays, expected_role=expected_role)
    _verify_generation_contract(
        metadata.get("generation_contract"), arrays, role=expected_role,
        context=expected_context, scaler_hash=expected_scaler_hash,
    )
    if metadata.get("record_count") != len(arrays["label"]):
        raise ValueError("Task 3 supplemental cache record count mismatch")
    if metadata.get("ordered_records_sha256") != ordered_record_hash(arrays):
        raise ValueError("Task 3 supplemental cache ordered identity hash mismatch")
    return arrays, metadata


def public_cache_summary(metadata: Mapping[str, Any]) -> dict[str, Any]:
    verify_record_seal(metadata, label="Task 3 supplemental clinical cache")
    bindings = metadata.get("representation_bindings", {})
    return {
        "status": metadata.get("status"), "cache_version": metadata.get("cache_version"),
        "feature_version": metadata.get("feature_version"), "fold": metadata.get("fold"),
        "role": metadata.get("role"), "record_count": metadata.get("record_count"),
        "clinical_scaler_sha256": metadata.get("clinical_scaler_sha256"),
        "representation_seeds": sorted(int(seed) for seed in bindings),
        "contains_patient_identifiers": True, "publication_safe": False,
    }


def _representation_binding(
    cache: Path,
    marker: Path,
    *,
    seed: int,
    role: str,
    context: CacheContextBinding,
    inventory_entry: Mapping[str, Any],
) -> RepresentationCacheBinding:
    if not cache.is_file() or not marker.is_file():
        raise FileNotFoundError("Task 3 P5 representation or completion marker is missing")
    contract = p5_representation_contract(context, seed=seed, role=role)
    expected_identity = {
        "fold": int(context.fold), "seed": int(seed), "role": role,
        "representation_path": str(cache.resolve()),
        "completion_marker_path": str(marker.resolve()),
        "representation_sha256": file_sha256(cache),
        "completion_marker_sha256": file_sha256(marker),
        "completion_contract_sha256": contract.fingerprint,
    }
    for name, expected in expected_identity.items():
        observed = inventory_entry.get(name)
        if name.endswith("_path"):
            observed = str(Path(str(observed)).expanduser().resolve())
        if observed != expected:
            raise ValueError(f"Task 3 P5 inventory representation binding mismatch: {name}")
    for component in ("ehr", "cxr", "alignment"):
        checkpoint = Path(str(inventory_entry.get(f"{component}_checkpoint_path", ""))).expanduser().resolve()
        if not checkpoint.is_file() or file_sha256(checkpoint) != inventory_entry.get(
            f"{component}_checkpoint_sha256"
        ):
            raise ValueError(f"Task 3 P5 inventory checkpoint binding mismatch: {component}")
    verify_stage_completion(
        marker, payload_paths={"cache": cache}, expected_contract=contract,
    )
    with np.load(cache, allow_pickle=False) as source:
        identity = {name: np.asarray(source[name]).copy() for name in ("stay_id", "subject_id", "label")}
    return RepresentationCacheBinding(
        seed=seed, role=role, cache_sha256=file_sha256(cache),
        completion_marker_sha256=file_sha256(marker),
        ordered_records_sha256=ordered_record_hash(identity),
        completion_contract_sha256=contract.fingerprint,
        inventory_entry_sha256=canonical_hash(inventory_entry),
    )


def _require_live_p5_manifest_ownership(
    submitted_manifest: pd.DataFrame,
    *,
    runtime: Any,
    context: CacheContextBinding,
    roles: Sequence[str],
) -> None:
    """Authenticate every EHR path against P5 before reading any episodes.

    The P5 role manifest is trusted only after the live runtime/context checks
    and its bound file SHA-256 have passed. A caller-supplied stay/subject/label
    match is insufficient: the EHR path and CXR time must also match exactly.
    """
    if runtime is None:
        raise PermissionError(
            "Task 3 clinical-cache production requires an authenticated P5 runtime"
        )
    from p5.production_runtime import (
        require_context,
        revalidate_runtime_authorization,
    )
    from professor_tasks.src.task3_runtime_bridge import (
        validate_cache_context_against_p5,
        validate_manifest_source_ownership,
    )

    revalidate_runtime_authorization(runtime)
    p5_context = require_context(runtime)
    validate_cache_context_against_p5(runtime, p5_context, context)

    role_path = Path(p5_context.role_manifest_path).resolve()
    source_path = Path(runtime.preflight.source_manifest_path).resolve()
    if (not role_path.is_file() or file_sha256(role_path)
            != p5_context.metadata.get("role_manifest_sha256")):
        raise ValueError("Task 3 authenticated P5 role manifest hash mismatch")
    if (not source_path.is_file() or file_sha256(source_path)
            != runtime.preflight.source_manifest_sha256):
        raise ValueError("Task 3 corrected source manifest hash mismatch")

    selected_roles = tuple(roles)
    if selected_roles not in (("fit", "monitor"), ("outer_evaluation",)):
        raise PermissionError("Task 3 manifest role scope is not authorized")
    with role_path.open("r", encoding="utf-8", newline="") as stream:
        trusted_role_manifest = pd.DataFrame(
            row for row in csv.DictReader(stream) if row.get("role") in selected_roles
        )
    trusted_stays = set(trusted_role_manifest["stay_id"].astype(str))
    # Read only source training rows required for this P5 context. Never
    # construct a DataFrame with the historical held-out test outcomes.
    with source_path.open("r", encoding="utf-8", newline="") as stream:
        corrected_rows = [
            row for row in csv.DictReader(stream)
            if row.get("split") == "train" and row.get("stay_id") in trusted_stays
        ]
    corrected_train = pd.DataFrame(corrected_rows)
    validate_manifest_source_ownership(
        trusted_role_manifest,
        corrected_train,
        submitted_manifest=submitted_manifest,
        expected_roles=selected_roles,
    )


def prepare_supplemental_caches(
    manifest: pd.DataFrame,
    *,
    episode_loader: Callable[[Any], pd.DataFrame],
    ehr_preprocessor: Mapping[str, Any],
    context: CacheContextBinding,
    representation_sources: Mapping[tuple[str, int], tuple[str | Path, str | Path]],
    output_root: str | Path,
    authorization_path: str | Path,
    role_scope: str,
    existing_scaler: Mapping[str, Any] | None = None,
    evaluation_claim_path: str | Path | None = None,
    allowed_root: str | Path | None = None,
    p5_runtime: Any | None = None,
) -> dict[str, Any]:
    """Production cache generation requires P5 runtime and Task 3 authorization.

    ``p5_runtime`` must be a live, P5-authorized runtime; supplying a forged
    manifest or bypassing the official bridge is not sufficient.
    """
    if role_scope == "training":
        roles = ("fit", "monitor")
        operation = "cache_generation"
    elif role_scope == "outer_evaluation":
        roles = ("outer_evaluation",)
        operation = "evaluation"
    else:
        raise PermissionError("Task 3 cache role scope must be training or outer_evaluation")
    authorization = require_task3_authorization(
        authorization_path, operation=operation, expected_context=context,
    )
    if role_scope == "outer_evaluation":
        claim = _private_path(
            evaluation_claim_path or "", allowed_root=allowed_root,
        )
        locked_claim = (
            Path(allowed_root or GENERATED_ROOT).resolve()
            / "task3_evaluation_release" / "evaluation.claim.json"
        )
        if claim != locked_claim or not claim.is_file():
            raise PermissionError("Task 3 one-time evaluation claim is required")
        claim_record = json.loads(claim.read_text(encoding="utf-8"))
        if (
            claim_record.get("status") != "CLAIMED_NOT_RELEASABLE"
            or claim_record.get("authorization_seal_sha256")
            != authorization["seal_sha256"]
        ):
            raise PermissionError("Task 3 evaluation claim is incompatible")
    inventory_entries = authorization["_verified_upstream_inventory_entries"]
    # This check is intentionally INSIDE the cache builder, not just in the
    # public bridge: there is no alternative production entrypoint that can
    # accept an arbitrary EHR path for an otherwise valid stay identifier.
    _require_live_p5_manifest_ownership(
        manifest, runtime=p5_runtime, context=context, roles=roles,
    )
    frame = _validate_manifest(manifest, require_all_roles=False)
    if set(frame.role.astype(str)) != set(roles):
        raise PermissionError("Task 3 submitted manifest expands or changes the authorized role scope")
    preprocessing_hash = _validate_preprocessor(ehr_preprocessor)
    if preprocessing_hash != context.ehr_preprocessing_hash.lower():
        raise ValueError("Task 3 context and EHR preprocessing hashes differ")
    for role in roles:
        observed = ordered_string_hash(
            set(frame.loc[frame.role.eq(role), "subject_id"].astype(str))
        )
        if observed != context.role_subject_hashes[role].lower():
            raise ValueError(f"Task 3 {role} subject assignment hash mismatch")
    root = _private_path(Path(output_root) / "run", allowed_root=allowed_root)
    if root.exists():
        raise FileExistsError(f"Task 3 supplemental output already exists: {root}")
    if role_scope == "training":
        scaler = fit_supplemental_scaler(
            frame, episode_loader=episode_loader, ehr_preprocessor=ehr_preprocessor,
        )
    else:
        if not isinstance(existing_scaler, Mapping):
            raise ValueError("Task 3 outer cache requires the immutable fit-derived scaler")
        scaler = dict(existing_scaler)
        recorded_scaler_hash = scaler.get("scaler_hash")
        plain_scaler = dict(scaler)
        plain_scaler.pop("scaler_hash", None)
        if not isinstance(recorded_scaler_hash, str) or canonical_hash(plain_scaler) != recorded_scaler_hash:
            raise ValueError("Task 3 fit-derived clinical scaler hash mismatch")
    prepared: dict[str, tuple[dict[str, np.ndarray], tuple[RepresentationCacheBinding, ...]]] = {}
    for role in roles:
        role_frame = frame.loc[frame.role.eq(role)].reset_index(drop=True)
        arrays = build_role_clinical_arrays(
            role_frame, episode_loader=episode_loader, scaler=scaler,
        )
        bindings = []
        for seed in TASK3_SEEDS:
            source = representation_sources.get((role, seed))
            if source is None:
                raise ValueError(f"Task 3 representation source missing: {role}/seed{seed}")
            binding = _representation_binding(
                Path(source[0]), Path(source[1]), seed=seed, role=role, context=context,
                inventory_entry=inventory_entries[f"fold{context.fold}/seed{seed}/{role}"],
            )
            if binding.ordered_records_sha256 != ordered_record_hash(arrays):
                raise ValueError(f"Task 3 representation order/identity mismatch: {role}/seed{seed}")
            bindings.append(binding)
        prepared[role] = (arrays, tuple(bindings))
    root.parent.mkdir(parents=True, exist_ok=True)
    staging = _private_path(
        root.parent / f".{root.name}.stage-{uuid.uuid4().hex}", allowed_root=allowed_root,
    )
    staging.mkdir(parents=False, exist_ok=False)
    try:
        _atomic_json(staging / "clinical_scaler.json", scaler)
        for role in roles:
            arrays, bindings = prepared[role]
            write_supplemental_cache(
                staging / f"{role}.npz", arrays, role=role, context=context,
                representation_bindings=bindings, scaler_hash=scaler["scaler_hash"],
                generation_contract=build_clinical_generation_contract(
                    arrays, role=role, context=context, scaler_hash=scaler["scaler_hash"],
                ),
                artifact_creation_authorization_seal_sha256=authorization["seal_sha256"],
                allowed_root=allowed_root,
            )
        staging.rename(root)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    caches = {role: str(root / f"{role}.npz") for role in roles}
    return {
        "status": "complete", "fold": int(context.fold),
        "role_scope": role_scope,
        "artifact_creation_authorization_seal_sha256": authorization["seal_sha256"],
        "clinical_scaler_sha256": scaler["scaler_hash"], "cache_paths": caches,
    }

