"""Guarded contracts for future P4/V2 training stages (no training code)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from p4.context_pipeline import (
    CONTEXT_CACHE_SCHEMA_VERSION,
    CONTEXT_FEATURE_VERSIONS,
    CONTEXT_ORCHESTRATOR_VERSION,
    file_sha256,
)
from p4.v2_protocol import (
    IMAGENET_RESNET34_URL,
    PROTOCOL_VERSION,
    ROLES,
    V2Split,
    assert_v2_checkpoint_provenance,
    canonical_hash,
    load_v2_split,
    ordered_hash,
    require_generated_path,
    subject_hash,
    validate_v2_preprocessor,
)


REPRESENTATION_CONTRACT_VERSION = "p4-stage-b1-representation-contract-v1"
ALIGNMENT_CONTRACT_VERSION = "p4-stage-b1-alignment-contract-v1"


@dataclass(frozen=True)
class PreparedV2Context:
    root: Path
    allowed_root: Path
    protocol: V2Split
    metadata: dict[str, Any]
    cache_paths: dict[str, Path]
    transform_hash: str
    feature_versions: dict[str, str]
    clinical_variable_names: tuple[str, ...]
    quality_proxy_names: tuple[str, ...]


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def require_v2_prepared_context(
    root: str | Path,
    *,
    allowed_root: str | Path | None = None,
    source_artifact_root: str | Path | None = None,
) -> PreparedV2Context:
    """Require a complete, internally consistent B1 context before a later stage."""
    output = require_generated_path(root, allowed_root=allowed_root)
    marker_path = output / "prepare_context_complete.json"
    if not marker_path.is_file():
        raise ValueError("B1 context completion marker is missing")
    metadata = _load_json(marker_path)
    if metadata.get("status") != "complete":
        raise ValueError("B1 context stage is incomplete")
    expected_versions = {
        "orchestrator_version": CONTEXT_ORCHESTRATOR_VERSION,
        "context_cache_schema_version": CONTEXT_CACHE_SCHEMA_VERSION,
        "protocol_version": PROTOCOL_VERSION,
    }
    if any(metadata.get(name) != value for name, value in expected_versions.items()):
        raise ValueError("B1 context has incompatible or V1 provenance")
    if metadata.get("historical_validation_accessed") is not False or metadata.get(
        "historical_test_accessed"
    ) is not False:
        raise ValueError("B1 context provenance permits historical split access")
    config = metadata.get("resolved_config")
    if not isinstance(config, Mapping) or canonical_hash(dict(config)) != metadata.get("resolved_config_hash"):
        raise ValueError("B1 resolved configuration hash mismatch")
    protocol = load_v2_split(output, allowed_root=allowed_root)
    if metadata.get("split_fingerprint") != protocol.fingerprint:
        raise ValueError("B1 split fingerprint mismatch")
    if metadata.get("feature_versions") != CONTEXT_FEATURE_VERSIONS:
        raise ValueError("B1 feature version mismatch")

    transform_paths = {
        "ehr_preprocessor": output / "transforms" / "ehr_preprocessor.json",
        "clinical_change_scaler": output / "transforms" / "clinical_change_scaler.json",
        "quality_normalizer": output / "transforms" / "quality_normalizer.json",
    }
    recorded_file_hashes = metadata.get("transform_file_sha256", {})
    if any(not path.is_file() or file_sha256(path) != recorded_file_hashes.get(name)
           for name, path in transform_paths.items()):
        raise ValueError("B1 transform file is missing or its transform hash changed")
    preprocessor = _load_json(transform_paths["ehr_preprocessor"])
    preprocessor_hash = validate_v2_preprocessor(preprocessor, protocol=protocol)
    clinical = _load_json(transform_paths["clinical_change_scaler"])
    clinical_unsigned = dict(clinical)
    clinical_hash = clinical_unsigned.pop("scaler_hash", None)
    quality = _load_json(transform_paths["quality_normalizer"])
    quality_unsigned = dict(quality)
    quality_hash = quality_unsigned.pop("normalizer_hash", None)
    if canonical_hash(clinical_unsigned) != clinical_hash or canonical_hash(quality_unsigned) != quality_hash:
        raise ValueError("B1 fit-derived transform hash mismatch")
    logical = {
        "ehr_preprocessing_hash": preprocessor_hash,
        "clinical_change_scaler_hash": clinical_hash,
        "quality_normalizer_hash": quality_hash,
    }
    if metadata.get("transform_hashes") != logical:
        raise ValueError("B1 transform provenance differs from fitted artifacts")
    combined = canonical_hash({
        "protocol_version": PROTOCOL_VERSION,
        "split_fingerprint": protocol.fingerprint,
        **logical,
    })
    if combined != metadata.get("context_transform_hash"):
        raise ValueError("B1 combined transform hash mismatch")

    source_hashes = metadata.get("source_hashes")
    if not isinstance(source_hashes, Mapping) or any(
        not isinstance(source_hashes.get(name), str) or len(source_hashes[name]) != 64
        for name in ("corrected_manifest_sha256", "p1r_marker_sha256")
    ):
        raise ValueError("B1 source hashes are missing")
    if source_artifact_root is not None:
        source = Path(source_artifact_root).expanduser().resolve()
        actual = {
            "corrected_manifest_sha256": file_sha256(source / "cache" / "trcg_manifest.csv"),
            "p1r_marker_sha256": file_sha256(source / "p1r_run.json"),
        }
        if actual != dict(source_hashes):
            raise ValueError("B1 source manifest or corrected marker hash changed")

    relative_caches = metadata.get("cache_paths")
    if not isinstance(relative_caches, Mapping) or set(relative_caches) != set(ROLES):
        raise ValueError("B1 role cache list is incomplete")
    cache_paths = {}
    for role in ROLES:
        candidate = (output / str(relative_caches[role])).resolve()
        if output not in candidate.parents or not candidate.is_file():
            raise ValueError(f"B1 {role} cache is missing or outside the completed root")
        sidecar = candidate.with_suffix(".provenance.json")
        if not sidecar.is_file() or _load_json(sidecar).get("status") != "complete":
            raise ValueError(f"B1 {role} cache completion metadata is missing")
        cache_paths[role] = candidate
    base = Path(allowed_root).resolve() if allowed_root is not None else Path(__file__).resolve().parent
    context = PreparedV2Context(
        output, base, protocol, metadata, cache_paths, combined,
        dict(CONTEXT_FEATURE_VERSIONS),
        tuple(metadata.get("clinical_variable_names", ())),
        tuple(metadata.get("quality_proxy_names", ())),
    )
    # Load and validate one role at a time, including NPZ content hashes, order,
    # labels, shapes, versions, and the resolved configuration binding.
    from p4.context_pipeline import load_b1_context_cache
    for role in ROLES:
        load_b1_context_cache(cache_paths[role], context=context, role=role)
    return context


def _validate_initialization(component: str, initialization: Mapping[str, Any]) -> None:
    if initialization.get("uses_development_labels") is not False:
        raise ValueError("encoder initialization may use development labels")
    if initialization.get("patient_overlap") != "none":
        raise ValueError("encoder initialization patient overlap is not absent")
    kind = initialization.get("kind")
    if component == "ehr_encoder" and kind != "random":
        raise ValueError("EHR encoder initialization must be random in the V2 clean protocol")
    if component == "cxr_encoder" and kind not in {"random", "imagenet_resnet34"}:
        raise ValueError("CXR encoder initialization must be random or verified ImageNet")
    if kind == "imagenet_resnet34":
        if initialization.get("source_url") != IMAGENET_RESNET34_URL or not str(
            initialization.get("source_sha256", "")
        ).startswith("b627a593"):
            raise ValueError("CXR ImageNet initialization provenance is not verified")


def encoder_training_contract(
    context: PreparedV2Context,
    *,
    component: str,
    initialization: Mapping[str, Any],
) -> dict[str, Any]:
    """Return metadata required by a future encoder trainer; execute nothing."""
    if component not in {"ehr_encoder", "cxr_encoder"}:
        raise ValueError("unsupported V2 encoder component")
    _validate_initialization(component, initialization)
    return {
        "contract_version": CONTEXT_ORCHESTRATOR_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "split_fingerprint": context.protocol.fingerprint,
        "context_transform_hash": context.transform_hash,
        "component": component,
        "fit_role": "fit",
        "selection_role": "monitor",
        "development_use": "evaluation_only",
        "initialization": dict(initialization),
        "historical_validation_accessed": False,
        "historical_test_accessed": False,
    }


def representation_cache_contract(
    context: PreparedV2Context,
    *,
    role: str,
    ehr_provenance: Mapping[str, Any],
    cxr_provenance: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate clean encoder provenance and bind a future representation cache."""
    if role not in ROLES:
        raise ValueError("unsupported V2 representation role")
    assert_v2_checkpoint_provenance(
        ehr_provenance, context.protocol, component="ehr_encoder", supervised=True,
    )
    assert_v2_checkpoint_provenance(
        cxr_provenance, context.protocol, component="cxr_encoder", supervised=True,
    )
    frame = context.protocol.manifest.loc[context.protocol.manifest.role.eq(role)].reset_index(drop=True)
    return {
        "contract_version": REPRESENTATION_CONTRACT_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "split_fingerprint": context.protocol.fingerprint,
        "context_transform_hash": context.transform_hash,
        "role": role,
        "role_subject_hash": subject_hash(frame.subject_id),
        "ordered_stay_hash": ordered_hash(frame.stay_id),
        "ordered_subject_hash": ordered_hash(frame.subject_id),
        "ordered_label_hash": ordered_hash(frame.label.astype(int)),
        "ehr_encoder_provenance_hash": canonical_hash(dict(ehr_provenance)),
        "cxr_encoder_provenance_hash": canonical_hash(dict(cxr_provenance)),
        "quality_proxy_field": "quality_proxy_normalized",
        "prediction_entropy_field": "cxr_prediction_entropy",
        "prediction_entropy_is_quality_proxy": False,
        "historical_validation_accessed": False,
        "historical_test_accessed": False,
    }


def alignment_training_contract(
    context: PreparedV2Context,
    representation_metadata: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Require all three compatible representation roles before future alignment."""
    if set(representation_metadata) != set(ROLES):
        raise ValueError("alignment requires fit, monitor, and development representations")
    for role in ROLES:
        item = representation_metadata[role]
        frame = context.protocol.manifest.loc[
            context.protocol.manifest.role.eq(role)
        ].reset_index(drop=True)
        required = {
            "contract_version": REPRESENTATION_CONTRACT_VERSION,
            "protocol_version": PROTOCOL_VERSION,
            "split_fingerprint": context.protocol.fingerprint,
            "context_transform_hash": context.transform_hash,
            "role": role,
            "role_subject_hash": subject_hash(frame.subject_id),
            "ordered_stay_hash": ordered_hash(frame.stay_id),
            "ordered_subject_hash": ordered_hash(frame.subject_id),
            "ordered_label_hash": ordered_hash(frame.label.astype(int)),
        }
        if any(item.get(name) != value for name, value in required.items()):
            raise ValueError(f"alignment {role} representation provenance mismatch")
        if item.get("historical_validation_accessed") is not False or item.get(
            "historical_test_accessed"
        ) is not False:
            raise ValueError("alignment representation provenance permits historical split access")
    return {
        "contract_version": ALIGNMENT_CONTRACT_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "split_fingerprint": context.protocol.fingerprint,
        "context_transform_hash": context.transform_hash,
        "fit_role": "fit",
        "selection_role": "monitor",
        "development_use": "evaluation_only",
        "representation_contract_hashes": {
            role: canonical_hash(dict(representation_metadata[role])) for role in ROLES
        },
        "historical_validation_accessed": False,
        "historical_test_accessed": False,
    }
