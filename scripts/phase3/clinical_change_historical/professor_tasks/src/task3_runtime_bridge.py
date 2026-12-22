"""Task 3 Stage 4C2: authenticated P5-to-C1-to-head bridge.

No CLI, no approval creator, no cache generation, and no evaluation endpoint.
Entrypoint `load_authorized_training_inputs` only reads fit/monitor roles
AFTER live P5 + sealed Task 3 training authorization.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

ROLES = ("fit", "monitor", "calibration", "outer_evaluation")
IDENTITY_FIELDS = ("stay_id", "subject_id", "label", "role", "ehr_path", "cxr_hour", "cxr_age")
FIT_MONITOR = ("fit", "monitor")


def _load_role_filtered_manifest(path: str | Path, roles: tuple[str, ...]) -> pd.DataFrame:
    """Stream only authorized role rows; excluded labels never enter an array."""
    allowed = (FIT_MONITOR, ("outer_evaluation",))
    if tuple(roles) not in allowed:
        raise PermissionError("Task 3 manifest role expansion is forbidden")
    with Path(path).open("r", encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row.get("role") in roles]
    if not rows:
        raise ValueError("Task 3 authorized role manifest is empty")
    return pd.DataFrame(rows)


def _load_corrected_training_rows(
    path: str | Path, selected_stays: set[str],
) -> pd.DataFrame:
    """Stream selected corrected training rows without retaining held-out rows."""
    with Path(path).open("r", encoding="utf-8", newline="") as stream:
        rows = [
            row for row in csv.DictReader(stream)
            if row.get("split") == "train" and row.get("stay_id") in selected_stays
        ]
    if not rows:
        raise ValueError("Task 3 corrected source has no selected training rows")
    return pd.DataFrame(rows)


def _string_column(frame: pd.DataFrame, column: str) -> list[str]:
    if frame[column].isna().any():
        raise ValueError(f"Task 3 missing {column} identity")
    result = frame[column].astype(str).tolist()
    if not result or any(not value.strip() for value in result):
        raise ValueError(f"Task 3 empty {column} identity")
    return result


def _identity_equal(a: pd.Series, b: pd.Series, name: str) -> bool:
    if name in ("label", "cxr_hour", "cxr_age"):
        x = pd.to_numeric(a, errors="coerce").to_numpy(dtype=np.float64)
        y = pd.to_numeric(b, errors="coerce").to_numpy(dtype=np.float64)
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            return False
        return bool(np.array_equal(x, y)) if name == "label" else bool(np.allclose(x, y, atol=1e-5, rtol=0))
    return _string_column(a.to_frame(), name) == _string_column(b.to_frame(), name)


def validate_manifest_source_ownership(
    p5_role_manifest: pd.DataFrame,
    corrected_source: pd.DataFrame,
    *,
    submitted_manifest: pd.DataFrame | None = None,
    expected_roles: tuple[str, ...] = ROLES,
) -> pd.DataFrame:
    """Reject a valid-stay ID combined with somebody else's EHR path.

    Uses the P5-authenticated role manifest and P1R source, never caller input
    as a source of truth. No sorting, silent dropping, or row substitution.
    This pure function requires the caller to authenticate both source files.
    """
    if not isinstance(p5_role_manifest, pd.DataFrame) or not isinstance(corrected_source, pd.DataFrame):
        raise TypeError("Task 3 source and P5 manifest must be DataFrames")
    expected = p5_role_manifest.copy().reset_index(drop=True)
    missing = set(IDENTITY_FIELDS) - set(expected)
    if missing:
        raise ValueError(f"Task 3 verified P5 role manifest incomplete: {sorted(missing)}")
    if set(expected_roles) not in (
        set(ROLES), set(FIT_MONITOR), {"outer_evaluation"},
    ):
        raise ValueError("Task 3 selected role scope is invalid")
    if set(_string_column(expected, "role")) != set(expected_roles):
        raise ValueError("Task 3 P5 role scope differs from the required roles")
    stays = _string_column(expected, "stay_id")
    if len(set(stays)) != len(stays):
        raise ValueError("Task 3 P5 role manifest repeats a stay")
    _string_column(expected, "subject_id")
    _string_column(expected, "ehr_path")
    labels = pd.to_numeric(expected["label"], errors="coerce")
    if labels.isna().any() or not labels.isin((0, 1)).all():
        raise ValueError("Task 3 P5 manifest labels must be binary")
    ages = pd.to_numeric(expected["cxr_age"], errors="coerce").to_numpy(dtype=float)
    hours = pd.to_numeric(expected["cxr_hour"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(ages).all() or not np.isfinite(hours).all() or not ((0 <= hours) & (hours <= 48)).all():
        raise ValueError("Task 3 P5 manifest has invalid CXR timestamps")
    if not np.allclose(ages, 48.0 - hours, atol=1e-5, rtol=0):
        raise ValueError("Task 3 P5 manifest CXR age does not equal 48 minus CXR hour")
    if expected.groupby("subject_id", sort=False).role.nunique().gt(1).any():
        raise ValueError("Task 3 patient appears in multiple roles")

    # The corrected source may include the historical test rows; these must
    # not be consulted for matching. Restrict to corrected training rows only.
    if "split" not in corrected_source or not {"stay_id", "subject_id", "label", "ehr_path"}.issubset(corrected_source):
        raise ValueError("Task 3 corrected source lacks required training identity")
    source = corrected_source.loc[corrected_source["split"].astype(str).eq("train")].copy()
    source["stay_id"] = source["stay_id"].astype(str)
    if source["stay_id"].duplicated().any():
        raise ValueError("Task 3 corrected training source repeats a stay")
    indexed = source.set_index("stay_id", drop=False)
    for stay, subject, label, ehr_path in zip(
        stays, expected["subject_id"].astype(str), labels.astype(int), expected["ehr_path"].astype(str)
    ):
        if stay not in indexed.index:
            raise ValueError("Task 3 P5 stay absent from corrected training source")
        matched = indexed.loc[stay]
        if (str(matched["subject_id"]) != subject
                or int(matched["label"]) != label
                or str(matched["ehr_path"]) != ehr_path):
            raise ValueError("Task 3 P5 stay/source/EHR path ownership mismatch")
        # When the corrected source declares selected image fields, they must
        # also agree; the role manifest was built from this original source.
        p5_row = expected.loc[expected["stay_id"].astype(str).eq(stay)].iloc[0]
        for numeric_field in ("cxr_hour", "cxr_age"):
            if numeric_field in source and (not np.isfinite(float(matched[numeric_field]))
                    or not np.isclose(float(matched[numeric_field]), float(p5_row[numeric_field]), atol=1e-5, rtol=0)):
                raise ValueError(f"Task 3 source selected-CXR timing ownership mismatch: {numeric_field}")
        if "cxr_path" in source and "cxr_path" in expected and str(matched["cxr_path"]) != str(p5_row["cxr_path"]):
            raise ValueError("Task 3 source selected-CXR path ownership mismatch")
    # Source CXR time is checked when the corrected manifest supplies it.
    # The authenticated P5 role manifest remains the timing authority.
    if submitted_manifest is not None:
        if not isinstance(submitted_manifest, pd.DataFrame) or len(submitted_manifest) != len(expected):
            raise ValueError("Task 3 caller manifest length mismatch")
        actual = submitted_manifest.reset_index(drop=True)
        if set(IDENTITY_FIELDS) - set(actual):
            raise ValueError("Task 3 caller manifest identity incomplete")
        for name in IDENTITY_FIELDS:
            if not _identity_equal(expected[name], actual[name], name):
                raise ValueError(f"Task 3 caller manifest differs from authenticated P5: {name}")
    return expected


def verify_clinical_representation_timing(
    representation: Mapping[str, np.ndarray], clinical: Mapping[str, np.ndarray],
) -> None:
    """C1 validates each timing source independently; this closes their cross-source gap."""
    for name in ("stay_id", "subject_id", "label", "cxr_hour", "cxr_age"):
        if name not in representation or name not in clinical:
            raise ValueError(f"Task 3 missing paired timing/identity array: {name}")
        rep = np.asarray(representation[name])
        cls = np.asarray(clinical[name])
        if rep.shape != cls.shape or rep.ndim != 1 or len(rep) == 0:
            raise ValueError(f"Task 3 paired array shape mismatch: {name}")
        if name in ("cxr_hour", "cxr_age"):
            a = rep.astype(float)
            b = cls.astype(float)
            if not np.isfinite(a).all() or not np.isfinite(b).all() or not np.allclose(a, b, rtol=0, atol=1e-5):
                raise ValueError(f"Task 3 clinical/P5 timestamp mismatch: {name}")
            if not ((a >= 0) & (a <= 48)).all():
                raise ValueError(f"Task 3 clinical/P5 {name} outside 0..48 hours")
        elif not np.array_equal(rep.astype(str) if name != "label" else rep,
                                cls.astype(str) if name != "label" else cls):
            raise ValueError(f"Task 3 clinical/P5 patient identity mismatch: {name}")
    if not np.allclose(np.asarray(representation["cxr_age"], float),
                       48.0 - np.asarray(representation["cxr_hour"], float), rtol=0, atol=1e-5):
        raise ValueError("Task 3 CXR image-age identity violated")


def validate_cache_context_against_p5(runtime: Any, production_context: Any, cache_context: Any) -> None:
    """Bind caller's C1 context to an already authenticated P5 runtime/context."""
    manifest = runtime.manifest
    meta = production_context.metadata
    preflight = runtime.preflight
    checks = {
        "fold": (int(cache_context.fold), int(runtime.outer_fold)),
        "protocol_seal": (cache_context.protocol_seal_sha256, manifest["seal_sha256"]),
        "ledger": (cache_context.p5_ledger_sha256, runtime.ledger_sha256),
        "p5_configuration": (cache_context.p5_configuration_sha256, manifest["hashes"]["configuration_sha256"]),
        "source": (cache_context.corrected_source_manifest_sha256, preflight.source_manifest_sha256),
        "ordered_source": (cache_context.ordered_source_rows_sha256, preflight.ordered_source_rows_sha256),
        "outer_assignment": (cache_context.outer_assignment_sha256, preflight.outer_assignment_sha256),
        "split": (cache_context.split_fingerprint, production_context.split_fingerprint),
        "preprocessing": (cache_context.ehr_preprocessing_hash, production_context.preprocessing_hash),
    }
    for name, (actual, expected) in checks.items():
        if str(actual).lower() != str(expected).lower():
            raise ValueError(f"Task 3 C1 context disagrees with authenticated P5: {name}")
    if dict(cache_context.role_subject_hashes) != meta.get("role_subject_hashes"):
        raise ValueError("Task 3 C1/P5 role-subject fingerprints mismatch")
    if meta.get("historical_validation_accessed") is not False or meta.get("historical_test_accessed") is not False:
        raise ValueError("Task 3 P5 context accessed historical held-out data")


def verify_loaded_dependencies(
    dependency_hashes: Mapping[str, str], inventory_entry: Mapping[str, Any],
    *, fold: int, seed: int, role: str,
) -> None:
    if role not in FIT_MONITOR:
        raise PermissionError("Task 3 head fitting cannot load calibration/outer dependencies")
    for name, expected in (("fold", fold), ("seed", seed), ("role", role)):
        if inventory_entry.get(name) != expected:
            raise ValueError(f"Task 3 P5 checkpoint inventory mismatch: {name}")
    for key, field in (
        ("ehr_encoder", "ehr_checkpoint_sha256"),
        ("cxr_encoder", "cxr_checkpoint_sha256"),
        ("temporal_alignment", "alignment_checkpoint_sha256"),
    ):
        if str(dependency_hashes.get(key, "")).lower() != str(inventory_entry.get(field, "")).lower():
            raise ValueError(f"Task 3 authenticated P5 checkpoint mismatch: {key}")


@dataclass(frozen=True)
class TrainingInputs:
    fit: Any
    monitor: Any
    ehr_head: Any
    alignment: Any
    provenance: dict[str, str]


def load_authorized_training_inputs(
    *, runtime: Any, cache_context: Any, authorization_path: str | Path,
    generated_root: str | Path, scaler_hash: str,
    clinical_cache_paths: Mapping[str, tuple[str | Path, str | Path]],
    representation_sources: Mapping[str, tuple[str | Path, str | Path]],
    p5_context: Any | None = None,
) -> TrainingInputs:
    """Fail-closed runtime bridge. Never loads calibration/outer arrays.

    The live implementation must call through P5's authenticating loaders.
    Caller-supplied paths alone are never treated as proof of provenance.
    """
    from p5.hashing import file_sha256, canonical_hash
    from p5.production_runtime import revalidate_runtime_authorization, require_context
    from p5.production_execution import _model_dependencies
    from professor_tasks.src.task3_clinical_cache import (
        GENERATED_ROOT, require_task3_authorization, load_supplemental_cache,
    )
    from professor_tasks.src.task3_head_training import (
        Task3Dataset, require_training_runtime_authorization, assert_locked_schedule,
    )
    from professor_tasks.src.task3_representation_overlay import overlay_clinical_features

    if Path(generated_root).resolve() != GENERATED_ROOT.resolve():
        raise ValueError("Task 3 output root must be professor_tasks/generated, never original P5")
    # No patient-bearing input read before both live P5 and Task 3 auth gates.
    revalidate_runtime_authorization(runtime)
    approved = require_training_runtime_authorization(str(authorization_path), expected_context=cache_context)
    # The successor authorization must bind the new bridge and checkpoint
    # implementation, just as the existing C1 and C2 sources are bound.
    integration_sources = {
        "professor_tasks/src/task3_runtime_bridge.py": file_sha256(Path(__file__)),
        "professor_tasks/src/task3_head_artifacts.py": file_sha256(Path(__file__).with_name("task3_head_artifacts.py")),
    }
    readiness = approved.get("implementation_readiness", {})
    if (readiness.get("stage4c2_integration_source_files") != integration_sources
            or readiness.get("stage4c2_integration_source_sha256") != canonical_hash(integration_sources)):
        raise ValueError("Task 3 runtime bridge source is not bound by approval")
    assert_locked_schedule(approved["scientific_configuration"])
    if runtime.seed not in (42, 43, 44) or runtime.outer_fold not in (2, 3, 4):
        raise ValueError("Task 3 unauthorized fold/seed")
    verified_context = require_context(runtime)
    if p5_context is not None and Path(p5_context.root).resolve() != Path(verified_context.root).resolve():
        raise ValueError("Task 3 caller-supplied P5 context differs from verified runtime")
    validate_cache_context_against_p5(runtime, verified_context, cache_context)
    from p5.hashing import file_sha256 as p5_file_sha256
    if file_sha256(runtime.preflight.source_manifest_path) != runtime.preflight.source_manifest_sha256:
        raise ValueError("Task 3 corrected source manifest changed since P5 preflight")
    if p5_file_sha256(verified_context.role_manifest_path) != verified_context.metadata.get("role_manifest_sha256"):
        raise ValueError("Task 3 P5 role manifest hash mismatch")
    # Read only the fit/monitor rows required by training. Do not deserialize
    # calibration or outer-evaluation targets from either source CSV.
    role_manifest = _load_role_filtered_manifest(
        verified_context.role_manifest_path, FIT_MONITOR,
    )
    selected_stays = set(role_manifest.get("stay_id", []))
    corrected = _load_corrected_training_rows(
        runtime.preflight.source_manifest_path, selected_stays,
    )
    validate_manifest_source_ownership(role_manifest, corrected, expected_roles=FIT_MONITOR)
    keys = {"fit", "monitor"}
    if set(clinical_cache_paths) != keys or set(representation_sources) != keys:
        raise PermissionError("Task 3 training runner is restricted to fit/monitor roles")
    deps, hashes = _model_dependencies(runtime, verified_context)
    from p5.production_execution import _compat_context
    from p4.v2_artifacts import stage_paths
    official_checkpoint_paths = {
        name: stage_paths(_compat_context(verified_context), name).best.resolve()
        for name in ("ehr_encoder", "cxr_encoder", "temporal_alignment")
    }
    upstream = approved["_verified_upstream_inventory_entries"]
    datasets: dict[str, Any] = {}
    trace: dict[str, str] = {}
    for role in FIT_MONITOR:
        entry = upstream[f"fold{runtime.outer_fold}/seed{runtime.seed}/{role}"]
        verify_loaded_dependencies(hashes, entry, fold=runtime.outer_fold, seed=runtime.seed, role=role)
        for component, inv_name in (("ehr_encoder", "ehr"), ("cxr_encoder", "cxr"),
                                    ("temporal_alignment", "alignment")):
            if Path(str(entry[f"{inv_name}_checkpoint_path"])).resolve() != official_checkpoint_paths[component]:
                raise ValueError(f"Task 3 inventory checkpoint path is not the official P5 stage: {component}")
        rep_path, rep_marker = (Path(v).resolve() for v in representation_sources[role])
        if rep_path != Path(entry["representation_path"]).resolve() or rep_marker != Path(entry["completion_marker_path"]).resolve():
            raise ValueError("Task 3 role representation does not match sealed P5 inventory")
        cache, cache_marker = clinical_cache_paths[role]
        clinical, _ = load_supplemental_cache(
            cache, cache_marker, expected_role=role, expected_context=cache_context,
            expected_scaler_hash=scaler_hash, allowed_root=generated_root,
        )
        overlay = overlay_clinical_features(
            rep_path, rep_marker, cache, cache_marker,
            seed=runtime.seed, role=role, expected_context=cache_context,
            expected_scaler_hash=scaler_hash, allowed_root=generated_root,
        )
        verify_clinical_representation_timing(overlay, clinical)
        datasets[role] = Task3Dataset(overlay, role=role)
        trace[f"{role}_cache_sha256"] = file_sha256(Path(cache))
        trace[f"{role}_representation_sha256"] = file_sha256(rep_path)
        trace[f"{role}_count"] = str(len(datasets[role]))
    return TrainingInputs(
        fit=datasets["fit"], monitor=datasets["monitor"],
        ehr_head=deps["ehr_head"], alignment=deps["alignment"],
        provenance={
            **trace, "fold": str(runtime.outer_fold), "seed": str(runtime.seed),
            "clinical_scaler_sha256": scaler_hash,
            "task3_authorization_seal_sha256": cache_context.task3_authorization_seal_sha256,
            "p5_ehr_encoder_sha256": hashes["ehr_encoder"],
            "p5_cxr_encoder_sha256": hashes["cxr_encoder"],
            "p5_alignment_sha256": hashes["temporal_alignment"],
        },
    )


def generate_authorized_clinical_caches(
    *, runtime: Any, cache_context: Any,
    authorization_path: str | Path, generated_root: str | Path,
    output_root: str | Path,
) -> dict[str, Any]:
    """Single trusted cache-generation adapter for the C1 production function.

    This function is deliberately unusable with Stage 4B PENDING. It derives
    EHR paths from the P5-authenticated manifest, verifies per-stay ownership
    against corrected P1R, uses the verified fit preprocessor, and passes only
    original P5-inventory representation sources to Stage 4C1. It does not
    create an approval or run evaluations.
    """
    from p5.hashing import file_sha256, canonical_hash
    from p5.production_runtime import revalidate_runtime_authorization, require_context
    from professor_tasks.src.task3_clinical_cache import (
        GENERATED_ROOT, require_task3_authorization, prepare_supplemental_caches,
    )
    import json

    if Path(generated_root).resolve() != GENERATED_ROOT.resolve():
        raise ValueError("Task 3 output root must be professor_tasks/generated, never original P5")
    revalidate_runtime_authorization(runtime)
    approved = require_task3_authorization(
        authorization_path, operation="cache_generation", expected_context=cache_context,
    )
    integration_sources = {
        "professor_tasks/src/task3_runtime_bridge.py": file_sha256(Path(__file__)),
        "professor_tasks/src/task3_head_artifacts.py": file_sha256(Path(__file__).with_name("task3_head_artifacts.py")),
    }
    readiness = approved.get("implementation_readiness", {})
    if (readiness.get("stage4c2_integration_source_files") != integration_sources
            or readiness.get("stage4c2_integration_source_sha256") != canonical_hash(integration_sources)):
        raise ValueError("Task 3 clinical-cache bridge implementation not hash-bound")
    ctx = require_context(runtime)
    validate_cache_context_against_p5(runtime, ctx, cache_context)
    if file_sha256(runtime.preflight.source_manifest_path) != runtime.preflight.source_manifest_sha256:
        raise ValueError("Task 3 corrected source changed after P5 preflight")
    if file_sha256(ctx.role_manifest_path) != ctx.metadata["role_manifest_sha256"]:
        raise ValueError("Task 3 P5 role manifest hash mismatch")
    verified_manifest = _load_role_filtered_manifest(ctx.role_manifest_path, FIT_MONITOR)
    selected_stays = set(verified_manifest["stay_id"].astype(str))
    corrected = _load_corrected_training_rows(
        runtime.preflight.source_manifest_path, selected_stays,
    )
    manifest = validate_manifest_source_ownership(
        verified_manifest, corrected, expected_roles=FIT_MONITOR,
    )
    preprocessor_path = Path(ctx.root) / "transforms" / "ehr_preprocessor.json"
    if file_sha256(preprocessor_path) != ctx.metadata.get("preprocessing_file_sha256"):
        raise ValueError("Task 3 verified P5 fit EHR preprocessor hash mismatch")
    preprocessor = json.loads(preprocessor_path.read_text(encoding="utf-8"))
    if preprocessor.get("preprocessing_hash") != ctx.preprocessing_hash:
        raise ValueError("Task 3 P5 preprocessor identity mismatch")
    entries = approved["_verified_upstream_inventory_entries"]
    sources = {
        (role, seed): (
            entries[f"fold{cache_context.fold}/seed{seed}/{role}"]["representation_path"],
            entries[f"fold{cache_context.fold}/seed{seed}/{role}"]["completion_marker_path"],
        )
        for role in FIT_MONITOR for seed in (42, 43, 44)
    }
    return prepare_supplemental_caches(
        manifest, episode_loader=pd.read_csv, ehr_preprocessor=preprocessor,
        context=cache_context, representation_sources=sources,
        output_root=output_root, authorization_path=authorization_path,
        role_scope="training", allowed_root=generated_root, p5_runtime=runtime,
    )


def generate_authorized_outer_clinical_cache(
    *, runtime: Any, cache_context: Any,
    authorization_path: str | Path, generated_root: str | Path,
    output_root: str | Path, training_scaler_path: str | Path,
    evaluation_claim_path: str | Path,
) -> dict[str, Any]:
    """Materialize only the fold-relative outer cache after the release claim."""
    import json
    from p5.hashing import file_sha256
    from p5.production_runtime import revalidate_runtime_authorization, require_context
    from professor_tasks.src.task3_clinical_cache import (
        GENERATED_ROOT, prepare_supplemental_caches, require_task3_authorization,
    )

    root = Path(generated_root).resolve()
    if root != GENERATED_ROOT.resolve():
        raise ValueError("Task 3 output root must be professor_tasks/generated")
    claim = Path(evaluation_claim_path).resolve()
    expected_claim = root / "task3_evaluation_release" / "evaluation.claim.json"
    if claim != expected_claim or not claim.is_file():
        raise PermissionError("Task 3 one-time evaluation claim is required before outer cache access")
    revalidate_runtime_authorization(runtime)
    approved = require_task3_authorization(
        authorization_path, operation="evaluation", expected_context=cache_context,
    )
    claim_record = json.loads(claim.read_text(encoding="utf-8"))
    if (
        claim_record.get("status") != "CLAIMED_NOT_RELEASABLE"
        or claim_record.get("authorization_seal_sha256") != approved["seal_sha256"]
    ):
        raise PermissionError("Task 3 evaluation claim is incompatible")
    ctx = require_context(runtime)
    validate_cache_context_against_p5(runtime, ctx, cache_context)
    if file_sha256(ctx.role_manifest_path) != ctx.metadata["role_manifest_sha256"]:
        raise ValueError("Task 3 P5 role manifest hash mismatch")
    if file_sha256(runtime.preflight.source_manifest_path) != runtime.preflight.source_manifest_sha256:
        raise ValueError("Task 3 corrected source changed after P5 preflight")
    role_manifest = _load_role_filtered_manifest(
        ctx.role_manifest_path, ("outer_evaluation",),
    )
    selected_stays = set(role_manifest["stay_id"].astype(str))
    corrected = _load_corrected_training_rows(
        runtime.preflight.source_manifest_path, selected_stays,
    )
    manifest = validate_manifest_source_ownership(
        role_manifest, corrected, expected_roles=("outer_evaluation",),
    )
    preprocessor_path = Path(ctx.root) / "transforms" / "ehr_preprocessor.json"
    if file_sha256(preprocessor_path) != ctx.metadata.get("preprocessing_file_sha256"):
        raise ValueError("Task 3 verified P5 fit EHR preprocessor hash mismatch")
    preprocessor = json.loads(preprocessor_path.read_text(encoding="utf-8"))
    scaler_path = Path(training_scaler_path).resolve()
    expected_scaler_path = (
        root / "task3_clinical" / f"fold{cache_context.fold}" / "run" /
        "clinical_scaler.json"
    )
    if scaler_path != expected_scaler_path or not scaler_path.is_file():
        raise ValueError("Task 3 outer cache scaler is not the locked fit-derived scaler")
    scaler = json.loads(scaler_path.read_text(encoding="utf-8"))
    entries = approved["_verified_upstream_inventory_entries"]
    sources = {
        ("outer_evaluation", seed): (
            entries[f"fold{cache_context.fold}/seed{seed}/outer_evaluation"]["representation_path"],
            entries[f"fold{cache_context.fold}/seed{seed}/outer_evaluation"]["completion_marker_path"],
        )
        for seed in (42, 43, 44)
    }
    return prepare_supplemental_caches(
        manifest, episode_loader=pd.read_csv, ehr_preprocessor=preprocessor,
        context=cache_context, representation_sources=sources,
        output_root=output_root, authorization_path=authorization_path,
        role_scope="outer_evaluation", existing_scaler=scaler,
        evaluation_claim_path=claim,
        allowed_root=generated_root, p5_runtime=runtime,
    )
