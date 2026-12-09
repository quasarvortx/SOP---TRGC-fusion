"""Authorized P5 Phase 2B orchestration contracts.

The functions in this module are deliberately entered only after the live
protocol/ledger/source gate has passed in :mod:`p5.phase2_pipeline`.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from p5.hashing import file_sha256, ordered_string_hash
from p5.historical_outer import load_frozen_outer_assignment
from p5.ledger import authorize_fold
from p5.phase2b_protocol import require_phase2b_authorization
from p5.production_context import (
    DEFAULT_ASSIGNMENT_ROOT,
    DEFAULT_P3_SPLIT,
    DEFAULT_P4_SPLIT,
    ProductionContext,
    ProductionPreflight,
    enrich_outer_bundle_for_context,
    load_production_context,
    prepare_production_context,
    production_run_root,
    validate_four_role_split,
)
from p5.v2_splitting import INNER_ROLE_SEED, make_v2_four_role_split


@dataclass(frozen=True)
class AuthorizedRuntime:
    manifest: dict[str, Any]
    ledger: dict[str, Any]
    ledger_sha256: str
    preflight: ProductionPreflight
    outer_fold: int
    seed: int
    run_root: Path


def revalidate_runtime_authorization(runtime: AuthorizedRuntime) -> None:
    """Re-run the live gate before every public production stage entry."""
    require_phase2b_authorization(
        runtime.manifest, runtime.ledger, runtime.ledger_sha256,
        source_binding=runtime.preflight.protocol_source_binding(),
        outer_fold=runtime.outer_fold, seed=runtime.seed,
    )
    expected_root = production_run_root(outer_fold=runtime.outer_fold, seed=runtime.seed)
    if runtime.run_root.resolve() != expected_root.resolve():
        raise ValueError("P5 authorized runtime root differs from the predeclared private root")


def build_authorized_runtime(
    manifest: Mapping[str, Any],
    ledger: Mapping[str, Any],
    ledger_sha256: str,
    *,
    preflight: ProductionPreflight,
    outer_fold: int,
    seed: int,
) -> AuthorizedRuntime:
    require_phase2b_authorization(
        manifest, ledger, ledger_sha256,
        source_binding=preflight.protocol_source_binding(),
        outer_fold=outer_fold, seed=seed,
    )
    return AuthorizedRuntime(
        dict(manifest), dict(ledger), str(ledger_sha256), preflight,
        int(outer_fold), int(seed), production_run_root(outer_fold=outer_fold, seed=seed),
    )


def prepare_authorized_context(runtime: AuthorizedRuntime) -> ProductionContext:
    revalidate_runtime_authorization(runtime)
    bundle = load_frozen_outer_assignment(
        DEFAULT_ASSIGNMENT_ROOT,
        runtime.preflight.source_manifest_path,
        DEFAULT_P3_SPLIT,
        DEFAULT_P4_SPLIT,
    )
    bundle = enrich_outer_bundle_for_context(bundle, runtime.preflight.source_manifest_path)
    authorization = authorize_fold(runtime.ledger, runtime.ledger_sha256, runtime.outer_fold)
    split = make_v2_four_role_split(
        bundle, outer_fold=runtime.outer_fold, inner_seed=INNER_ROLE_SEED,
        authorization=authorization,
    )
    validate_four_role_split(split, bundle)
    return prepare_production_context(
        split=split, bundle=bundle, preflight=runtime.preflight,
        output_root=runtime.run_root / "context",
        protocol_seal_sha256=runtime.manifest["seal_sha256"],
        configuration_sha256=runtime.manifest["hashes"]["configuration_sha256"],
    )


def require_context(runtime: AuthorizedRuntime) -> ProductionContext:
    revalidate_runtime_authorization(runtime)
    return load_production_context(
        runtime.run_root / "context",
        expected_protocol_seal_sha256=runtime.manifest["seal_sha256"],
        expected_configuration_sha256=runtime.manifest["hashes"]["configuration_sha256"],
    )


def load_role_arrays(context: ProductionContext, role: str) -> dict[str, np.ndarray]:
    if role not in {"fit", "monitor", "calibration", "outer_evaluation"}:
        raise ValueError("P5 Phase 2B role is invalid")
    path = context.cache_paths[role]
    with np.load(path, allow_pickle=False) as source:
        arrays = {name: np.asarray(source[name]).copy() for name in source.files}
    required = {
        "stay_id", "subject_id", "label", "cxr_path", "cxr_hour", "cxr_age",
        "prediction_hour", "ehr_times", "ehr_values", "ehr_categories", "ehr_mask",
        "ehr_delta", "ehr_lengths",
    }
    if required - set(arrays):
        raise ValueError(f"P5 context cache lacks fields: {sorted(required - set(arrays))}")
    frame = pd.read_csv(context.role_manifest_path, dtype={"stay_id": str, "subject_id": str})
    frame = frame.loc[frame.role.eq(role)].reset_index(drop=True)
    if arrays["stay_id"].astype(str).tolist() != frame.stay_id.astype(str).tolist():
        raise ValueError("P5 role-cache stay order mismatch")
    if arrays["subject_id"].astype(str).tolist() != frame.subject_id.astype(str).tolist():
        raise ValueError("P5 role-cache subject order mismatch")
    if not np.array_equal(arrays["label"].astype(np.int64), frame.label.to_numpy(np.int64)):
        raise ValueError("P5 role-cache label mismatch")
    if not np.allclose(arrays["prediction_hour"].astype(float), 48.0):
        raise ValueError("P5 role-cache prediction horizon mismatch")
    return arrays


def locked_stage_settings(manifest: Mapping[str, Any], component: str) -> dict[str, Any]:
    if component not in {"ehr_encoder", "cxr_encoder", "temporal_alignment"}:
        raise ValueError("P5 upstream component is invalid")
    settings = dict(manifest["upstream_training"][component])
    if component == "ehr_encoder" and (
        settings.get("batch_size") != 16 or settings.get("accumulation_steps") != 8
    ):
        raise ValueError("P5 EHR locked effective-batch recipe changed")
    if component == "cxr_encoder" and (
        settings.get("batch_size") != 1 or settings.get("accumulation_steps") != 8
        or settings.get("freeze_batchnorm_running_statistics") is not True
    ):
        raise ValueError("P5 CXR 4 GB recipe changed")
    return settings


def stage_root(runtime: AuthorizedRuntime, *parts: str) -> Path:
    revalidate_runtime_authorization(runtime)
    root = runtime.run_root.joinpath(*parts).resolve()
    if not root.is_relative_to(runtime.run_root.resolve()):
        raise ValueError("P5 stage path escapes its private run root")
    return root

