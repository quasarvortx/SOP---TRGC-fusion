"""P5 Phase 2B corrected-source adapter and four-role context artifacts.

Patient-bearing outputs are confined to ``p5/generated``.  This module never
reads historical validation/test rows and never computes evaluation metrics.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd

from p4.context_pipeline import _padded_ehr
from p4.v2_protocol import (
    V2Split as P4V2Split,
    build_v2_stay,
    canonical_hash as p4_canonical_hash,
    fit_v2_ehr_preprocessor,
    validate_v2_preprocessor,
)
from p5.hashing import canonical_hash, file_sha256, ordered_string_hash, seal_record, verify_record_seal
from p5.historical_outer import HistoricalOuterBundle, load_frozen_outer_assignment
from p5.phase2b_protocol import PHASE2B_PROTOCOL_VERSION
from p5.protocol import MODEL_SEEDS
from p5.splitting import GENERATED_ROOT
from p5.v2_splitting import ROLES, V2FourRoleSplit


PRODUCTION_CONTEXT_VERSION = "p5-phase2b-four-role-context-v1"
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ASSIGNMENT_ROOT = REPO_ROOT / "p5" / "generated" / "historical_outer_v1"
DEFAULT_P3_SPLIT = REPO_ROOT / "p3" / "clean" / "seed42_fold0" / "split_manifest.csv"
DEFAULT_P4_SPLIT = (
    REPO_ROOT / "p4" / "generated" / "p3-clean-v2-seed42-outer1-monitor0"
    / "split_manifest.csv"
)


@dataclass(frozen=True)
class ProductionPreflight:
    artifact_root: Path
    source_manifest_path: Path
    p1r_marker_path: Path
    source_manifest_sha256: str
    p1r_marker_sha256: str
    ordered_source_rows_sha256: str
    outer_assignment_sha256: str
    per_fold_subject_hashes: dict[str, str]
    source_row_count: int
    subject_count: int
    historical_equivalence: dict[str, bool]
    historical_validation_accessed: bool = False
    historical_test_accessed: bool = False

    def protocol_source_binding(self) -> dict[str, Any]:
        return {
            "corrected_p1r_run_marker_sha256": self.p1r_marker_sha256,
            "corrected_training_manifest_sha256": self.source_manifest_sha256,
            "ordered_training_rows_sha256": self.ordered_source_rows_sha256,
            "full_outer_assignment_sha256": self.outer_assignment_sha256,
            "per_fold_subject_hashes": dict(self.per_fold_subject_hashes),
            "source_row_count": self.source_row_count,
            "subject_count": self.subject_count,
            "historical_equivalence": dict(self.historical_equivalence),
            "historical_validation_accessed": False,
            "historical_test_accessed": False,
        }


@dataclass(frozen=True)
class ProductionContext:
    root: Path
    split_fingerprint: str
    preprocessing_hash: str
    p4_compatibility_fingerprint: str
    role_manifest_path: Path
    cache_paths: dict[str, Path]
    metadata: dict[str, Any]


def _atomic_json(payload: Mapping[str, Any], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(json.dumps(dict(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, destination)


def _atomic_npz(destination: Path, arrays: Mapping[str, Any]) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **{name: np.asarray(value) for name, value in arrays.items()})
    os.replace(temporary, destination)


def _private_path(path: str | Path) -> Path:
    candidate = Path(path).expanduser().resolve()
    generated = GENERATED_ROOT.resolve()
    if candidate == generated or not candidate.is_relative_to(generated):
        raise ValueError("P5 patient-bearing output must be below p5/generated")
    return candidate


def production_run_root(*, outer_fold: int, seed: int) -> Path:
    if int(outer_fold) not in (2, 3, 4):
        raise ValueError("P5 production outer fold is not a candidate")
    if int(seed) not in MODEL_SEEDS:
        raise ValueError("P5 production model seed is not predeclared")
    return (
        GENERATED_ROOT / PHASE2B_PROTOCOL_VERSION
        / f"fold{int(outer_fold)}" / f"seed{int(seed)}"
    ).resolve()


def preflight_corrected_source(
    artifact_root: str | Path,
    *,
    assignment_root: str | Path = DEFAULT_ASSIGNMENT_ROOT,
    p3_split_path: str | Path = DEFAULT_P3_SPLIT,
    p4_split_path: str | Path = DEFAULT_P4_SPLIT,
) -> ProductionPreflight:
    """Verify corrected train-only source and the frozen historical assignment."""
    root = Path(artifact_root).expanduser().resolve()
    source = root / "cache" / "trcg_manifest.csv"
    marker = root / "p1r_run.json"
    if not source.is_file() or not marker.is_file():
        raise FileNotFoundError("corrected P1R source manifest or run marker is missing")
    marker_payload = json.loads(marker.read_text(encoding="utf-8"))
    if marker_payload.get("pipeline_version") != "p1r-v1":
        raise ValueError("P5 requires the corrected P1R pipeline marker")
    source_digest = file_sha256(source)
    if marker_payload.get("corrected_manifest_sha256") != source_digest:
        raise ValueError("corrected P1R marker does not bind the source manifest")
    if marker_payload.get("historical_test_for_development") is not False:
        raise ValueError("corrected P1R marker permits historical test development")
    bundle = load_frozen_outer_assignment(
        assignment_root, source, p3_split_path, p4_split_path,
    )
    metadata = bundle.metadata
    if metadata.get("historical_validation_accessed") is not False or metadata.get(
        "historical_test_accessed"
    ) is not False:
        raise ValueError("historical outer evidence permits historical evaluation access")
    if metadata.get("historical_equivalence") != {"p3_fold0": True, "p4_fold1": True}:
        raise ValueError("historical P3/P4 fold identity is not verified")
    return ProductionPreflight(
        artifact_root=root,
        source_manifest_path=source,
        p1r_marker_path=marker,
        source_manifest_sha256=source_digest,
        p1r_marker_sha256=file_sha256(marker),
        ordered_source_rows_sha256=str(metadata["ordered_source_rows_sha256"]),
        outer_assignment_sha256=str(metadata["full_outer_assignment_sha256"]),
        per_fold_subject_hashes={
            str(key): str(value) for key, value in metadata["per_fold_subject_hashes"].items()
        },
        source_row_count=int(metadata["source_row_count"]),
        subject_count=int(metadata["subject_count"]),
        historical_equivalence=dict(metadata["historical_equivalence"]),
    )


def validate_four_role_split(split: V2FourRoleSplit, bundle: HistoricalOuterBundle) -> dict[str, str]:
    if set(split.manifest.role.astype(str)) != set(ROLES):
        raise ValueError("P5 four-role manifest is incomplete")
    subject_sets = {role: set(split.subjects(role)) for role in ROLES}
    if any(subject_sets[a] & subject_sets[b] for a, b in combinations(ROLES, 2)):
        raise ValueError("P5 four-role subject isolation failed")
    outer_fold = int(split.settings["outer_fold"])
    expected_outer = set(bundle.assignment.loc[bundle.assignment.outer_fold.eq(outer_fold), "subject_id"].astype(str))
    if subject_sets["outer_evaluation"] != expected_outer:
        raise ValueError("P5 outer role differs from the frozen historical assignment")
    if split.outer_assignment_sha256 != bundle.metadata["full_outer_assignment_sha256"]:
        raise ValueError("P5 split outer-assignment fingerprint mismatch")
    return {role: ordered_string_hash(values) for role, values in subject_sets.items()}


def enrich_outer_bundle_for_context(
    bundle: HistoricalOuterBundle, source_manifest_path: str | Path,
) -> HistoricalOuterBundle:
    """Attach verified P1R paths without changing the frozen fold-identity module."""
    raw = pd.read_csv(source_manifest_path, dtype={"subject_id": str, "stay_id": str})
    full = raw.loc[raw["split"].astype(str).eq("train")].copy().reset_index(drop=True)
    core = bundle.source_manifest.reset_index(drop=True)
    if len(full) != len(core):
        raise ValueError("P5 context source row count differs from the frozen assignment")
    for name in ("subject_id", "stay_id"):
        if not np.array_equal(full[name].astype(str).to_numpy(), core[name].astype(str).to_numpy()):
            raise ValueError(f"P5 context source {name} order differs from the frozen assignment")
    if not np.array_equal(full["label"].to_numpy(np.int64), core["label"].to_numpy(np.int64)):
        raise ValueError("P5 context source labels differ from the frozen assignment")
    required = {"ehr_path", "cxr_path"}
    if required - set(full):
        raise ValueError("P5 context source lacks verified EHR/CXR paths")
    return HistoricalOuterBundle(full, bundle.assignment, bundle.metadata)


def _p4_preprocessing_protocol(split: V2FourRoleSplit) -> P4V2Split:
    # P4 compatibility is limited to fit/monitor plus calibration-as-held-out.
    # Outer-evaluation subjects are bound by P5 provenance but are deliberately
    # absent from every supervised upstream protocol object.
    frame = split.manifest.loc[split.manifest.role.ne("outer_evaluation")].copy()
    frame["role"] = frame.role.replace({"calibration": "development"})
    fingerprint = p4_canonical_hash({
        "adapter": PRODUCTION_CONTEXT_VERSION,
        "p5_split_fingerprint": split.fingerprint,
        "fit_subjects": sorted(split.subjects("fit")),
        "monitor_subjects": sorted(split.subjects("monitor")),
        "held_out_subjects": sorted(split.subjects("calibration")),
    })
    return P4V2Split(frame.reset_index(drop=True), fingerprint, {
        "adapter": PRODUCTION_CONTEXT_VERSION,
        "p5_split_fingerprint": split.fingerprint,
    })


def prepare_production_context(
    *,
    split: V2FourRoleSplit,
    bundle: HistoricalOuterBundle,
    preflight: ProductionPreflight,
    output_root: str | Path,
    protocol_seal_sha256: str,
    configuration_sha256: str,
    episode_loader: Callable[[Any], pd.DataFrame] = pd.read_csv,
) -> ProductionContext:
    """Fit P4's verified EHR transform on P5 fit subjects and freeze it for all roles."""
    output = _private_path(output_root)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"P5 context output already exists: {output}")
    if any(len(str(value)) != 64 for value in (protocol_seal_sha256, configuration_sha256)):
        raise ValueError("P5 context protocol/configuration hashes are invalid")
    role_hashes = validate_four_role_split(split, bundle)
    if preflight.protocol_source_binding()["full_outer_assignment_sha256"] != split.outer_assignment_sha256:
        raise ValueError("P5 preflight and split outer assignment differ")
    output.mkdir(parents=True, exist_ok=False)
    role_manifest = output / "role_manifest.csv"
    split.manifest.to_csv(role_manifest, index=False)

    p4_protocol = _p4_preprocessing_protocol(split)
    preprocessor = fit_v2_ehr_preprocessor(p4_protocol, episode_loader=episode_loader)
    preprocessing_hash = validate_v2_preprocessor(preprocessor, protocol=p4_protocol)
    transforms = output / "transforms" / "ehr_preprocessor.json"
    _atomic_json(preprocessor, transforms)

    cache_paths: dict[str, Path] = {}
    cache_hashes: dict[str, str] = {}
    for role in ROLES:
        frame = split.manifest.loc[split.manifest.role.eq(role)].reset_index(drop=True)
        events = [
            build_v2_stay(row, preprocessor, protocol=p4_protocol, episode_loader=episode_loader)
            for _, row in frame.iterrows()
        ]
        arrays: dict[str, Any] = {
            "stay_id": frame.stay_id.astype(str).to_numpy(dtype=str),
            "subject_id": frame.subject_id.astype(str).to_numpy(dtype=str),
            "label": frame.label.to_numpy(dtype=np.int64),
            "cxr_path": frame.cxr_path.astype(str).to_numpy(dtype=str),
            "cxr_hour": frame.cxr_hour.to_numpy(dtype=np.float32),
            "cxr_age": frame.cxr_age.to_numpy(dtype=np.float32),
            "prediction_hour": np.full(len(frame), 48.0, dtype=np.float32),
        }
        arrays.update(_padded_ehr(events))
        cache = output / "context" / f"{role}.npz"
        _atomic_npz(cache, arrays)
        cache_paths[role] = cache
        cache_hashes[role] = file_sha256(cache)

    metadata = seal_record({
        "status": "complete",
        "context_version": PRODUCTION_CONTEXT_VERSION,
        "protocol_seal_sha256": protocol_seal_sha256,
        "configuration_sha256": configuration_sha256,
        "split_fingerprint": split.fingerprint,
        "outer_assignment_sha256": split.outer_assignment_sha256,
        "ordered_source_rows_sha256": split.ordered_source_rows_sha256,
        "source_binding": preflight.protocol_source_binding(),
        "role_subject_hashes": role_hashes,
        "role_manifest_sha256": file_sha256(role_manifest),
        "preprocessing_hash": preprocessing_hash,
        "preprocessing_file_sha256": file_sha256(transforms),
        "preprocessing_fit_role": "fit",
        "p4_compatibility_fingerprint": p4_protocol.fingerprint,
        "cache_sha256": cache_hashes,
        "historical_validation_accessed": False,
        "historical_test_accessed": False,
        "contains_patient_identifiers": True,
        "publication_safe": False,
    })
    _atomic_json(metadata, output / "context.complete.json")
    return ProductionContext(
        output, split.fingerprint, preprocessing_hash, p4_protocol.fingerprint,
        role_manifest, cache_paths, metadata,
    )


def load_production_context(
    root: str | Path,
    *,
    expected_protocol_seal_sha256: str,
    expected_configuration_sha256: str,
) -> ProductionContext:
    output = _private_path(root)
    marker = output / "context.complete.json"
    if not marker.is_file():
        raise FileNotFoundError("P5 production context completion marker is missing")
    metadata = json.loads(marker.read_text(encoding="utf-8"))
    verify_record_seal(metadata, label="P5 production context")
    expected = {
        "status": "complete",
        "context_version": PRODUCTION_CONTEXT_VERSION,
        "protocol_seal_sha256": expected_protocol_seal_sha256,
        "configuration_sha256": expected_configuration_sha256,
        "historical_validation_accessed": False,
        "historical_test_accessed": False,
    }
    for name, value in expected.items():
        if metadata.get(name) != value:
            raise ValueError(f"P5 production context mismatch: {name}")
    role_manifest = output / "role_manifest.csv"
    transform = output / "transforms" / "ehr_preprocessor.json"
    if file_sha256(role_manifest) != metadata.get("role_manifest_sha256"):
        raise ValueError("P5 context role manifest hash mismatch")
    if file_sha256(transform) != metadata.get("preprocessing_file_sha256"):
        raise ValueError("P5 context preprocessing hash mismatch")
    cache_paths = {role: output / "context" / f"{role}.npz" for role in ROLES}
    for role, path in cache_paths.items():
        if not path.is_file() or file_sha256(path) != metadata.get("cache_sha256", {}).get(role):
            raise ValueError(f"P5 context cache hash mismatch: {role}")
    return ProductionContext(
        output, str(metadata["split_fingerprint"]), str(metadata["preprocessing_hash"]),
        str(metadata["p4_compatibility_fingerprint"]), role_manifest, cache_paths, metadata,
    )

