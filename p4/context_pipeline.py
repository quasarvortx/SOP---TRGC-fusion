"""CPU-only orchestration for P4 Stage B1 context preparation.

This module prepares inputs. It does not import model definitions, train models,
run inference, or consume historical validation/test rows.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from p1r.ehr import VARIABLES
from p4.cache import load_v2_feature_cache, save_v2_feature_cache
from p4.clinical_change import (
    CLINICAL_CHANGE_FEATURE_VERSION,
    PRIMARY_CHANGE_VARIABLES,
    ClinicalChangeFeatures,
    RawClinicalChange,
    extract_raw_clinical_change,
    fit_clinical_change_scaler,
    transform_clinical_change,
)
from p4.cxr_quality import (
    QUALITY_PROXY_FEATURE_VERSION,
    QUALITY_PROXY_NAMES,
    QualityProxies,
    compute_quality_proxies,
    fit_quality_normalizer,
    transform_quality_proxies,
)
from p4.v2_protocol import (
    PROTOCOL_VERSION,
    ROLES,
    V2Split,
    build_v2_stay,
    canonical_hash,
    fit_v2_ehr_preprocessor,
    load_v2_source_manifest,
    make_v2_split,
    require_generated_path,
    save_v2_split,
    validate_v2_preprocessor,
)


CONTEXT_ORCHESTRATOR_VERSION = "p4-stage-b1-prepare-context-v1"
CONTEXT_CACHE_SCHEMA_VERSION = "p4-stage-b1-complete-context-v1"
CONTEXT_FEATURE_VERSIONS = {
    "context": CONTEXT_CACHE_SCHEMA_VERSION,
    "clinical_change": CLINICAL_CHANGE_FEATURE_VERSION,
    "quality_proxy": QUALITY_PROXY_FEATURE_VERSION,
}
_RUN_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(dict(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _role_frame(protocol: V2Split, role: str) -> pd.DataFrame:
    if role not in ROLES:
        raise ValueError(f"unsupported V2 role: {role}")
    frame = protocol.manifest.loc[protocol.manifest.role.eq(role)].reset_index(drop=True)
    if frame.empty:
        raise ValueError(f"V2 role is empty: {role}")
    return frame


def _padded_ehr(events: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray]:
    if not events:
        raise ValueError("cannot cache an empty V2 role")
    lengths = np.asarray([len(event["times"]) for event in events], dtype=np.int64)
    if np.any(lengths < 1):
        raise ValueError("V2 EHR event sequence is empty")
    n, maximum, variables = len(events), int(lengths.max()), len(VARIABLES)
    arrays = {
        "ehr_times": np.zeros((n, maximum), dtype=np.float32),
        "ehr_normalized_time": np.zeros((n, maximum), dtype=np.float32),
        "ehr_values": np.zeros((n, maximum, variables), dtype=np.float32),
        "ehr_categories": np.zeros((n, maximum, variables), dtype=np.int64),
        "ehr_mask": np.zeros((n, maximum, variables), dtype=np.float32),
        "ehr_delta": np.zeros((n, maximum, variables), dtype=np.float32),
        "ehr_lengths": lengths,
    }
    tensor_fields = {
        "ehr_times": "times",
        "ehr_normalized_time": "normalized_time",
        "ehr_values": "values",
        "ehr_categories": "categories",
        "ehr_mask": "mask",
        "ehr_delta": "delta",
    }
    for index, event in enumerate(events):
        length = int(lengths[index])
        for destination, source in tensor_fields.items():
            values = event[source].detach().cpu().numpy()
            arrays[destination][index, :length] = values
    return arrays


def _complete_arrays(
    frame: pd.DataFrame,
    events: Sequence[Mapping[str, Any]],
    clinical: Sequence[ClinicalChangeFeatures],
    quality: Sequence[Mapping[str, Any]],
    raw_quality: Sequence[QualityProxies],
) -> dict[str, np.ndarray]:
    if not (len(frame) == len(events) == len(clinical) == len(quality) == len(raw_quality)):
        raise ValueError("B1 context inputs are not aligned")
    arrays: dict[str, np.ndarray] = {
        "stay_id": frame.stay_id.astype(str).to_numpy(dtype=str),
        "subject_id": frame.subject_id.astype(str).to_numpy(dtype=str),
        "label": frame.label.to_numpy(dtype=np.int64),
        "cxr_path": frame.cxr_path.astype(str).to_numpy(dtype=str),
        "cxr_hour": frame.cxr_hour.to_numpy(dtype=np.float32),
        "cxr_age": frame.cxr_age.to_numpy(dtype=np.float32),
        "prediction_hour": np.full(len(frame), 48.0, dtype=np.float32),
    }
    arrays.update(_padded_ehr(events))

    vector_fields = {
        "clinical_pre_values": "pre_values",
        "clinical_post_values": "post_values",
        "clinical_pre_available": "pre_available",
        "clinical_post_available": "post_available",
        "clinical_pair_mask": "pair_mask",
        "clinical_signed_raw": "signed_raw",
        "clinical_signed_standardized": "signed_standardized",
        "clinical_absolute_standardized": "absolute_standardized",
    }
    scalar_fields = {
        "clinical_change_magnitude": "change_magnitude",
        "clinical_change_coverage": "change_coverage",
        "clinical_post_observation_count": "post_observation_count",
        "clinical_post_variable_count": "post_variable_count",
        "clinical_change_available": "change_available",
    }
    for destination, source in vector_fields.items():
        arrays[destination] = np.stack([getattr(item, source) for item in clinical]).astype(np.float32)
    for destination, source in scalar_fields.items():
        arrays[destination] = np.asarray([getattr(item, source) for item in clinical], dtype=np.float32)
    arrays["quality_proxy_raw"] = np.stack([item.values for item in raw_quality]).astype(np.float32)
    arrays["quality_proxy_normalized"] = np.stack([item["normalized"] for item in quality]).astype(np.float32)
    arrays["quality_proxy_available"] = np.stack([item["availability"] for item in quality]).astype(np.float32)
    arrays["quality_proxy_low_reliability"] = np.asarray(
        [item["low_proxy_reliability"] for item in quality], dtype=np.float32,
    )
    arrays["quality_proxy_any_available"] = np.asarray(
        [item["proxy_available"] for item in quality], dtype=np.float32,
    )
    return arrays


def validate_b1_context_arrays(arrays: Mapping[str, np.ndarray], protocol: V2Split, *, role: str) -> None:
    n = len(_role_frame(protocol, role))
    required = {
        "stay_id", "subject_id", "label", "cxr_path", "cxr_hour", "cxr_age", "prediction_hour",
        "ehr_times", "ehr_normalized_time", "ehr_values", "ehr_categories", "ehr_mask", "ehr_delta",
        "ehr_lengths", "clinical_pre_values", "clinical_post_values", "clinical_pre_available",
        "clinical_post_available", "clinical_pair_mask", "clinical_signed_raw",
        "clinical_signed_standardized", "clinical_absolute_standardized", "clinical_change_magnitude",
        "clinical_change_coverage", "clinical_post_observation_count", "clinical_post_variable_count",
        "clinical_change_available", "quality_proxy_raw", "quality_proxy_normalized",
        "quality_proxy_available", "quality_proxy_low_reliability", "quality_proxy_any_available",
    }
    missing = required - set(arrays)
    if missing:
        raise ValueError(f"B1 context cache missing fields: {sorted(missing)}")
    forbidden = {"cxr_entropy", "cxr_prediction_entropy"} & set(arrays)
    if forbidden:
        raise ValueError("CXR prediction entropy must remain separate from acquisition proxies")
    lengths = np.asarray(arrays["ehr_lengths"], dtype=np.int64)
    if lengths.shape != (n,) or np.any(lengths < 1):
        raise ValueError("B1 EHR lengths are invalid")
    maximum = np.asarray(arrays["ehr_times"]).shape[1]
    expected_ehr = {
        "ehr_times": (n, maximum), "ehr_normalized_time": (n, maximum),
        "ehr_values": (n, maximum, len(VARIABLES)),
        "ehr_categories": (n, maximum, len(VARIABLES)),
        "ehr_mask": (n, maximum, len(VARIABLES)), "ehr_delta": (n, maximum, len(VARIABLES)),
    }
    if any(np.asarray(arrays[name]).shape != shape for name, shape in expected_ehr.items()):
        raise ValueError("B1 EHR tensor shape mismatch")
    if np.any(lengths > maximum):
        raise ValueError("B1 EHR length exceeds padded width")
    for index, length in enumerate(lengths):
        if np.any(np.asarray(arrays["ehr_times"])[index, :length] > 48.0):
            raise ValueError("B1 EHR cache contains post-cutoff events")
    age = np.asarray(arrays["cxr_age"], dtype=float)
    hour = np.asarray(arrays["cxr_hour"], dtype=float)
    prediction = np.asarray(arrays["prediction_hour"], dtype=float)
    if not np.allclose(prediction, 48.0) or not np.allclose(age, prediction - hour, atol=1e-4):
        raise ValueError("B1 temporal metadata differs from the 48-hour protocol")
    clinical_width = len(PRIMARY_CHANGE_VARIABLES)
    for name in (
        "clinical_pre_values", "clinical_post_values", "clinical_pre_available",
        "clinical_post_available", "clinical_pair_mask", "clinical_signed_raw",
        "clinical_signed_standardized", "clinical_absolute_standardized",
    ):
        if np.asarray(arrays[name]).shape != (n, clinical_width):
            raise ValueError(f"B1 clinical-change shape mismatch: {name}")
    pair = np.asarray(arrays["clinical_pair_mask"], dtype=np.float32)
    available = np.asarray(arrays["clinical_change_available"], dtype=np.float32)
    if not np.array_equal(available > 0.5, pair.any(axis=1)):
        raise ValueError("B1 clinical-change availability differs from pair masks")
    for name in ("quality_proxy_raw", "quality_proxy_normalized", "quality_proxy_available"):
        if np.asarray(arrays[name]).shape != (n, len(QUALITY_PROXY_NAMES)):
            raise ValueError(f"B1 quality-proxy shape mismatch: {name}")


def load_b1_context_cache(path: str | Path, *, context: Any, role: str) -> dict[str, np.ndarray]:
    expected = Path(context.cache_paths[role]).resolve()
    if Path(path).resolve() != expected:
        raise ValueError("B1 cache path does not match completed context metadata")
    arrays = load_v2_feature_cache(
        expected, context.protocol, role=role,
        preprocessing_hash=context.transform_hash,
        feature_versions=context.feature_versions,
        allowed_root=context.allowed_root,
    )
    sidecar = json.loads(expected.with_suffix(".provenance.json").read_text(encoding="utf-8"))
    if sidecar.get("resolved_config_hash") != context.metadata.get("resolved_config_hash"):
        raise ValueError("B1 cache resolved configuration hash mismatch")
    validate_b1_context_arrays(arrays, context.protocol, role=role)
    return arrays


def prepare_context(args: argparse.Namespace, *, allowed_root: str | Path | None = None) -> Path:
    base = Path(allowed_root).resolve() if allowed_root is not None else Path(__file__).resolve().parent
    if not _RUN_NAME.fullmatch(args.run_name):
        raise ValueError("run name must contain only letters, digits, dot, underscore, or hyphen")
    output = require_generated_path(base / "generated" / args.run_name, allowed_root=base)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"B1 output already exists and will not be overwritten: {output}")

    artifact_root = Path(args.artifact_root).expanduser().resolve()
    source_manifest = artifact_root / "cache" / "trcg_manifest.csv"
    source_marker = artifact_root / "p1r_run.json"
    source = load_v2_source_manifest(artifact_root)
    protocol = make_v2_split(
        source, seed=args.seed, split_seed=args.split_seed,
        outer_folds=args.outer_folds, outer_fold=args.outer_fold,
        monitor_folds=args.monitor_folds, monitor_fold=args.monitor_fold,
    )
    output.mkdir(parents=True, exist_ok=True)
    save_v2_split(protocol, output, allowed_root=base)

    preprocessor = fit_v2_ehr_preprocessor(protocol)
    preprocessor_hash = validate_v2_preprocessor(preprocessor, protocol=protocol)

    raw_clinical: dict[str, RawClinicalChange] = {}
    raw_quality: dict[str, QualityProxies] = {}
    for row in protocol.manifest.itertuples(index=False):
        episode = pd.read_csv(row.ehr_path)
        raw_clinical[str(row.stay_id)] = extract_raw_clinical_change(episode, cxr_hour=float(row.cxr_hour))
        raw_quality[str(row.stay_id)] = compute_quality_proxies(row.cxr_path)
    fit_stays = protocol.manifest.loc[protocol.manifest.role.eq("fit"), "stay_id"].astype(str)
    clinical_scaler = fit_clinical_change_scaler(
        [raw_clinical[stay] for stay in fit_stays], preprocessor["numeric_stats"],
    )
    quality_records = [raw_quality[str(stay)] for stay in protocol.manifest.stay_id]
    quality_normalizer = fit_quality_normalizer(quality_records, protocol.manifest.role.astype(str).tolist())

    transform_root = output / "transforms"
    transform_paths = {
        "ehr_preprocessor": transform_root / "ehr_preprocessor.json",
        "clinical_change_scaler": transform_root / "clinical_change_scaler.json",
        "quality_normalizer": transform_root / "quality_normalizer.json",
    }
    _atomic_json(preprocessor, transform_paths["ehr_preprocessor"])
    _atomic_json(clinical_scaler, transform_paths["clinical_change_scaler"])
    _atomic_json(quality_normalizer, transform_paths["quality_normalizer"])
    transform_hashes = {
        "ehr_preprocessing_hash": preprocessor_hash,
        "clinical_change_scaler_hash": clinical_scaler["scaler_hash"],
        "quality_normalizer_hash": quality_normalizer["normalizer_hash"],
    }
    context_transform_hash = canonical_hash({
        "protocol_version": PROTOCOL_VERSION,
        "split_fingerprint": protocol.fingerprint,
        **transform_hashes,
    })
    source_hashes = {
        "corrected_manifest_sha256": file_sha256(source_manifest),
        "p1r_marker_sha256": file_sha256(source_marker),
    }
    resolved_config = {
        "orchestrator_version": CONTEXT_ORCHESTRATOR_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        **protocol.settings,
        "feature_versions": CONTEXT_FEATURE_VERSIONS,
        "source_hashes": source_hashes,
        "transform_hashes": transform_hashes,
        "context_transform_hash": context_transform_hash,
        "historical_validation_accessed": False,
        "historical_test_accessed": False,
    }
    resolved_config_hash = canonical_hash(resolved_config)

    cache_paths: dict[str, str] = {}
    for role in ROLES:
        frame = _role_frame(protocol, role)
        events = [build_v2_stay(row, preprocessor, protocol=protocol) for _, row in frame.iterrows()]
        clinical = [
            transform_clinical_change(raw_clinical[str(stay)], clinical_scaler)
            for stay in frame.stay_id
        ]
        role_raw_quality = [raw_quality[str(stay)] for stay in frame.stay_id]
        quality = [transform_quality_proxies(record, quality_normalizer) for record in role_raw_quality]
        arrays = _complete_arrays(frame, events, clinical, quality, role_raw_quality)
        validate_b1_context_arrays(arrays, protocol, role=role)
        cache_path = output / "context" / f"{role}_context.npz"
        save_v2_feature_cache(
            cache_path, arrays, protocol, role=role,
            preprocessing_hash=context_transform_hash,
            feature_versions=CONTEXT_FEATURE_VERSIONS,
            resolved_config=resolved_config,
            allowed_root=base,
        )
        cache_paths[role] = cache_path.relative_to(output).as_posix()

    completion = {
        "status": "complete",
        "orchestrator_version": CONTEXT_ORCHESTRATOR_VERSION,
        "context_cache_schema_version": CONTEXT_CACHE_SCHEMA_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "split_fingerprint": protocol.fingerprint,
        "source_hashes": source_hashes,
        "transform_hashes": transform_hashes,
        "context_transform_hash": context_transform_hash,
        "transform_file_sha256": {
            name: file_sha256(path) for name, path in transform_paths.items()
        },
        "feature_versions": CONTEXT_FEATURE_VERSIONS,
        "clinical_variable_names": list(clinical_scaler["variable_names"]),
        "quality_proxy_names": list(quality_normalizer["proxy_names"]),
        "cache_paths": cache_paths,
        "resolved_config": resolved_config,
        "resolved_config_hash": resolved_config_hash,
        "historical_validation_accessed": False,
        "historical_test_accessed": False,
        "contains_patient_bearing_files": True,
        "publication_safe": False,
        "cxr_prediction_entropy_in_context_cache": False,
    }
    _atomic_json(completion, output / "prepare_context_complete.json")
    print(f"Prepared complete V2 context: {output}", flush=True)
    return output


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare-context", allow_abbrev=False)
    prepare.add_argument("--artifact-root", required=True)
    prepare.add_argument("--run-name", required=True)
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument("--split-seed", type=int, default=12046)
    prepare.add_argument("--outer-folds", type=int, default=5)
    prepare.add_argument("--outer-fold", type=int, required=True)
    prepare.add_argument("--monitor-folds", type=int, default=4)
    prepare.add_argument("--monitor-fold", type=int, required=True)
    args = parser.parse_args(argv)
    if args.outer_folds < 2 or args.monitor_folds < 2:
        parser.error("fold counts must be at least two")
    return args


def main(argv: list[str] | None = None, *, allowed_root: str | Path | None = None) -> None:
    args = parse_arguments(argv)
    if args.command == "prepare-context":
        prepare_context(args, allowed_root=allowed_root)


if __name__ == "__main__":
    main()
