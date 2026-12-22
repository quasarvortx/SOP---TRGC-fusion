"""Optimized, resumable P11D V3 tensor audit (CPU, aggregate-only)."""

from __future__ import annotations

from collections import Counter
from contextlib import closing
import hashlib
import io
import importlib.util
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any, Mapping
import zlib

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tensor_core_v3 import (  # noqa: E402
    ARRAY_FIELDS, ComparisonAccumulator, atomic_checkpoint, canonical_hash,
    assert_aggregate_safe, compare_events, effective_transform, fast_build_stay, fit_only_manifest, recompute_anchor_validity,
    validate_checkpoint,
)


class AuditFailure(RuntimeError):
    pass


def fail(category: str) -> None:
    raise AuditFailure(category)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def atomic_json(path: str | Path, payload: Any) -> None:
    target = Path(path); partial = target.with_name(f"{target.name}.{os.getpid()}.partial")
    encoded = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with partial.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(encoded); handle.flush(); os.fsync(handle.fileno())
    os.replace(partial, target)


def unpack_frame(blob: bytes) -> pd.DataFrame:
    special = {"none": None, "NA": pd.NA, "NaT": pd.NaT, "nan": float("nan"), "+inf": float("inf"), "-inf": float("-inf")}
    try:
        columns = json.loads(zlib.decompress(blob))
        return pd.DataFrame({name: pd.Series([special[value["special"]] if isinstance(value, dict) else value for value in values], dtype=dtype) for name, dtype, values in columns})
    except BaseException:
        fail("EPISODE_PAYLOAD_INVALID")


def unpack_tensor(blob: bytes) -> dict[str, np.ndarray]:
    try:
        with np.load(io.BytesIO(blob), allow_pickle=False) as archive:
            if set(archive.files) != set(ARRAY_FIELDS):
                fail("TENSOR_PAYLOAD_INVALID")
            return {name: archive[name].copy() for name in ARRAY_FIELDS}
    except AuditFailure:
        raise
    except BaseException:
        fail("TENSOR_PAYLOAD_INVALID")


def quality(event: Mapping[str, np.ndarray]) -> np.ndarray:
    """Exact formula independently parity-checked against p4.v2_pipeline in the smoke benchmark."""
    mask = np.asarray(event["mask"], dtype=np.float32); times = np.asarray(event["times"], dtype=np.float32)
    if mask.ndim != 2 or times.ndim != 1 or len(mask) != len(times) or not len(times):
        fail("TENSOR_PAYLOAD_INVALID")
    observed = mask.max(axis=0).astype(bool)
    last_ages = [48.0 - values[-1] if len(values) else 48.0 for values in (times[mask[:, index] > 0.5] for index in range(mask.shape[1]))]
    gaps = np.diff(np.r_[0.0, times, 48.0])
    return np.asarray([np.log1p(int(mask.sum())) / np.log1p(1500), 1.0 - observed.mean(), np.median(last_ages) / 48.0, gaps.max() / 48.0, mask.mean()], dtype=np.float32)


def open_ro(path: str | Path) -> sqlite3.Connection:
    connection = sqlite3.connect(Path(path).resolve(strict=True).as_uri() + "?mode=ro&immutable=1", uri=True)
    connection.execute("PRAGMA query_only=ON")
    return connection


def load_module(path: str | Path, name: str) -> Any:
    definition = importlib.util.spec_from_file_location(name, path)
    if definition is None or definition.loader is None:
        fail("SOURCE_IMPORT_FAILED")
    module = importlib.util.module_from_spec(definition); definition.loader.exec_module(module)
    return module


def same_number(left: Any, right: Any) -> bool:
    if left is None or right is None:
        return left is right
    try:
        if math.isnan(float(left)) and math.isnan(float(right)):
            return True
    except (TypeError, ValueError):
        pass
    return float(left) == float(right)


def apply_delta(frame: pd.DataFrame, changes: list[tuple[int, Any, Any]]) -> pd.DataFrame:
    candidate = frame.copy(deep=True)
    for index, legacy, value in changes:
        if not 0 <= index < len(candidate) or not same_number(candidate.iloc[index]["Temperature"], legacy):
            fail("DELTA_LEGACY_VALUE_MISMATCH")
        candidate.at[candidate.index[index], "Temperature"] = np.nan if value is None else value
    return candidate


class BoundInputs:
    def __init__(self) -> None:
        self.bindings: dict[str, tuple[int, int, str]] = {}

    def check(self, binding: Mapping[str, str]) -> Path:
        path = Path(binding["path"]).resolve(strict=True)
        stat = path.stat(); key = str(path)
        if key not in self.bindings:
            digest = sha256_file(path)
            if digest != binding["sha256"]:
                fail("SOURCE_HASH_MISMATCH")
            self.bindings[key] = (stat.st_size, stat.st_mtime_ns, digest)
        elif self.bindings[key][:2] != (stat.st_size, stat.st_mtime_ns):
            fail("SOURCE_CHANGED_DURING_RUN")
        return path

    def seal(self) -> None:
        for text, (size, mtime, digest) in self.bindings.items():
            path = Path(text); stat = path.stat()
            if (stat.st_size, stat.st_mtime_ns) != (size, mtime) or sha256_file(path) != digest:
                fail("SOURCE_CHANGED_DURING_RUN")


def ordered_role_identity(frame: pd.DataFrame) -> list[dict[str, str]]:
    columns = ["stay_id", "subject_id", "label", "role", "cxr_path"]
    if not set(columns).issubset(frame.columns) or frame["stay_id"].astype(str).duplicated().any():
        fail("MANIFEST_INVALID")
    return frame[columns].astype(str).to_dict("records")


def _read_delta(spec: Mapping[str, Any], bound: BoundInputs) -> tuple[list[tuple[Any, ...]], dict[tuple[str, str, str], list[tuple[int, Any, Any]]]]:
    path = bound.check(spec["inputs"]["temperature_delta"]); index: dict[tuple[str, str, str], list[tuple[int, Any, Any]]] = {}
    with closing(open_ro(path)) as connection:
        meta = dict(connection.execute("SELECT k,v FROM meta"))
        rows = connection.execute("SELECT scope,stay_id,view,episode_sha,row_index,legacy,candidate FROM changes ORDER BY scope,stay_id,view,row_index").fetchall()
    expected = spec["delta_accounting"]
    removals = sum(row[6] is None for row in rows)
    if meta.get("status") != "COMPLETE" or meta.get("prior") != expected["prior"] or len(rows) != expected["records"] or removals != expected["removal_records"]:
        fail("DELTA_ACCOUNTING_INVALID")
    for scope, stay, view, _digest, row_index, legacy, candidate in rows:
        index.setdefault((str(scope), str(stay), str(view)), []).append((int(row_index), legacy, candidate))
    return rows, index


def _authenticate_v2_delta_checkpoint(config: Mapping[str, Any], spec: Mapping[str, Any]) -> dict[str, Any]:
    path = Path(config["v2_delta_checkpoint"]); envelope = read_json(path)
    payload = envelope.get("payload", {})
    expected_binding = canonical_hash({"spec_sha256": sha256_file(config["v2_spec"]), "adapter_sha256": spec["adapter"]["sha256"]})
    if envelope.get("execution_binding_sha256") != expected_binding or envelope.get("payload_sha256") != canonical_hash(payload):
        fail("V2_DELTA_CHECKPOINT_INVALID")
    expected = spec["delta_accounting"]
    if not payload.get("complete") or any(payload.get(key) != expected[key] for key in ("records", "precision_records", "removal_records")):
        fail("V2_DELTA_CHECKPOINT_INVALID")
    return {"validated_not_copied": True, "checkpoint_sha256": sha256_file(path), "records": payload["records"], "precision_records": payload["precision_records"], "removal_records": payload["removal_records"]}


def _semantic_preflight(spec: Mapping[str, Any], p4: Mapping[str, Any], bound: BoundInputs) -> tuple[dict[int, pd.DataFrame], dict[int, dict[str, Any]], list[dict[str, Any]]]:
    expected = {(int(run["fold"]), int(run["seed"])): run for run in p4["runs"]}
    manifests: dict[int, pd.DataFrame] = {}; fits: dict[int, dict[str, Any]] = {}; groups = []
    for fold in (2, 3, 4):
        seed_records = []
        for seed in (42, 43, 44):
            name = f"fold{fold}_seed{seed}"
            fit_path = bound.check(spec["inputs"]["preprocessors"][name]); manifest_path = bound.check(spec["inputs"]["manifests"][name])
            fit = read_json(fit_path); manifest = pd.read_csv(manifest_path, dtype={"stay_id": str, "subject_id": str})
            effective_hash = canonical_hash(effective_transform(fit)); role_hash = canonical_hash(ordered_role_identity(manifest)); record = expected[(fold, seed)]
            if effective_hash != record["effective_transform_sha256"] or role_hash != record["ordered_role_identity_sha256"]:
                fail("SEMANTIC_SHARING_BINDING_MISMATCH")
            seed_records.append((effective_transform(fit), ordered_role_identity(manifest), spec["inputs"]["tensor_stores"][f"fold{fold}"]["sha256"]))
            if seed == 42:
                fits[fold] = fit; manifests[fold] = manifest
        if not all(item == seed_records[0] for item in seed_records[1:]):
            fail("SEMANTIC_SHARING_NOT_EXACT")
        groups.append({"fold": fold, "seeds": [42, 43, 44], "logical_seed_contexts": 24, "physical_seed_contexts": 8, "effective_transform_sha256": expected[(fold, 42)]["effective_transform_sha256"], "ordered_role_identity_sha256": expected[(fold, 42)]["ordered_role_identity_sha256"], "tensor_database_sha256": seed_records[0][2]})
    return manifests, fits, groups


def _episode_record(connection: sqlite3.Connection, stay: str, view: str) -> tuple[pd.DataFrame, str]:
    column, digest_column = ("ehr48", "ehr48_sha") if view == "FINAL" else ("ehrcxr", "ehrcxr_sha")
    record = connection.execute(f"SELECT {column},{digest_column} FROM episodes WHERE stay_id=?", (stay,)).fetchone()
    if record is None or record[0] is None or hashlib.sha256(record[0]).hexdigest() != record[1]:
        fail("EPISODE_HASH_MISMATCH")
    return unpack_frame(record[0]), record[1]


def _tensor_record(connection: sqlite3.Connection, stay: str, role: str, view: str) -> tuple[dict[str, np.ndarray] | None, int, float]:
    column, digest_column = ("ehr48", "ehr48_sha") if view == "FINAL" else ("ehrcxr", "ehrcxr_sha")
    row = connection.execute(f"SELECT role,cxr_elapsed_num,cxr_elapsed_den,anchor_valid,{column},{digest_column} FROM tensors WHERE stay_id=?", (stay,)).fetchone()
    if row is None or row[0] != role:
        fail("TENSOR_CONTEXT_MISMATCH")
    elapsed = float(row[1]) / float(row[2]); valid = 1 if view == "FINAL" else int(row[3]); blob, digest = row[4], row[5]
    if not valid:
        if blob is not None or digest is not None:
            fail("INVALID_ANCHOR_HAS_TENSOR")
        return None, 0, elapsed
    if blob is None or hashlib.sha256(blob).hexdigest() != digest:
        fail("TENSOR_HASH_MISMATCH")
    return unpack_tensor(blob), 1, elapsed


def _dimension(fold: int, seed: int, role: str, view: str, population: str) -> dict[str, Any]:
    return {"fold": fold, "seed": seed, "role": role, "view": view, "population": population}


def _empty_current() -> dict[str, Any]:
    return {"counts": {name: 0 for name in ("samples_total", "samples_changed", "elements_compared", "values_changed", "masks_changed", "elapsed_time_changed", "sequence_structure_changed", "ehr_quality_features_changed", "shape_changed", "dtype_changed")}, "max_abs_diff": {"values": None, "elapsed_time": None, "ehr_quality_features": None}, "anchor_validity_changed": 0, "invalid_anchors_audited": 0, "unchanged_reused": 0}


def _changed_paths(left: Any, right: Any, prefix: str = "") -> list[str]:
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        paths: list[str] = []
        for key in sorted(set(left) | set(right)):
            child = f"{prefix}.{key}" if prefix else str(key)
            if key not in left or key not in right: paths.append(child)
            else: paths.extend(_changed_paths(left[key], right[key], child))
        return paths
    return [] if canonical_hash(left) == canonical_hash(right) else [prefix]


def _phase_totals(contexts: list[Mapping[str, Any]]) -> dict[str, Any]:
    counts = Counter(); maxima = {"values": None, "elapsed_time": None, "ehr_quality_features": None}
    anchors = invalid = reused = 0
    for item in contexts:
        counts.update(item["counts"]); anchors += int(item["anchor_validity_changed"]); invalid += int(item["invalid_anchors_audited"]); reused += int(item["unchanged_reused"])
        for key, value in item["max_abs_diff"].items():
            if value is not None: maxima[key] = value if maxima[key] is None else max(maxima[key], value)
    return {"counts": dict(counts), "max_abs_diff": maxima, "anchor_validity_changed": anchors, "invalid_anchors_audited": invalid, "unchanged_reused": reused}


def _merge(current: dict[str, Any], result: Mapping[str, Any]) -> None:
    for key, value in result["counts"].items(): current["counts"][key] += int(value)
    for key, value in result["max_abs_diff"].items():
        if value is not None: current["max_abs_diff"][key] = value if current["max_abs_diff"][key] is None else max(current["max_abs_diff"][key], value)


def _phase_contexts(spec: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [context for context in spec["contexts"] if int(context["seed"]) == 42]


def _refit(fold: int, manifest: pd.DataFrame, source: Any, episode_path: Path, delta: Mapping[tuple[str, str, str], list[tuple[int, Any, Any]]]) -> dict[str, Any]:
    selected = manifest.loc[manifest.role.eq("fit")].reset_index(drop=True); frames: dict[str, pd.DataFrame] = {}
    with closing(open_ro(episode_path)) as connection:
        for row in selected.itertuples(index=False):
            stay = str(row.stay_id); base, _ = _episode_record(connection, stay, "FINAL")
            frames[stay] = apply_delta(base, delta.get(("development_training_population", stay, "final"), []))
    calls = Counter()
    def loader(key: Any) -> pd.DataFrame:
        stay = str(key)
        if stay not in frames: fail("NON_FIT_EPISODE_REQUESTED")
        calls[stay] += 1; return frames[stay]
    fit_manifest = fit_only_manifest(manifest)
    result = source.fit_preprocessor(fit_manifest, episode_loader=loader)
    if calls != Counter({key: 1 for key in frames}): fail("FIT_SCOPE_OR_MULTIPLICITY_MISMATCH")
    return result


def _run_phase(
    *, phase: str, spec: Mapping[str, Any], binding: str, source: Any,
    manifests: Mapping[int, pd.DataFrame], historical_fits: Mapping[int, dict[str, Any]],
    refits: Mapping[int, dict[str, Any]], delta: Mapping[tuple[str, str, str], list[tuple[int, Any, Any]]],
    paths: Mapping[str, Path], checkpoint: Path, batch_size: int, progress_seconds: int,
) -> dict[str, Any]:
    contexts = _phase_contexts(spec); state = {"completed_contexts": [], "context_index": 0, "next_index": 0, "completed_batches": [], "current": _empty_current()}
    if checkpoint.exists(): state = validate_checkpoint(checkpoint, binding)
    last_progress = time.monotonic(); phase_start = time.perf_counter()
    for context_index in range(int(state["context_index"]), len(contexts)):
        context = contexts[context_index]; fold = int(context["fold"]); role = context["role"]; view = context["view"]
        selected = manifests[fold].loc[manifests[fold].role.eq(role)].reset_index(drop=True)
        current = state["current"] if context_index == int(state["context_index"]) else _empty_current()
        fit = historical_fits[fold] if phase != "candidate_refit" else refits[fold]
        with closing(open_ro(paths["episode"])) as episodes, closing(open_ro(paths[f"tensor{fold}"])) as tensors:
            start = int(state["next_index"]) if context_index == int(state["context_index"]) else 0
            for batch_start in range(start, len(selected), batch_size):
                batch = selected.iloc[batch_start:batch_start + batch_size]
                for row in batch.itertuples(index=False):
                    stay = str(row.stay_id); frame, _ = _episode_record(episodes, stay, view)
                    reference, stored_valid, elapsed = _tensor_record(tensors, stay, role, view)
                    baseline_valid = recompute_anchor_validity(frame, source)
                    if view == "FINAL" and not baseline_valid: fail("INVALID_FINAL_EPISODE")
                    if view == "CXR" and int(baseline_valid) != stored_valid: fail("STORED_ANCHOR_VALIDITY_MISMATCH")
                    changes = delta.get((context["delta_scope"], stay, context["delta_view"]), [])
                    transform_changed = canonical_hash(effective_transform(fit)) != canonical_hash(effective_transform(historical_fits[fold]))
                    if phase != "legacy_parity" and not changes and not transform_changed:
                        current["unchanged_reused"] += 1; current["counts"]["samples_total"] += 1
                        if not stored_valid: current["invalid_anchors_audited"] += 1
                        continue
                    candidate_frame = frame if phase == "legacy_parity" else apply_delta(frame, changes)
                    candidate_valid = recompute_anchor_validity(candidate_frame, source)
                    if view == "CXR" and candidate_valid != bool(stored_valid):
                        current["anchor_validity_changed"] += 1; current["counts"]["samples_total"] += 1; current["counts"]["samples_changed"] += 1; current["counts"]["shape_changed"] += 1
                        if not candidate_valid: current["invalid_anchors_audited"] += 1
                        continue
                    if not candidate_valid:
                        current["invalid_anchors_audited"] += 1; current["counts"]["samples_total"] += 1
                        continue
                    candidate = fast_build_stay(candidate_frame, fit, source)
                    if reference is None: fail("VALID_ANCHOR_TENSOR_MISSING")
                    result = compare_events(reference, candidate, quality_fn=quality); _merge(current, result)
                    if phase == "legacy_parity" and result["counts"]["samples_changed"]: fail("LEGACY_PARITY_FAILED")
                next_index = min(batch_start + batch_size, len(selected))
                batch_number = batch_start // batch_size
                if batch_number in state.get("completed_batches", []): fail("CHECKPOINT_DUPLICATE_BATCH")
                completed_batches = [*state.get("completed_batches", []), batch_number]
                state = {"completed_contexts": state["completed_contexts"], "context_index": context_index, "next_index": next_index, "completed_batches": completed_batches, "current": current}
                atomic_checkpoint(checkpoint, binding, state, replace=checkpoint.exists())
                if time.monotonic() - last_progress >= progress_seconds:
                    done = sum(item["physical_samples"] for item in state["completed_contexts"]) + next_index
                    print(f"P11D_V3_PROGRESS phase={phase} physical_samples={done} contexts_complete={len(state['completed_contexts'])}/{len(contexts)}", flush=True); last_progress = time.monotonic()
        record = {"physical_dimension": _dimension(fold, 42, role, view, context["population"]), "physical_samples": len(selected), **current}
        state["completed_contexts"].append(record)
        state = {"completed_contexts": state["completed_contexts"], "context_index": context_index + 1, "next_index": 0, "completed_batches": [], "current": _empty_current()}
        atomic_checkpoint(checkpoint, binding, state, replace=True)
    physical = state["completed_contexts"]; logical = []
    for item in physical:
        for seed in (42, 43, 44):
            copy = json.loads(json.dumps(item, allow_nan=False)); copy["dimension"] = {**copy.pop("physical_dimension"), "seed": seed}; copy["shared_physical_seed"] = 42; logical.append(copy)
    return {"phase": phase, "physical_contexts": len(physical), "logical_contexts": len(logical), "physical_elapsed_seconds": time.perf_counter() - phase_start, "physical_totals": _phase_totals(physical), "logical_totals": _phase_totals(logical), "contexts": logical}


class Singleton:
    def __init__(self, path: Path, recover: bool): self.path, self.recover = path, recover
    def __enter__(self):
        if self.path.exists():
            if not self.recover: fail("SINGLETON_LOCK_EXISTS")
            try: os.kill(int(read_json(self.path)["pid"]), 0)
            except (ProcessLookupError, OSError, ValueError, KeyError): self.path.unlink()
            else: fail("SINGLETON_LOCK_ACTIVE")
        atomic_json(self.path, {"pid": os.getpid(), "started_unix": int(time.time())}); return self
    def __exit__(self, *_): self.path.unlink(missing_ok=True)


def execute(config_path: Path, *, recover_stale_lock: bool = False) -> dict[str, Any]:
    config = read_json(config_path); binding = canonical_hash(config); private = Path(config["private_work_dir"]); private.mkdir(parents=True, exist_ok=True)
    with Singleton(private / "run.lock", recover_stale_lock):
        bound = BoundInputs()
        for source_binding in config["source_bindings"]:
            if sha256_file(source_binding["path"]) != source_binding["sha256"]:
                fail("V3_SOURCE_BINDING_CHANGED")
        if sha256_file(config["v2_spec"]) != config["v2_spec_sha256"]: fail("V2_SPEC_CHANGED")
        spec = read_json(config["v2_spec"]); p4 = read_json(config["p4_result"])
        if sha256_file(config["p4_result"]) != config["p4_result_sha256"]: fail("P4_RESULT_CHANGED")
        benchmark = read_json(config["benchmark_result"])
        if sha256_file(config["benchmark_result"]) != config["benchmark_result_sha256"] or not benchmark.get("all_exact"):
            fail("BOUNDED_BENCHMARK_GATE_FAILED")
        if not config.get("authentic_smoke_result") or sha256_file(config["authentic_smoke_result"]) != config.get("authentic_smoke_result_sha256") or not read_json(config["authentic_smoke_result"]).get("all_exact"):
            fail("AUTHENTIC_SMOKE_GATE_FAILED")
        for group in ("episode_stores", "tensor_stores", "preprocessors", "manifests"):
            for item in spec["inputs"][group].values(): bound.check(item)
        bound.check(spec["inputs"]["temperature_delta"]); source_path = bound.check(spec["inputs"]["ehr_source"])
        source = load_module(source_path, "p11d_v3_ehr_source")
        manifests, fits, groups = _semantic_preflight(spec, p4, bound)
        delta_evidence = _authenticate_v2_delta_checkpoint(config, spec); delta_rows, delta = _read_delta(spec, bound)
        paths = {"episode": bound.check(spec["inputs"]["episode_stores"]["development_training_population"]), **{f"tensor{fold}": bound.check(spec["inputs"]["tensor_stores"][f"fold{fold}"]) for fold in (2, 3, 4)}}
        checkpoints = private / "checkpoints"; checkpoints.mkdir(exist_ok=True)
        legacy = _run_phase(phase="legacy_parity", spec=spec, binding=canonical_hash({"run": binding, "phase": "legacy_parity"}), source=source, manifests=manifests, historical_fits=fits, refits={}, delta=delta, paths=paths, checkpoint=checkpoints / "02_legacy_parity.json", batch_size=config["batch_size"], progress_seconds=config["progress_seconds"])
        refits: dict[int, dict[str, Any]] = {}
        for fold in (2, 3, 4): refits[fold] = _refit(fold, manifests[fold], source, paths["episode"], delta)
        refit_changes = {str(fold): _changed_paths(effective_transform(fits[fold]), effective_transform(refits[fold])) for fold in (2, 3, 4)}
        frozen = _run_phase(phase="candidate_frozen", spec=spec, binding=canonical_hash({"run": binding, "phase": "candidate_frozen"}), source=source, manifests=manifests, historical_fits=fits, refits=refits, delta=delta, paths=paths, checkpoint=checkpoints / "03_candidate_frozen.json", batch_size=config["batch_size"], progress_seconds=config["progress_seconds"])
        refit = _run_phase(phase="candidate_refit", spec=spec, binding=canonical_hash({"run": binding, "phase": "candidate_refit"}), source=source, manifests=manifests, historical_fits=fits, refits=refits, delta=delta, paths=paths, checkpoint=checkpoints / "04_candidate_refit.json", batch_size=config["batch_size"], progress_seconds=config["progress_seconds"])
        bound.seal()
        precision_survives = sum(row[6] is not None and np.float32(float(row[5])) != np.float32(float(row[6])) for row in delta_rows)
        delta_dimensions = Counter(f"{row[0]}|{row[2]}|{'removal' if row[6] is None else 'precision'}" for row in delta_rows)
        result = {"artifact_type": "TRCG_P11D_TENSOR_IMPACT_AGGREGATE_V3", "status": "COMPLETED", "execution_binding_sha256": binding, "logical_contexts": 72, "physical_contexts": 24, "semantic_sharing_groups": groups, "delta_authentication": delta_evidence, "delta_effects": {"records": len(delta_rows), "precision_records": sum(row[6] is not None for row in delta_rows), "removal_records": sum(row[6] is None for row in delta_rows), "precision_differences_surviving_float32": precision_survives, "aggregate_dimensions": dict(sorted(delta_dimensions.items()))}, "refit_effective_transform_changed_paths": refit_changes, "legacy_parity": legacy, "candidate_frozen": frozen, "candidate_refit": refit, "bounded_benchmark_sha256": config["benchmark_result_sha256"], "authentic_smoke_sha256": config["authentic_smoke_result_sha256"], "aggregate_only": True, "no_raw_scan_image_decode_gpu_model_deserialization_inference_training_calibration_or_evaluation": True}
        assert_aggregate_safe(result)
        atomic_json(config["output_path"], result)
        return result
