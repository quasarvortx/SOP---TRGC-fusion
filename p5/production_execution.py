"""Approved-only P5 Phase 2B upstream, model, calibration, and verification stages."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from scipy.special import expit
from torch.utils.data import DataLoader

from p3.clean_pipeline import AlignmentProjectors, verified_imagenet_resnet34
from p3.datasets import EpochRandomSampler
from p4.context_pipeline import CONTEXT_FEATURE_VERSIONS
from p4.factorial_pipeline import binary_pos_weight, is_better
from p4.training_interfaces import PreparedV2Context
from p4.v2_artifacts import load_completed_checkpoint, read_completed_checkpoint, stage_paths
from p4.v2_pipeline import (
    B1EHRDataset, B1ImageDataset, B1PairedDataset, B1_RELIABILITY_FIELDS,
    b1_ehr_collate, b1_paired_collate, extract_representation_arrays,
    run_supervised_encoder_training, run_temporal_alignment, save_representation_cache,
)
from p5.calibration import fit_or_resume_calibrator, fit_positive_slope_platt
from p5.hashing import canonical_hash, file_sha256
from p5.modeling import build_primary_model, loss_mode
from p5.production_artifacts import (
    CompletionContract, load_prediction_artifact, verify_stage_completion,
    write_prediction_artifact, write_stage_completion,
)
from p5.production_context import ProductionContext, _p4_preprocessing_protocol
from p5.production_runtime import AuthorizedRuntime, load_role_arrays, locked_stage_settings, require_context
from p5.splitting import GENERATED_ROOT
from p5.training import (
    RoleTensorDataset, TrainingContract, _save_best_training_checkpoint,
    evaluate_monitor, restore_training_checkpoint, save_training_checkpoint,
    train_accumulation_epoch, validate_training_contract, verify_training_completion,
    write_training_completion,
)
from src.models.trcg_encoders import CXRMortality, EHRMortality


def _device(name: str) -> torch.device:
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return device


def _completion_contract(
    runtime: AuthorizedRuntime,
    context: ProductionContext,
    *,
    stage: str,
    role: str = "none",
    model: str = "none",
) -> CompletionContract:
    binding = runtime.preflight.protocol_source_binding()
    return CompletionContract(
        protocol_seal_sha256=runtime.manifest["seal_sha256"],
        ledger_sha256=runtime.ledger_sha256,
        split_fingerprint=context.split_fingerprint,
        configuration_sha256=runtime.manifest["hashes"]["configuration_sha256"],
        source_manifest_sha256=binding["corrected_training_manifest_sha256"],
        ordered_source_rows_sha256=binding["ordered_training_rows_sha256"],
        outer_assignment_sha256=binding["full_outer_assignment_sha256"],
        outer_fold=runtime.outer_fold,
        seed=runtime.seed,
        stage=stage,
        role=role,
        model=model,
    )


def _verify_upstream_wrapper(
    runtime: AuthorizedRuntime,
    context: ProductionContext,
    compat: PreparedV2Context,
    component: str,
) -> None:
    paths = stage_paths(compat, component)
    verify_stage_completion(
        paths.root / "p5.complete.json",
        payload_paths={"best_checkpoint": paths.best, "p4_completion": paths.complete},
        expected_contract=_completion_contract(runtime, context, stage=component),
    )


def _compat_context(context: ProductionContext) -> PreparedV2Context:
    import pandas as pd

    context_root = context.root.expanduser().resolve()
    generated_root = GENERATED_ROOT.resolve()
    if context_root == generated_root or not context_root.is_relative_to(generated_root):
        raise ValueError("P5/P4 compatibility root must remain below p5/generated")
    manifest = pd.read_csv(
        context.role_manifest_path, dtype={"stay_id": str, "subject_id": str},
    )
    class Split:
        pass
    p5_split = Split()
    p5_split.manifest = manifest
    p5_split.fingerprint = context.split_fingerprint
    p5_split.subjects = lambda role: sorted(set(
        manifest.loc[manifest.role.eq(role), "subject_id"].astype(str)
    ))
    protocol = _p4_preprocessing_protocol(p5_split)  # type: ignore[arg-type]
    if protocol.fingerprint != context.p4_compatibility_fingerprint:
        raise ValueError("P5/P4 compatibility fingerprint mismatch")
    metadata = {
        "resolved_config_hash": canonical_hash({
            "protocol_seal_sha256": context.metadata["protocol_seal_sha256"],
            "split_fingerprint": context.split_fingerprint,
            "preprocessing_hash": context.preprocessing_hash,
        }),
        "source_hashes": dict(context.metadata["source_binding"]),
    }
    return PreparedV2Context(
        root=context_root,
        # P4's guard appends ``generated`` to this base.  Its base must
        # therefore be p5/, not a fold/run ancestor of the context.
        allowed_root=generated_root.parent,
        protocol=protocol,
        metadata=metadata,
        cache_paths={
            "fit": context.cache_paths["fit"],
            "monitor": context.cache_paths["monitor"],
            "development": context.cache_paths["calibration"],
        },
        transform_hash=context.preprocessing_hash,
        feature_versions={"p5_context": context.metadata["context_version"]},
        clinical_variable_names=(),
        quality_proxy_names=(),
    )


def _load_preprocessor(context: ProductionContext) -> dict[str, Any]:
    path = context.root / "transforms" / "ehr_preprocessor.json"
    return json.loads(path.read_text(encoding="utf-8"))


def run_upstream(
    runtime: AuthorizedRuntime,
    *,
    component: str,
    device_name: str,
    resume: bool,
    imagenet_checkpoint: str | None = None,
) -> dict[str, Any]:
    context = require_context(runtime)
    compat = _compat_context(context)
    device = _device(device_name)
    settings = locked_stage_settings(runtime.manifest, component)
    paths = stage_paths(compat, component)
    wrapper = paths.root / "p5.complete.json"
    contract = _completion_contract(runtime, context, stage=component)
    if wrapper.is_file():
        if not resume:
            raise FileExistsError(f"completed P5 upstream stage is immutable: {wrapper}")
        verify_stage_completion(
            wrapper, payload_paths={"best_checkpoint": paths.best, "p4_completion": paths.complete},
            expected_contract=contract,
        )
        return {"status": "complete", "component": component, "resumed_completed_stage": True}
    if component == "temporal_alignment":
        _verify_upstream_wrapper(runtime, context, compat, "ehr_encoder")
        _verify_upstream_wrapper(runtime, context, compat, "cxr_encoder")
        for role in ("fit", "monitor", "calibration", "outer_evaluation"):
            _load_representation(runtime, context, role)
        result = run_temporal_alignment(
            compat, device=device, seed=runtime.seed,
            epochs=int(settings["epoch_limit"]), patience=int(settings["patience"]),
            batch_size=int(settings["requested_batch_size"]),
            learning_rate=float(settings["learning_rate"]), resume=resume,
        )
    else:
        fit_arrays = load_role_arrays(context, "fit")
        monitor_arrays = load_role_arrays(context, "monitor")
        if component == "ehr_encoder":
            preprocessor = _load_preprocessor(context)
            torch.manual_seed(runtime.seed)
            model = EHRMortality(preprocessor["categorical_vocab"])
            fit_dataset, monitor_dataset = B1EHRDataset(fit_arrays), B1EHRDataset(monitor_arrays)
            collate = b1_ehr_collate
            initialization = {"kind": "random", "uses_development_labels": False, "patient_overlap": "none"}

            def forward(batch, active_model, active_device):
                ehr = {name: value.to(active_device) for name, value in batch[0].items()}
                return active_model(ehr)
        else:
            if not imagenet_checkpoint:
                raise ValueError("P5 CXR training requires a verified ImageNet checkpoint")
            verified = verified_imagenet_resnet34(imagenet_checkpoint)
            torch.manual_seed(runtime.seed)
            model = CXRMortality(imagenet_checkpoint)
            fit_dataset = B1ImageDataset(fit_arrays, augment=True)
            monitor_dataset = B1ImageDataset(monitor_arrays, augment=False)
            collate = None
            initialization = {
                "kind": "imagenet_resnet34", "uses_development_labels": False,
                "patient_overlap": "none", **verified,
            }

            def forward(batch, active_model, active_device):
                return active_model(batch[0].to(active_device))
        fit_loader = DataLoader(
            fit_dataset, batch_size=int(settings["batch_size"]),
            sampler=EpochRandomSampler(fit_dataset, seed=runtime.seed), collate_fn=collate,
            num_workers=0, pin_memory=device.type == "cuda",
        )
        monitor_loader = DataLoader(
            monitor_dataset, batch_size=int(settings["batch_size"]), shuffle=False,
            collate_fn=collate, num_workers=0, pin_memory=device.type == "cuda",
        )
        result = run_supervised_encoder_training(
            compat, component=component, model=model,
            fit_loader=fit_loader, monitor_loader=monitor_loader,
            fit_labels=np.asarray(fit_arrays["label"], dtype=np.int64),
            initialization=initialization, forward=forward, device=device,
            seed=runtime.seed, epochs=int(settings["epoch_limit"]),
            patience=int(settings["patience"]),
            accumulation_steps=int(settings["accumulation_steps"]),
            learning_rate=float(settings["learning_rate"]), resume=resume,
            use_amp=device.type == "cuda" and bool(settings["amp_on_cuda"]),
            freeze_batchnorm=bool(settings.get("freeze_batchnorm_running_statistics", False)),
        )
    write_stage_completion(
        wrapper, payload_paths={"best_checkpoint": paths.best, "p4_completion": paths.complete},
        contract=contract,
        details={"p4_compatibility_fingerprint": context.p4_compatibility_fingerprint},
    )
    return {"status": "complete", "component": component, **dict(result)}


def _with_nonconsumed_reliability_fields(arrays: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    result = {name: np.asarray(value) for name, value in arrays.items()}
    n = len(result["label"])
    vector10 = (
        "clinical_pre_values", "clinical_post_values", "clinical_pre_available",
        "clinical_post_available", "clinical_pair_mask", "clinical_signed_raw",
        "clinical_signed_standardized", "clinical_absolute_standardized",
        "quality_proxy_raw", "quality_proxy_normalized", "quality_proxy_available",
    )
    scalar = (
        "clinical_change_magnitude", "clinical_change_coverage",
        "clinical_post_observation_count", "clinical_post_variable_count",
        "clinical_change_available", "quality_proxy_low_reliability",
        "quality_proxy_any_available",
    )
    for name in vector10:
        result[name] = np.zeros((n, 10), dtype=np.float32)
    for name in scalar:
        result[name] = np.zeros(n, dtype=np.float32)
    return result


def _atomic_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, path)


def _concat_representations(parts: list[Mapping[str, np.ndarray]]) -> dict[str, np.ndarray]:
    names = set(parts[0])
    if any(set(part) != names for part in parts[1:]):
        raise ValueError("P5 representation fields differ across held-out roles")
    return {name: np.concatenate([np.asarray(part[name]) for part in parts], axis=0) for name in names}


def _heldout_in_manifest_order(
    context: ProductionContext,
    calibration: Mapping[str, np.ndarray],
    outer: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray]:
    import pandas as pd

    combined = _concat_representations([calibration, outer])
    lookup = {str(stay): index for index, stay in enumerate(combined["stay_id"].astype(str))}
    frame = pd.read_csv(context.role_manifest_path, dtype={"stay_id": str})
    expected = frame.loc[frame.role.isin(["calibration", "outer_evaluation"]), "stay_id"].astype(str)
    if set(expected) != set(lookup):
        raise ValueError("P5 held-out representation population mismatch")
    order = np.asarray([lookup[stay] for stay in expected], dtype=np.int64)
    return {name: np.asarray(value)[order] for name, value in combined.items()}


def cache_representations(
    runtime: AuthorizedRuntime,
    *,
    device_name: str,
    resume: bool,
) -> dict[str, Any]:
    context = require_context(runtime)
    compat = _compat_context(context)
    device = _device(device_name)
    completed = []
    for role in ("fit", "monitor", "calibration", "outer_evaluation"):
        path = runtime.run_root / "representations" / f"{role}.npz"
        marker = path.with_suffix(".complete.json")
        if path.is_file() and marker.is_file():
            verify_stage_completion(
                marker, payload_paths={"cache": path},
                expected_contract=_completion_contract(
                    runtime, context, stage="representations", role=role,
                ),
            )
            completed.append(role)
    if completed:
        if set(completed) != {"fit", "monitor", "calibration", "outer_evaluation"}:
            raise ValueError("P5 representation stage is partially complete")
        if not resume:
            raise FileExistsError("P5 representation stage is already complete")
        return {"status": "complete", "roles": completed, "resumed_completed_stage": True}
    preprocessor = _load_preprocessor(context)
    ehr, cxr = EHRMortality(preprocessor["categorical_vocab"]), CXRMortality(None)
    _verify_upstream_wrapper(runtime, context, compat, "ehr_encoder")
    _verify_upstream_wrapper(runtime, context, compat, "cxr_encoder")
    load_completed_checkpoint(compat, component="ehr_encoder", model=ehr, supervised=True)
    load_completed_checkpoint(compat, component="cxr_encoder", model=cxr, supervised=True)
    role_representations: dict[str, dict[str, np.ndarray]] = {}
    for role in ("fit", "monitor", "calibration", "outer_evaluation"):
        arrays = _with_nonconsumed_reliability_fields(load_role_arrays(context, role))
        loader = DataLoader(
            B1PairedDataset(arrays), batch_size=1, shuffle=False,
            collate_fn=b1_paired_collate, num_workers=0, pin_memory=device.type == "cuda",
        )
        represented = extract_representation_arrays(
            ehr_model=ehr, cxr_model=cxr, loader=loader, b1_arrays=arrays, device=device,
        )
        role_representations[role] = represented
        path = runtime.run_root / "representations" / f"{role}.npz"
        marker = path.with_suffix(".complete.json")
        contract = _completion_contract(runtime, context, stage="representations", role=role)
        if path.exists() or marker.exists():
            if not resume:
                raise FileExistsError(f"P5 representation already exists: {path}")
            verify_stage_completion(marker, payload_paths={"cache": path}, expected_contract=contract)
        else:
            _atomic_npz(path, represented)
            write_stage_completion(
                marker, payload_paths={"cache": path}, contract=contract,
                details={"reliability_placeholders_not_consumed": True},
            )

    # P4's verified alignment trainer consumes fit and monitor only. Its third
    # representation is a compatibility record and is never used for fitting or selection.
    for role, arrays in (
        ("fit", role_representations["fit"]),
        ("monitor", role_representations["monitor"]),
        ("development", role_representations["calibration"]),
    ):
        p4_path = compat.root / "b2" / "representations" / f"{role}.npz"
        if not p4_path.exists():
            save_representation_cache(compat, role=role, arrays=arrays)
    return {"status": "complete", "roles": list(role_representations)}


def _load_representation(runtime: AuthorizedRuntime, context: ProductionContext, role: str) -> dict[str, np.ndarray]:
    path = runtime.run_root / "representations" / f"{role}.npz"
    marker = path.with_suffix(".complete.json")
    verify_stage_completion(
        marker, payload_paths={"cache": path},
        expected_contract=_completion_contract(runtime, context, stage="representations", role=role),
    )
    with np.load(path, allow_pickle=False) as source:
        return {name: np.asarray(source[name]).copy() for name in source.files}


def _fusion_features(arrays: Mapping[str, np.ndarray], model_name: str) -> dict[str, np.ndarray]:
    features = {
        "ehr_at_48": arrays["ehr_at_48"], "cxr": arrays["cxr"],
        "cxr_age": arrays["cxr_age"],
    }
    if model_name in {"safe_trcg", "p4_null_w", "p4_a_w", "p5_null_u"}:
        features.update({
            "ehr_at_cxr": arrays["ehr_at_cxr"],
            "anchor_valid": arrays["anchor_valid"],
            "ehr_quality": arrays["ehr_quality"],
        })
    if model_name == "safe_trcg":
        features["cxr_entropy"] = arrays["cxr_prediction_entropy"]
    return features


def _model_dependencies(runtime: AuthorizedRuntime, context: ProductionContext) -> tuple[dict[str, Any], dict[str, str]]:
    compat = _compat_context(context)
    preprocessor = _load_preprocessor(context)
    ehr, cxr, alignment = (
        EHRMortality(preprocessor["categorical_vocab"]), CXRMortality(None), AlignmentProjectors(),
    )
    load_completed_checkpoint(compat, component="ehr_encoder", model=ehr, supervised=True)
    load_completed_checkpoint(compat, component="cxr_encoder", model=cxr, supervised=True)
    load_completed_checkpoint(compat, component="temporal_alignment", model=alignment, supervised=False)
    for component in ("ehr_encoder", "cxr_encoder", "temporal_alignment"):
        _verify_upstream_wrapper(runtime, context, compat, component)
    dependencies = {
        "ehr_model": ehr,
        "ehr_head_state": copy.deepcopy(ehr.head.state_dict()),
        "cxr_head_state": copy.deepcopy(cxr.head.state_dict()),
        "alignment_state": copy.deepcopy(alignment.state_dict()),
        "ehr_head": copy.deepcopy(ehr.head),
        "alignment": copy.deepcopy(alignment),
        "clinical_dim": 10,
        "quality_dim": 10,
    }
    hashes = {
        "ehr_encoder": file_sha256(stage_paths(compat, "ehr_encoder").best),
        "cxr_encoder": file_sha256(stage_paths(compat, "cxr_encoder").best),
        "temporal_alignment": file_sha256(stage_paths(compat, "temporal_alignment").best),
    }
    return dependencies, hashes


def _training_settings(manifest: Mapping[str, Any], model_name: str) -> dict[str, Any]:
    recipe = manifest["upstream_training"]["ehr_encoder"] if model_name == "ehr" else manifest["model_recipes"][model_name]
    return {
        "learning_rate": float(recipe["learning_rate"]),
        "weight_decay": float(recipe["weight_decay"]),
        "batch_size": int(recipe["batch_size"]),
        "accumulation_steps": int(recipe.get("accumulation_steps", 1)),
        "epoch_limit": int(recipe["epoch_limit"]),
        "patience": int(recipe["patience"]),
    }


def _training_contract(
    runtime: AuthorizedRuntime,
    context: ProductionContext,
    model_name: str,
    upstream_hashes: Mapping[str, str],
) -> TrainingContract:
    role_hashes = context.metadata["role_subject_hashes"]
    contract = TrainingContract(
        protocol_version=runtime.manifest["protocol_version"],
        protocol_seal_sha256=runtime.manifest["seal_sha256"],
        ledger_sha256=runtime.ledger_sha256,
        split_fingerprint=context.split_fingerprint,
        source_code_sha256=runtime.manifest["hashes"]["source_code_sha256"],
        configuration_sha256=runtime.manifest["hashes"]["configuration_sha256"],
        upstream_hashes=dict(upstream_hashes),
        training_settings=_training_settings(runtime.manifest, model_name),
        model_name=model_name, seed=runtime.seed, loss_mode=loss_mode(model_name),
        preprocessing_fit_subject_hash=role_hashes["fit"],
        fit_subject_hash=role_hashes["fit"], monitor_subject_hash=role_hashes["monitor"],
        historical_validation_accessed=False, historical_test_accessed=False,
        outer_evaluation_accessed=False, authorization_status="APPROVED", synthetic_test_only=False,
    )
    validate_training_contract(contract, expected_model=model_name, expected_seed=runtime.seed)
    return contract


def _run_fusion_training(
    runtime: AuthorizedRuntime,
    context: ProductionContext,
    *,
    model_name: str,
    device: torch.device,
    resume: bool,
) -> dict[str, Any]:
    dependencies, upstream_hashes = _model_dependencies(runtime, context)
    model = build_primary_model(model_name, seed=runtime.seed, dependencies=dependencies)
    fit, monitor = _load_representation(runtime, context, "fit"), _load_representation(runtime, context, "monitor")
    contract = _training_contract(runtime, context, model_name, upstream_hashes)
    fit_dataset = RoleTensorDataset(
        _fusion_features(fit, model_name), fit["label"], role="fit",
        subject_hash=contract.fit_subject_hash,
        preprocessing_fit_subject_hash=contract.fit_subject_hash,
    )
    monitor_dataset = RoleTensorDataset(
        _fusion_features(monitor, model_name), monitor["label"], role="monitor",
        subject_hash=contract.monitor_subject_hash,
        preprocessing_fit_subject_hash=contract.fit_subject_hash,
    )
    settings = contract.training_settings
    fit_loader = DataLoader(
        fit_dataset, batch_size=settings["batch_size"],
        sampler=EpochRandomSampler(fit_dataset, seed=runtime.seed), num_workers=0,
    )
    monitor_loader = DataLoader(
        monitor_dataset, batch_size=settings["batch_size"], shuffle=False, num_workers=0,
    )
    root = runtime.run_root / "models" / model_name / "training"
    last, sidecar, best, complete = root / "last.pt", root / "last.json", root / "best.pt", root / "complete.json"
    if complete.is_file():
        if not resume:
            raise FileExistsError("completed P5 model run is immutable")
        record = json.loads(complete.read_text(encoding="utf-8"))
        verify_training_completion(record, best_checkpoint_path=best, expected_contract=contract)
        return {"status": "complete", "best_epoch": int(record["best_epoch"]),
                "resumed_completed_stage": True}
    if root.exists() and any(root.iterdir()) and not resume:
        raise FileExistsError("P5 model run already contains artifacts")
    root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(runtime.seed)
    model.to(device)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=settings["learning_rate"], weight_decay=settings["weight_decay"],
    )
    state: dict[str, Any] = {
        "epoch_next": 1, "best_auprc": -1.0, "best_auroc": -1.0,
        "best_epoch": 0, "bad_epochs": 0, "history": [],
    }
    if resume:
        state = restore_training_checkpoint(
            last, sidecar, model=model, optimizer=optimizer, expected_contract=contract,
        )
    pos_weight = torch.tensor(binary_pos_weight(fit_dataset.labels), dtype=torch.float32, device=device)
    for epoch in range(int(state["epoch_next"]), settings["epoch_limit"] + 1):
        if int(state["bad_epochs"]) >= settings["patience"]:
            break
        fit_loader.sampler.set_epoch(epoch)
        train_loss = train_accumulation_epoch(
            model_name, model, fit_loader, optimizer, device=device,
            fit_pos_weight=pos_weight, accumulation_steps=settings["accumulation_steps"],
        )
        monitor_metrics = evaluate_monitor(
            model_name, model, monitor_loader, device=device, fit_pos_weight=pos_weight,
        )
        state["history"] = [*state["history"], {"epoch": epoch, "fit_loss": train_loss, **monitor_metrics}]
        if is_better(monitor_metrics, float(state["best_auprc"]), float(state["best_auroc"])):
            state.update({
                "best_auprc": float(monitor_metrics["auprc"]),
                "best_auroc": float(monitor_metrics["auroc"]),
                "best_epoch": epoch, "bad_epochs": 0,
            })
            _save_best_training_checkpoint(
                best, model=model, contract=contract, epoch=epoch, monitor_metrics=monitor_metrics,
            )
        else:
            state["bad_epochs"] = int(state["bad_epochs"]) + 1
        state["epoch_next"] = epoch + 1
        save_training_checkpoint(
            last, sidecar, model=model, optimizer=optimizer, contract=contract, training_state=state,
        )
    if int(state["best_epoch"]) < 1:
        raise RuntimeError("P5 model training produced no monitor-selected checkpoint")
    selected = torch.load(best, map_location="cpu", weights_only=False)
    record = write_training_completion(
        complete, best_checkpoint_path=best, best_epoch=int(selected["epoch"]),
        monitor_metrics=selected["monitor_metrics"], contract=contract,
    )
    verify_training_completion(record, best_checkpoint_path=best, expected_contract=contract)
    return {"status": "complete", "best_epoch": int(selected["epoch"])}


def train_primary(
    runtime: AuthorizedRuntime,
    *,
    model_name: str,
    device_name: str,
    resume: bool,
) -> dict[str, Any]:
    context = require_context(runtime)
    if model_name == "ehr":
        compat = _compat_context(context)
        paths = stage_paths(compat, "ehr_encoder")
        _verify_upstream_wrapper(runtime, context, compat, "ehr_encoder")
        read_completed_checkpoint(compat, component="ehr_encoder", supervised=True)
        root = runtime.run_root / "models" / "ehr" / "training"
        marker = root / "complete.json"
        contract = _completion_contract(runtime, context, stage="primary_model", model="ehr")
        if marker.is_file():
            if not resume:
                raise FileExistsError("completed P5 EHR alias is immutable")
            verify_stage_completion(
                marker, payload_paths={"selected_ehr_checkpoint": paths.best},
                expected_contract=contract,
            )
            return {"status": "complete", "alias_of_selected_ehr_encoder": True,
                    "resumed_completed_stage": True}
        write_stage_completion(
            marker, payload_paths={"selected_ehr_checkpoint": paths.best}, contract=contract,
            details={"alias_of_selected_p5_ehr_encoder": True},
        )
        return {"status": "complete", "alias_of_selected_ehr_encoder": True}
    return _run_fusion_training(
        runtime, context, model_name=model_name, device=_device(device_name), resume=resume,
    )


def _load_fusion_model(runtime: AuthorizedRuntime, context: ProductionContext, model_name: str):
    dependencies, upstream_hashes = _model_dependencies(runtime, context)
    if model_name == "ehr":
        compat = _compat_context(context)
        paths = stage_paths(compat, "ehr_encoder")
        verify_stage_completion(
            runtime.run_root / "models" / "ehr" / "training" / "complete.json",
            payload_paths={"selected_ehr_checkpoint": paths.best},
            expected_contract=_completion_contract(
                runtime, context, stage="primary_model", model="ehr",
            ),
        )
        return dependencies["ehr_model"], None
    model = build_primary_model(model_name, seed=runtime.seed, dependencies=dependencies)
    root = runtime.run_root / "models" / model_name / "training"
    checkpoint = root / "best.pt"
    contract = _training_contract(runtime, context, model_name, upstream_hashes)
    completion = json.loads((root / "complete.json").read_text(encoding="utf-8"))
    verify_training_completion(
        completion, best_checkpoint_path=checkpoint, expected_contract=contract,
    )
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model"], strict=True)
    return model, payload


@torch.inference_mode()
def _ehr_logits(
    context: ProductionContext,
    role: str,
    model: torch.nn.Module,
    device: torch.device,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    arrays = load_role_arrays(context, role)
    loader = DataLoader(
        B1EHRDataset(arrays), batch_size=16, shuffle=False,
        collate_fn=b1_ehr_collate, num_workers=0,
    )
    model.to(device).eval()
    output: list[np.ndarray] = []
    for ehr, _, _ in loader:
        batch = {name: value.to(device) for name, value in ehr.items()}
        output.append(model(batch).float().cpu().numpy().reshape(-1))
    return np.concatenate(output), arrays


@torch.inference_mode()
def _fusion_logits(model, arrays: Mapping[str, np.ndarray], model_name: str, device: torch.device) -> np.ndarray:
    dataset = RoleTensorDataset(
        _fusion_features(arrays, model_name), arrays["label"], role="calibration",
        subject_hash="a" * 64, preprocessing_fit_subject_hash="b" * 64,
    )
    loader = DataLoader(dataset, batch_size=128, shuffle=False)
    model.to(device).eval()
    output: list[np.ndarray] = []
    for features, _ in loader:
        batch = {name: value.to(device) for name, value in features.items()}
        output.append(model(batch)["logits"].float().cpu().numpy().reshape(-1))
    return np.concatenate(output)


def fit_calibrator_and_predict(
    runtime: AuthorizedRuntime,
    *,
    model_name: str,
    resume: bool,
) -> dict[str, Any]:
    context = require_context(runtime)
    calibration = _load_representation(runtime, context, "calibration")
    prediction = runtime.run_root / "models" / model_name / "predictions" / "outer_evaluation.npz"
    marker = prediction.with_suffix(".complete.json")
    prediction_contract = _completion_contract(
        runtime, context, stage="outer_predictions", role="outer_evaluation", model=model_name,
    )
    if prediction.is_file() or marker.is_file():
        if not resume or not (prediction.is_file() and marker.is_file()):
            raise FileExistsError("P5 outer prediction artifact already exists or is incomplete")
        load_prediction_artifact(prediction, marker, expected_contract=prediction_contract)
        return {"status": "complete", "model": model_name, "metrics_computed": False,
                "resumed_completed_stage": True}
    model, _ = _load_fusion_model(runtime, context, model_name)
    device = torch.device("cpu")
    if model_name == "ehr":
        calibration_logits, calibration_source = _ehr_logits(context, "calibration", model, device)
        calibration = {**calibration, **{
            name: calibration_source[name] for name in ("stay_id", "subject_id", "label")
        }}
        raw_checkpoint = stage_paths(_compat_context(context), "ehr_encoder").best
    else:
        calibration_logits = _fusion_logits(model, calibration, model_name, device)
        raw_checkpoint = runtime.run_root / "models" / model_name / "training" / "best.pt"
    role_manifest_hash = file_sha256(context.role_manifest_path)
    forbidden = set()
    import pandas as pd
    manifest = pd.read_csv(context.role_manifest_path, dtype={"subject_id": str})
    for role in ("fit", "monitor", "outer_evaluation"):
        forbidden.update(manifest.loc[manifest.role.eq(role), "subject_id"].astype(str))
    calibrator = fit_positive_slope_platt(
        calibration_logits, calibration["label"], calibration["subject_id"], calibration["stay_id"],
        roles=np.full(len(calibration_logits), "calibration"),
        expected_calibration_subject_hash=context.metadata["role_subject_hashes"]["calibration"],
        forbidden_subject_ids=forbidden,
        raw_checkpoint_sha256=file_sha256(raw_checkpoint),
        role_manifest_sha256=role_manifest_hash,
        split_fingerprint=context.split_fingerprint,
        configuration_sha256=runtime.manifest["hashes"]["configuration_sha256"],
        code_sha256=runtime.manifest["hashes"]["source_code_sha256"],
    )
    calibrator_path = runtime.run_root / "models" / model_name / "calibration" / "platt.json"
    calibrator = fit_or_resume_calibrator(calibrator_path, calibrator=calibrator, resume=resume)
    # Outer inputs and labels are not loaded until the calibration fit is frozen.
    outer = _load_representation(runtime, context, "outer_evaluation")
    if model_name == "ehr":
        outer_logits, outer_source = _ehr_logits(context, "outer_evaluation", model, device)
        outer = {**outer, **{name: outer_source[name] for name in ("stay_id", "subject_id", "label")}}
    else:
        outer_logits = _fusion_logits(model, outer, model_name, device)
    write_prediction_artifact(
        prediction, marker,
        arrays={
            "stay_id": outer["stay_id"], "subject_id": outer["subject_id"],
            "label": outer["label"], "raw_probability": expit(outer_logits),
            "calibrated_probability": calibrator.predict_proba(outer_logits),
        },
        contract=prediction_contract,
        raw_checkpoint_sha256=file_sha256(raw_checkpoint),
        calibrator_sha256=file_sha256(calibrator_path),
    )
    return {"status": "complete", "model": model_name, "metrics_computed": False}


def verify_primary_run(runtime: AuthorizedRuntime, *, model_name: str) -> dict[str, Any]:
    context = require_context(runtime)
    prediction = runtime.run_root / "models" / model_name / "predictions" / "outer_evaluation.npz"
    marker = prediction.with_suffix(".complete.json")
    load_prediction_artifact(
        prediction, marker,
        expected_contract=_completion_contract(
            runtime, context, stage="outer_predictions", role="outer_evaluation", model=model_name,
        ),
    )
    return {"status": "complete", "model": model_name, "metrics_computed": False}

