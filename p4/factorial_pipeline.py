"""P4 Stage C: guarded, monitor-selected training for the 2x2x2 reliability factorial.

Train and verify only; development outcomes are never used for fitting,
checkpoint selection, or evaluation here. Upstream validators may deserialize
them solely to verify role-cache identity and label hashes.
A separate, protocol-locked evaluation must be implemented and run once later.

Patient-bearing output is restricted to the existing ignored p4/generated/<run>/ tree.
Protocol-lock manifests are patient-free and written only to an explicit path.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

from p4.protocol_lock import (
    STAGE_C_VERSION, approve_protocol_manifest,
    build_draft_protocol_manifest, initial_trainable_state_sha256,
    load_protocol_manifest, require_approved_protocol_manifest,
    stage_c_source_sha256, validate_protocol_manifest, write_protocol_manifest,
)
from p4.reliability_models import FACTORIAL_VARIANTS, ReliabilityFusion

MODEL_FIELDS = (
    "ehr_at_48", "ehr_at_cxr", "cxr", "cxr_age", "anchor_valid", "ehr_quality",
    "clinical_signed_standardized", "clinical_absolute_standardized", "clinical_pair_mask",
    "clinical_change_magnitude", "clinical_change_coverage",
    "clinical_post_observation_count", "clinical_post_variable_count",
    "clinical_change_available", "quality_proxy_normalized", "quality_proxy_available",
    "quality_proxy_low_reliability", "quality_proxy_any_available",
)


def _training_spec(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "learning_rate": float(args.lr),
        "batch_size": int(args.batch_size),
        "accumulation_steps": int(args.accumulation_steps),
        "epoch_limit": int(args.epochs),
        "patience": int(args.patience),
        "weight_decay": 1e-4,
        "dropout": 0.2,
        "hidden_dim": 128,
    }


def _parse_int_schedule(value: str, name: str) -> tuple[int, ...]:
    try:
        result = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise ValueError(f"P4 {name} must be a comma-separated integer list") from exc
    if not result:
        raise ValueError(f"P4 {name} must not be empty")
    return result


class SeededEpochSampler(Sampler[int]):
    """Reproduce per-epoch fit order without recording subject identifiers."""
    def __init__(self, size: int, seed: int) -> None:
        if size < 1:
            raise ValueError("empty fit dataset")
        self.size, self.seed, self.epoch = int(size), int(seed), 1

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        return iter(np.random.default_rng(self.seed + self.epoch).permutation(self.size).tolist())

    def __len__(self):
        return self.size


class FeatureDataset(Dataset):
    """Only the declared model inputs and target; never patient identifiers or CXR entropy."""
    def __init__(self, arrays: Mapping[str, np.ndarray]) -> None:
        missing = (set(MODEL_FIELDS) | {"label"}) - set(arrays)
        if missing:
            raise ValueError(f"P4 representation fields missing: {sorted(missing)}")
        self.features = {k: torch.as_tensor(np.asarray(arrays[k]), dtype=torch.float32)
                         for k in MODEL_FIELDS}
        self.labels = torch.as_tensor(np.asarray(arrays["label"]), dtype=torch.float32).view(-1)
        n = len(self.labels)
        if n == 0 or any(len(x) != n for x in self.features.values()):
            raise ValueError("P4 representation feature lengths disagree")
        if not torch.isin(self.labels, torch.tensor([0., 1.])).all():
            raise ValueError("P4 labels are not binary")
        if any(not torch.isfinite(x).all() for x in self.features.values()):
            raise ValueError("P4 representations must be finite")

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        return ({name: x[index] for name, x in self.features.items()}, self.labels[index])


def binary_pos_weight(labels: torch.Tensor) -> float:
    n_pos = int(labels.sum().item())
    n_neg = len(labels) - n_pos
    if min(n_pos, n_neg) < 1:
        raise ValueError("P4 fit role must contain both outcome classes")
    return float(n_neg / n_pos)


def _move(features: Mapping[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in features.items()}


def train_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer,
                *, device: torch.device, pos_weight: torch.Tensor,
                accumulation_steps: int) -> float:
    if accumulation_steps < 1 or len(loader) < 1:
        raise ValueError("invalid P4 accumulation or empty fit loader")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss, total_samples, group_samples = 0.0, 0, 0
    trainable = [p for p in model.parameters() if p.requires_grad]
    for i, (inputs, labels) in enumerate(loader):
        x, y = _move(inputs, device), labels.to(device)
        logits = model(x)["logits"].float().reshape(-1)
        loss_sum = F.binary_cross_entropy_with_logits(
            logits, y, pos_weight=pos_weight, reduction="sum",
        )
        if not torch.isfinite(loss_sum) or float(loss_sum.detach()) < 0:
            raise RuntimeError("P4 fusion loss is invalid")
        loss_sum.backward()
        batch_samples = len(y)
        group_samples += batch_samples
        total_samples += batch_samples
        total_loss += float(loss_sum.detach().cpu())
        if (i + 1) % accumulation_steps == 0 or i + 1 == len(loader):
            if group_samples < 1:
                raise RuntimeError("P4 accumulation group contains no samples")
            for parameter in trainable:
                if parameter.grad is not None:
                    parameter.grad.div_(group_samples)
            nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            group_samples = 0
    if total_samples < 1:
        raise RuntimeError("P4 fit loader yielded no samples")
    return float(total_loss / total_samples)


@torch.inference_mode()
def evaluate_monitor(model: nn.Module, loader: DataLoader, *, device: torch.device,
                     pos_weight: torch.Tensor) -> dict[str, float]:
    from p3.metrics import binary_metrics
    model.eval()
    ys, ps = [], []
    loss_sum, count = 0.0, 0
    for inputs, labels in loader:
        x, y = _move(inputs, device), labels.to(device)
        logits = model(x)["logits"].float().reshape(-1)
        loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight)
        if not torch.isfinite(loss):
            raise RuntimeError("P4 monitor BCE loss is invalid")
        ys.extend(y.cpu().numpy().tolist())
        ps.extend(torch.sigmoid(logits).cpu().numpy().tolist())
        loss_sum += float(loss) * len(y)
        count += len(y)
    if not ys:
        raise ValueError("P4 monitor loader is empty")
    result = binary_metrics(np.asarray(ys), np.asarray(ps))
    result["loss"] = float(loss_sum / count)
    return result


def is_better(current: Mapping[str, float], best_ap: float, best_auc: float) -> bool:
    return current["auprc"] > best_ap + 1e-6 or (
        abs(current["auprc"] - best_ap) <= 1e-6
        and current["auroc"] > best_auc + 1e-6
    )


def validate_selected_checkpoint(
    marker: Mapping[str, Any], checkpoint: Mapping[str, Any],
) -> None:
    """Bind the completion claim to the checkpoint-selected epoch and metrics."""
    if int(marker.get("best_epoch", -1)) != int(checkpoint.get("epoch", -2)):
        raise ValueError("P4 completion best epoch differs from selected checkpoint")
    recorded = marker.get("best_monitor_metrics")
    selected = checkpoint.get("monitor")
    if not isinstance(recorded, Mapping) or not isinstance(selected, Mapping):
        raise ValueError("P4 completion or selected checkpoint lacks monitor metrics")
    normalized_recorded = {str(name): float(value) for name, value in recorded.items()}
    normalized_selected = {str(name): float(value) for name, value in selected.items()}
    if normalized_recorded != normalized_selected:
        raise ValueError("P4 completion monitor metrics differ from selected checkpoint")


def _imports():
    # Delay V2/model-heavy imports until real integration, so pure CPU tests work independently.
    from p3.clean_pipeline import AlignmentProjectors
    from p4.context_pipeline import file_sha256
    from p4.training_interfaces import require_v2_prepared_context
    from p4.v2_artifacts import (
        StagePaths, append_determinism_warnings, guard_resumable_stage,
        restore_resume_checkpoint, save_best_checkpoint, save_resume_checkpoint,
        write_history,
    )
    from p4.v2_pipeline import configure_reproducibility, load_representation_cache
    from p4.v2_artifacts import read_completed_checkpoint, stage_paths
    from p4.v2_protocol import (
        PROTOCOL_VERSION, assert_v2_checkpoint_provenance,
        canonical_hash, checkpoint_provenance, environment_metadata,
    )
    return locals()


def _paths(context: Any, variant: str, api: dict[str, Any]):
    if variant not in FACTORIAL_VARIANTS:
        raise ValueError("unknown P4 factorial variant")
    root = Path(context.root) / "stage_c" / "factorial" / variant
    if root.resolve() == Path(context.root).resolve() or not root.resolve().is_relative_to(
            Path(context.root).resolve()):
        raise ValueError("P4 Stage C output escaped the generated run root")
    return api["StagePaths"](
        root=root, last=root / "last.pt", last_sidecar=root / "last.provenance.json",
        best=root / "best.pt", complete=root / "complete.json",
        history=root / "history.json", warnings=root / "determinism_warnings.log",
    )


def _upstream(context: Any, api: dict[str, Any]) -> dict[str, Any]:
    # Validate completed encoders and alignment; never use V1 state.
    for component in ("ehr_encoder", "cxr_encoder", "temporal_alignment"):
        api["read_completed_checkpoint"](
            context, component=component, supervised=component != "temporal_alignment")
    hashes = {
        name: api["file_sha256"](api["stage_paths"](context, name).best)
        for name in ("ehr_encoder", "cxr_encoder", "temporal_alignment")
    }
    # Bind caches without opening development outcomes. Training loads only fit/monitor.
    for role in ("fit", "monitor", "development"):
        path = Path(context.root) / "b2" / "representations" / f"{role}.npz"
        sidecar = path.with_suffix(".complete.json")
        if not path.is_file() or not sidecar.is_file():
            raise FileNotFoundError(f"V2 {role} representation completion is missing")
        metadata = json.loads(sidecar.read_text("utf-8"))
        if metadata.get("status") != "complete" or metadata.get("cache_sha256") != api["file_sha256"](path):
            raise ValueError(f"V2 {role} representation integrity check failed")
        hashes[f"representation_{role}"] = api["file_sha256"](sidecar)
    return hashes


def _new_model(context: Any, variant: str, dimensions: tuple[int, int],
               api: dict[str, Any]) -> nn.Module:
    ehr = api["read_completed_checkpoint"](context, component="ehr_encoder", supervised=True)
    alignment_ckpt = api["read_completed_checkpoint"](
        context, component="temporal_alignment", supervised=False)
    head = nn.Linear(128, 1)
    head.load_state_dict({
        "weight": ehr["model"]["head.weight"],
        "bias": ehr["model"]["head.bias"],
    }, strict=True)
    alignment = api["AlignmentProjectors"]()
    alignment.load_state_dict(alignment_ckpt["model"], strict=True)
    return ReliabilityFusion(head, alignment, variant=variant,
                             clinical_dim=dimensions[0], quality_dim=dimensions[1],
                             projection_dim=128)


def _runtime_lock_binding(
    context: Any,
    *,
    args: argparse.Namespace,
    upstream: Mapping[str, Any],
    initial_state_sha256: str,
) -> dict[str, Any]:
    return {
        "p4_protocol_version": context.metadata["protocol_version"],
        "clinical_feature_version": context.feature_versions["clinical_change"],
        "clinical_variable_names": list(context.clinical_variable_names),
        "quality_feature_version": context.feature_versions["quality_proxy"],
        "outer_fold": int(context.protocol.settings["outer_fold"]),
        "seed": int(args.seed),
        "split_fingerprint": context.protocol.fingerprint,
        "context_transform_hash": context.transform_hash,
        "resolved_config_hash": context.metadata.get("resolved_config_hash"),
        "source_hashes": dict(context.metadata.get("source_hashes", {})),
        "upstream_hashes": dict(upstream),
        "initialization_seed": int(args.seed),
        "initial_state_sha256": str(initial_state_sha256),
        "training": _training_spec(args),
        "stage_c_code_sha256": stage_c_source_sha256(),
    }


def _assert_existing_variants_compatible(
    context: Any,
    *,
    current_variant: str,
    protocol_manifest: Mapping[str, Any],
    upstream: Mapping[str, Any],
    api: dict[str, Any],
) -> None:
    """Reject incomplete or differently locked sibling variants before training."""
    for sibling in FACTORIAL_VARIANTS:
        if sibling == current_variant:
            continue
        paths = _paths(context, sibling, api)
        if not paths.root.exists():
            continue
        populated = any(paths.root.iterdir())
        if not populated:
            continue
        if not paths.complete.is_file():
            raise ValueError(f"P4 sibling variant {sibling} is incomplete; resume or remove it before another variant")
        verify_variant(
            context, sibling, protocol_manifest=protocol_manifest,
            api=api, upstream=upstream,
        )


def verify_variant(
    context: Any,
    variant: str,
    *,
    protocol_manifest: Mapping[str, Any] | str | Path,
    api: dict[str, Any] | None = None,
    upstream: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    api = api or _imports()
    manifest = (
        dict(protocol_manifest) if isinstance(protocol_manifest, Mapping)
        else load_protocol_manifest(protocol_manifest)
    )
    lock_fingerprint = require_approved_protocol_manifest(manifest)
    paths = _paths(context, variant, api)
    if not paths.complete.is_file() or not paths.best.is_file():
        raise FileNotFoundError(f"P4 {variant} is not completed")
    marker = json.loads(paths.complete.read_text("utf-8"))
    upstream = dict(upstream) if upstream is not None else _upstream(context, api)
    required = {
        "status": "complete", "stage_c_version": STAGE_C_VERSION,
        "protocol_version": api["PROTOCOL_VERSION"],
        "split_fingerprint": context.protocol.fingerprint,
        "context_transform_hash": context.transform_hash,
        "variant": variant, "upstream": upstream,
        "best_sha256": api["file_sha256"](paths.best),
        "protocol_lock_sha256": lock_fingerprint,
        "initial_state_sha256": manifest["initialization"]["trainable_state_sha256"],
    }
    for key, expected in required.items():
        if marker.get(key) != expected:
            raise ValueError(f"P4 {variant} completion mismatch: {key}")
    ckpt = torch.load(paths.best, map_location="cpu", weights_only=True)
    provenance = ckpt.get("provenance")
    settings = ckpt.get("settings")
    if not isinstance(provenance, Mapping) or not isinstance(settings, Mapping):
        raise ValueError("P4 completed checkpoint lacks settings/provenance")
    api["assert_v2_checkpoint_provenance"](
        provenance, context.protocol, component=f"p4_factorial_{variant}", supervised=True)
    if settings.get("variant") != variant or settings.get("upstream") != upstream:
        raise ValueError("P4 upstream checkpoint binding changed")
    if settings.get("protocol_lock_sha256") != lock_fingerprint or settings.get(
        "initial_state_sha256"
    ) != manifest["initialization"]["trainable_state_sha256"]:
        raise ValueError("P4 checkpoint protocol lock or initialization fingerprint changed")
    expected_settings = {
        "stage_c_version": STAGE_C_VERSION,
        "protocol_version": api["PROTOCOL_VERSION"],
        "split_fingerprint": context.protocol.fingerprint,
        "context_transform_hash": context.transform_hash,
        "resolved_config_hash": context.metadata.get("resolved_config_hash"),
        "source_hashes": dict(context.metadata.get("source_hashes", {})),
        "feature_versions": dict(context.feature_versions),
        "dimensions": [len(context.clinical_variable_names), len(context.quality_proxy_names)],
        "locked_training": manifest["training"],
        "stage_c_code_sha256": manifest["code"]["stage_c_source_sha256"],
        "fit_only_training": True,
        "monitor_only_selection": True,
        "development_used_for_selection": False,
    }
    changed_settings = [
        name for name, expected in expected_settings.items()
        if settings.get(name) != expected
    ]
    if changed_settings:
        raise ValueError(
            "P4 completed configuration mismatch: " + ", ".join(changed_settings)
        )
    initialization = provenance.get("initialization")
    if not isinstance(initialization, Mapping) or initialization.get(
        "protocol_lock_sha256"
    ) != lock_fingerprint or initialization.get(
        "initial_state_sha256"
    ) != manifest["initialization"]["trainable_state_sha256"]:
        raise ValueError("P4 checkpoint provenance lacks the locked initialization binding")
    runtime = {
        "p4_protocol_version": context.metadata["protocol_version"],
        "clinical_feature_version": context.feature_versions["clinical_change"],
        "clinical_variable_names": list(context.clinical_variable_names),
        "quality_feature_version": context.feature_versions["quality_proxy"],
        "outer_fold": int(context.protocol.settings["outer_fold"]),
        "seed": int(settings["seed"]),
        "split_fingerprint": context.protocol.fingerprint,
        "context_transform_hash": context.transform_hash,
        "resolved_config_hash": context.metadata.get("resolved_config_hash"),
        "source_hashes": dict(context.metadata.get("source_hashes", {})),
        "upstream_hashes": dict(upstream),
        "initialization_seed": int(settings["seed"]),
        "initial_state_sha256": settings["initial_state_sha256"],
        "training": settings.get("locked_training", {}),
        "stage_c_code_sha256": stage_c_source_sha256(),
    }
    validate_protocol_manifest(manifest, runtime)
    if api["canonical_hash"](dict(settings)) != marker.get("settings_hash") or (
        api["canonical_hash"](dict(provenance)) != marker.get("provenance_hash")):
        raise ValueError("P4 completed settings/provenance hash mismatch")
    if ckpt.get("checkpoint_version") != "p4-stage-b2-checkpoint-v1":
        raise ValueError("P4 checkpoint version mismatch")
    validate_selected_checkpoint(marker, ckpt)
    return {"variant": variant, "best_epoch": int(marker["best_epoch"]),
            "best_monitor_auprc": float(marker["best_monitor_metrics"]["auprc"]),
            "model_sha256": marker["best_sha256"]}


def run_train(args: argparse.Namespace) -> None:
    api = _imports()
    manifest = load_protocol_manifest(args.protocol_manifest)
    lock_fingerprint = require_approved_protocol_manifest(manifest)
    if min(args.epochs, args.patience, args.batch_size, args.accumulation_steps) < 1 or args.lr <= 0:
        raise ValueError("P4 training hyperparameters must be positive")
    context = api["require_v2_prepared_context"](
        args.context_root, source_artifact_root=args.artifact_root)
    if context.protocol.settings.get("outer_fold") == 0:
        raise ValueError("examined P3 outer fold 0 is forbidden")
    upstream = _upstream(context, api)
    # CRITICAL: no development representation is deserialized or evaluated here.
    fit = api["load_representation_cache"](context, role="fit")
    monitor = api["load_representation_cache"](context, role="monitor")
    dims = (int(fit["clinical_signed_standardized"].shape[1]),
            int(fit["quality_proxy_normalized"].shape[1]))
    if dims != (len(context.clinical_variable_names), len(context.quality_proxy_names)):
        raise ValueError("P4 feature schema differs from declared clinical/quality definitions")
    for name in ("clinical_signed_standardized", "quality_proxy_normalized"):
        if fit[name].shape[1] != monitor[name].shape[1]:
            raise ValueError("P4 fit/monitor feature dimensions disagree")
    fit_data, mon_data = FeatureDataset(fit), FeatureDataset(monitor)
    weight = binary_pos_weight(fit_data.labels)
    device = torch.device(args.device)
    api["configure_reproducibility"](args.seed, device=device)
    model = _new_model(context, args.variant, dims, api).to(device)
    initial_state_hash = initial_trainable_state_sha256(model)
    runtime_binding = _runtime_lock_binding(
        context, args=args, upstream=upstream,
        initial_state_sha256=initial_state_hash,
    )
    validate_protocol_manifest(manifest, runtime_binding)
    _assert_existing_variants_compatible(
        context, current_variant=args.variant, protocol_manifest=manifest,
        upstream=upstream, api=api,
    )
    paths = _paths(context, args.variant, api)
    api["guard_resumable_stage"](paths, resume=args.resume)
    settings = {
        "stage_c_version": STAGE_C_VERSION,
        "protocol_version": api["PROTOCOL_VERSION"],
        "split_fingerprint": context.protocol.fingerprint,
        "context_transform_hash": context.transform_hash,
        "resolved_config_hash": context.metadata.get("resolved_config_hash"),
        "source_hashes": dict(context.metadata.get("source_hashes", {})),
        "variant": args.variant, "seed": args.seed,
        "epochs": args.epochs, "patience": args.patience,
        "batch_size": args.batch_size, "accumulation_steps": args.accumulation_steps,
        "lr": args.lr, "device": args.device, "weight_decay": 1e-4,
        "dropout": 0.2, "hidden_dim": 128,
        "locked_training": _training_spec(args),
        "protocol_lock_sha256": lock_fingerprint,
        "initial_state_sha256": initial_state_hash,
        "stage_c_code_sha256": runtime_binding["stage_c_code_sha256"],
        "dimensions": list(dims), "upstream": upstream,
        "feature_versions": dict(context.feature_versions),
        "environment": api["environment_metadata"](),
        "fit_only_training": True, "monitor_only_selection": True,
        "development_used_for_selection": False,
    }
    provenance = api["checkpoint_provenance"](
        context.protocol, component=f"p4_factorial_{args.variant}",
        fitted_subject_ids=context.protocol.subjects("fit"),
        label_trained_subject_ids=context.protocol.subjects("fit"),
        selection_subject_ids=context.protocol.subjects("monitor"),
        initialization={"kind": "p3_clean_v2_alignment", "uses_development_labels": False,
                        "patient_overlap": "none",
                        "protocol_lock_sha256": lock_fingerprint,
                        "initial_state_sha256": initial_state_hash},
    )
    api["assert_v2_checkpoint_provenance"](
        provenance, context.protocol, component=f"p4_factorial_{args.variant}", supervised=True)
    sampler = SeededEpochSampler(len(fit_data), args.seed)
    train_loader = DataLoader(fit_data, batch_size=args.batch_size, sampler=sampler, num_workers=0)
    mon_loader = DataLoader(mon_data, batch_size=args.batch_size, shuffle=False, num_workers=0)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=args.lr, weight_decay=1e-4)
    state = {"epoch_next": 1, "best_monitor_auprc": -1.0, "best_monitor_auroc": -1.0,
             "best_epoch": 0, "bad_epochs": 0, "history": []}
    if args.resume:
        state = api["restore_resume_checkpoint"](
            paths, model=model, optimizer=optimizer, scaler=None,
            expected_settings=settings, expected_provenance=provenance,
            protocol=context.protocol, component=f"p4_factorial_{args.variant}",
            supervised=True, device=device,
        )
    pos_weight = torch.tensor(weight, device=device, dtype=torch.float32)
    with warnings.catch_warnings(record=True) as emitted:
        warnings.simplefilter("always")
        for epoch in range(int(state["epoch_next"]), args.epochs + 1):
            if state["bad_epochs"] >= args.patience:
                break
            sampler.set_epoch(epoch)
            train_loss = train_epoch(
                model, train_loader, optimizer, device=device,
                pos_weight=pos_weight, accumulation_steps=args.accumulation_steps,
            )
            results = evaluate_monitor(model, mon_loader, device=device, pos_weight=pos_weight)
            if is_better(results, state["best_monitor_auprc"], state["best_monitor_auroc"]):
                state.update(best_monitor_auprc=float(results["auprc"]),
                             best_monitor_auroc=float(results["auroc"]),
                             best_epoch=epoch, bad_epochs=0)
                api["save_best_checkpoint"](
                    paths, model=model, epoch=epoch, monitor=results,
                    settings=settings, provenance=provenance)
            else:
                state["bad_epochs"] += 1
            state["history"].append({
                "epoch": epoch, "train_loss": float(train_loss),
                **{f"monitor_{k}": float(v) for k, v in results.items()},
                "best_epoch": int(state["best_epoch"]),
                "bad_epochs": int(state["bad_epochs"]),
            })
            state["epoch_next"] = epoch + 1
            api["write_history"](paths, state["history"])
            api["save_resume_checkpoint"](
                paths, model=model, optimizer=optimizer, scaler=None,
                settings=settings, provenance=provenance,
                training_state=state, include_cuda=args.device == "cuda")
            print(f"P4 {args.variant} epoch {epoch}: monitor AUPRC={results['auprc']:.5f}", flush=True)
        captured = [str(item.message) for item in emitted]
    api["append_determinism_warnings"](paths, captured)
    if not paths.best.is_file() or state["best_epoch"] < 1:
        raise RuntimeError("P4 fusion produced no monitor-selected checkpoint")
    selected_checkpoint = torch.load(paths.best, map_location="cpu", weights_only=True)
    selected_monitor = selected_checkpoint.get("monitor")
    if not isinstance(selected_monitor, Mapping):
        raise RuntimeError("P4 selected checkpoint lacks monitor metrics")
    from p3.checkpointing import atomic_json
    paths.root.mkdir(parents=True, exist_ok=True)
    atomic_json({
        "status": "complete", "stage_c_version": STAGE_C_VERSION,
        "protocol_version": api["PROTOCOL_VERSION"],
        "split_fingerprint": context.protocol.fingerprint,
        "context_transform_hash": context.transform_hash,
        "variant": args.variant, "best_epoch": int(state["best_epoch"]),
        "best_monitor_metrics": {str(k): float(v) for k, v in selected_monitor.items()},
        "best_sha256": api["file_sha256"](paths.best),
        "settings_hash": api["canonical_hash"](settings),
        "provenance_hash": api["canonical_hash"](provenance),
        "protocol_lock_sha256": lock_fingerprint,
        "initial_state_sha256": initial_state_hash,
        "upstream": upstream,
        "development_evaluated": False, "publication_safe": False,
    }, paths.complete)
    verify_variant(
        context, args.variant, protocol_manifest=manifest,
        api=api, upstream=upstream,
    )
    print(f"P4 {args.variant}: COMPLETED; development was not evaluated", flush=True)


def run_draft_lock(args: argparse.Namespace) -> None:
    """Create a patient-free PENDING lock after B2 completion; never approve it."""
    api = _imports()
    context = api["require_v2_prepared_context"](
        args.context_root, source_artifact_root=args.artifact_root)
    if context.protocol.settings.get("outer_fold") == 0:
        raise ValueError("examined P3 outer fold 0 is forbidden")
    upstream = _upstream(context, api)
    selected_outer_folds = _parse_int_schedule(args.selected_outer_folds, "selected outer folds")
    selected_seeds = _parse_int_schedule(args.selected_seeds, "selected seeds")
    if int(context.protocol.settings["outer_fold"]) not in selected_outer_folds:
        raise ValueError("current context outer fold is absent from the predeclared schedule")
    if int(args.seed) not in selected_seeds:
        raise ValueError("shared initialization seed is absent from the predeclared schedule")
    dimensions = (len(context.clinical_variable_names), len(context.quality_proxy_names))
    initial_hashes = set()
    cpu = torch.device("cpu")
    for variant in FACTORIAL_VARIANTS:
        api["configure_reproducibility"](args.seed, device=cpu)
        model = _new_model(context, variant, dimensions, api)
        initial_hashes.add(initial_trainable_state_sha256(model))
    if len(initial_hashes) != 1:
        raise RuntimeError("P4 factorial variants do not share identical initial trainable state")
    manifest = build_draft_protocol_manifest(
        p4_protocol_version=api["PROTOCOL_VERSION"],
        clinical_feature_version=context.feature_versions["clinical_change"],
        clinical_variable_names=context.clinical_variable_names,
        quality_feature_version=context.feature_versions["quality_proxy"],
        selected_outer_folds=selected_outer_folds,
        selected_seeds=selected_seeds,
        split_fingerprint=context.protocol.fingerprint,
        context_transform_hash=context.transform_hash,
        resolved_config_hash=context.metadata.get("resolved_config_hash"),
        source_hashes=dict(context.metadata.get("source_hashes", {})),
        upstream_hashes=upstream,
        initialization_seed=args.seed,
        initial_state_sha256=next(iter(initial_hashes)),
        training=_training_spec(args),
        stage_c_code_sha256=stage_c_source_sha256(),
    )
    destination = write_protocol_manifest(manifest, args.output)
    print(json.dumps({
        "status": manifest["approval"]["status"],
        "manifest_sha256": manifest["manifest_sha256"],
        "path": str(destination),
        "training_authorized": False,
    }, indent=2), flush=True)


def run_approve_lock(args: argparse.Namespace) -> None:
    """Record user-supplied external approval in a new immutable manifest."""
    draft = load_protocol_manifest(args.draft)
    approved = approve_protocol_manifest(
        draft, approved_by=args.approved_by,
        approval_reference=args.approval_reference,
        approved_at=args.approved_at,
    )
    destination = write_protocol_manifest(approved, args.output)
    print(json.dumps({
        "status": approved["approval"]["status"],
        "manifest_sha256": approved["manifest_sha256"],
        "path": str(destination),
        "approval_was_user_supplied": True,
    }, indent=2), flush=True)


def run_preflight(args: argparse.Namespace) -> None:
    api = _imports()
    context = api["require_v2_prepared_context"](
        args.context_root, source_artifact_root=args.artifact_root)
    hashes = _upstream(context, api)
    fit = api["load_representation_cache"](context, role="fit")
    monitor = api["load_representation_cache"](context, role="monitor")
    print(json.dumps({
        "status": "ready", "split_fingerprint": context.protocol.fingerprint,
        "fit_count": len(fit["label"]), "monitor_count": len(monitor["label"]),
        "clinical_dim": int(fit["clinical_signed_standardized"].shape[1]),
        "quality_dim": int(fit["quality_proxy_normalized"].shape[1]),
        "verified_upstream_hashes": hashes,
        "development_predictions_loaded": False,
    }, indent=2), flush=True)


def run_verify(args: argparse.Namespace) -> None:
    api = _imports()
    manifest = load_protocol_manifest(args.protocol_manifest)
    require_approved_protocol_manifest(manifest)
    context = api["require_v2_prepared_context"](
        args.context_root, source_artifact_root=args.artifact_root)
    variants = FACTORIAL_VARIANTS if args.variant == "all" else (args.variant,)
    upstream = _upstream(context, api)
    result = [verify_variant(
        context, v, protocol_manifest=manifest, api=api, upstream=upstream,
    ) for v in variants]
    print(json.dumps({"status": "complete", "models": result,
                      "development_evaluated": False}, indent=2), flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("preflight", "draft-lock", "train-variant", "verify"):
        p = sub.add_parser(name, allow_abbrev=False)
        p.add_argument("--context-root", required=True)
        p.add_argument("--artifact-root", required=True)
        if name in {"draft-lock", "train-variant"}:
            p.add_argument("--seed", type=int, default=42)
            p.add_argument("--batch-size", type=int, default=128)
            p.add_argument("--accumulation-steps", type=int, default=1)
            p.add_argument("--epochs", type=int, default=30)
            p.add_argument("--patience", type=int, default=6)
            p.add_argument("--lr", type=float, default=3e-5)
        if name == "draft-lock":
            p.add_argument("--selected-outer-folds", required=True,
                           help="Comma-separated predeclared outer-fold indices")
            p.add_argument("--selected-seeds", required=True,
                           help="Comma-separated predeclared experiment seeds")
            p.add_argument("--output", required=True)
        elif name == "train-variant":
            p.add_argument("--variant", choices=tuple(FACTORIAL_VARIANTS), required=True)
            p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
            p.add_argument("--resume", action="store_true")
            p.add_argument("--protocol-manifest", required=True)
        elif name == "verify":
            p.add_argument("--variant", choices=("all", *FACTORIAL_VARIANTS), default="all")
            p.add_argument("--protocol-manifest", required=True)
    approve = sub.add_parser("approve-lock", allow_abbrev=False)
    approve.add_argument("--draft", required=True)
    approve.add_argument("--output", required=True)
    approve.add_argument("--approved-by", required=True)
    approve.add_argument("--approval-reference", required=True)
    approve.add_argument("--approved-at", required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    {
        "preflight": run_preflight,
        "draft-lock": run_draft_lock,
        "approve-lock": run_approve_lock,
        "train-variant": run_train,
        "verify": run_verify,
    }[args.command](args)


if __name__ == "__main__":
    main()
