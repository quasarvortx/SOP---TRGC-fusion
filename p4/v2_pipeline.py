"""Guarded P4 Stage B2 encoder, representation, and alignment pipeline."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import warnings
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, TensorDataset

from p3.clean_pipeline import (
    AlignmentProjectors, _alignment_loss, alignment_batch_plan,
    verified_imagenet_resnet34,
)
from p3.datasets import EpochRandomSampler
from p3.metrics import binary_metrics
from p4.training_interfaces import (
    alignment_training_contract, encoder_training_contract,
    require_v2_prepared_context,
)
from p4.v2_artifacts import (
    append_determinism_warnings,
    guard_resumable_stage,
    load_completed_checkpoint,
    read_completed_checkpoint,
    restore_resume_checkpoint,
    save_best_checkpoint,
    save_resume_checkpoint,
    stage_paths,
    write_history,
    write_stage_completion,
)
from p3.checkpointing import atomic_json
from p4.context_pipeline import file_sha256
from p4.context_pipeline import load_b1_context_cache
from p4.training_interfaces import representation_cache_contract
from p4.v2_protocol import ROLES, ordered_hash, subject_hash
from p4.v2_protocol import (
    PROTOCOL_VERSION,
    checkpoint_provenance,
    environment_metadata,
)
from src.models.trcg_encoders import CXRMortality, EHRMortality


ForwardFunction = Callable[[Any, nn.Module, torch.device], torch.Tensor]
REPRESENTATION_CACHE_VERSION = "p4-stage-b2-representations-v1"
B1_RELIABILITY_FIELDS = (
    "clinical_pre_values", "clinical_post_values",
    "clinical_pre_available", "clinical_post_available", "clinical_pair_mask",
    "clinical_signed_raw", "clinical_signed_standardized", "clinical_absolute_standardized",
    "clinical_change_magnitude", "clinical_change_coverage",
    "clinical_post_observation_count", "clinical_post_variable_count",
    "clinical_change_available", "quality_proxy_raw", "quality_proxy_normalized",
    "quality_proxy_available", "quality_proxy_low_reliability",
    "quality_proxy_any_available",
)


def positive_weight(labels: np.ndarray) -> float:
    values = np.asarray(labels, dtype=np.int64).reshape(-1)
    if len(values) == 0 or not np.isin(values, (0, 1)).all():
        raise ValueError("V2 fit labels must be nonempty and binary")
    positive = int(values.sum())
    negative = int(len(values) - positive)
    if positive <= 0 or negative <= 0:
        raise ValueError("V2 fit role must contain both outcome classes")
    return float(negative / positive)


def set_training_mode(model: nn.Module, *, freeze_batchnorm: bool) -> None:
    """Enter train mode while optionally freezing BatchNorm running statistics."""
    model.train()
    if freeze_batchnorm:
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()


def accumulated_binary_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    *,
    device: torch.device,
    pos_weight: torch.Tensor,
    accumulation_steps: int,
    forward: Callable[[Any], torch.Tensor],
    scaler: Any,
    freeze_batchnorm: bool,
) -> float:
    if accumulation_steps < 1:
        raise ValueError("V2 accumulation_steps must be positive")
    if len(loader) < 1:
        raise RuntimeError("V2 fit loader yielded no batches")
    set_training_mode(model, freeze_batchnorm=freeze_batchnorm)
    optimizer.zero_grad(set_to_none=True)
    losses: list[float] = []
    for index, batch in enumerate(loader):
        labels = batch[1].to(device)
        group_start = (index // accumulation_steps) * accumulation_steps
        group_size = min(accumulation_steps, len(loader) - group_start)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda" and scaler is not None):
            logits = forward(batch).float().reshape(-1)
            raw_loss = F.binary_cross_entropy_with_logits(
                logits, labels.float().reshape(-1), pos_weight=pos_weight,
            )
        if not torch.isfinite(raw_loss) or float(raw_loss.detach()) < 0.0:
            raise RuntimeError("V2 encoder BCE loss is negative or non-finite")
        loss = raw_loss / group_size
        if scaler is None:
            loss.backward()
        else:
            scaler.scale(loss).backward()
        boundary = (index + 1) % accumulation_steps == 0 or index + 1 == len(loader)
        if boundary:
            if scaler is None:
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            else:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            optimizer.zero_grad(set_to_none=True)
        losses.append(float(raw_loss.detach().cpu()))
    return float(np.mean(losses))


@torch.inference_mode()
def evaluate_binary(
    model: nn.Module,
    loader: DataLoader,
    *,
    device: torch.device,
    pos_weight: torch.Tensor,
    forward: Callable[[Any], torch.Tensor],
) -> dict[str, float]:
    model.eval()
    labels: list[float] = []
    probabilities: list[float] = []
    losses: list[tuple[float, int]] = []
    for batch in loader:
        y = batch[1].to(device).float().reshape(-1)
        logits = forward(batch).float().reshape(-1)
        loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight)
        if not torch.isfinite(loss) or float(loss) < 0.0:
            raise RuntimeError("V2 monitor BCE loss is negative or non-finite")
        labels.extend(y.cpu().tolist())
        probabilities.extend(torch.sigmoid(logits).cpu().tolist())
        losses.append((float(loss.cpu()), len(y)))
    if not labels:
        raise RuntimeError("V2 monitor loader yielded no batches")
    metrics = binary_metrics(np.asarray(labels), np.asarray(probabilities))
    metrics["loss"] = sum(value * count for value, count in losses) / sum(count for _, count in losses)
    return metrics


def build_encoder_provenance(
    context: Any,
    *,
    component: str,
    initialization: Mapping[str, Any],
) -> dict[str, Any]:
    encoder_training_contract(context, component=component, initialization=initialization)
    return checkpoint_provenance(
        context.protocol,
        component=component,
        fitted_subject_ids=context.protocol.subjects("fit"),
        label_trained_subject_ids=context.protocol.subjects("fit"),
        selection_subject_ids=context.protocol.subjects("monitor"),
        initialization=initialization,
    )


def configure_reproducibility(seed: int, *, device: torch.device) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def construct_seeded_model(
    *, seed: int, device: torch.device, factory: Callable[[], nn.Module],
) -> nn.Module:
    """Apply the declared seed before any random model parameter is created."""
    configure_reproducibility(seed, device=device)
    return factory()


def run_supervised_encoder_training(
    context: Any,
    *,
    component: str,
    model: nn.Module,
    fit_loader: DataLoader,
    monitor_loader: DataLoader,
    fit_labels: np.ndarray,
    initialization: Mapping[str, Any],
    forward: ForwardFunction,
    device: torch.device,
    seed: int,
    epochs: int,
    patience: int,
    accumulation_steps: int,
    learning_rate: float,
    resume: bool,
    use_amp: bool,
    freeze_batchnorm: bool,
) -> dict[str, Any]:
    if component not in {"ehr_encoder", "cxr_encoder"}:
        raise ValueError("unsupported supervised V2 encoder component")
    if min(epochs, patience, accumulation_steps) < 1 or learning_rate <= 0:
        raise ValueError("V2 encoder training settings must be positive")
    if use_amp and device.type != "cuda":
        raise ValueError("AMP may be enabled only for CUDA training")
    configure_reproducibility(seed, device=device)
    model.to(device)
    provenance = build_encoder_provenance(
        context, component=component, initialization=initialization,
    )
    settings = {
        "protocol_version": PROTOCOL_VERSION,
        "split_fingerprint": context.protocol.fingerprint,
        "context_transform_hash": context.transform_hash,
        "resolved_config_hash": context.metadata.get("resolved_config_hash"),
        "source_hashes": dict(context.metadata.get("source_hashes", {})),
        "feature_versions": dict(getattr(context, "feature_versions", {})),
        "environment": environment_metadata(),
        "component": component,
        "model_class": type(model).__name__,
        "seed": int(seed), "epochs": int(epochs), "patience": int(patience),
        "accumulation_steps": int(accumulation_steps), "learning_rate": float(learning_rate),
        "batch_size": int(fit_loader.batch_size or 1),
        "fit_count": int(len(fit_loader.dataset)),
        "monitor_count": int(len(monitor_loader.dataset)),
        "device": str(device), "amp": bool(use_amp),
        "freeze_batchnorm_running_statistics": bool(freeze_batchnorm),
        "fit_role": "fit", "selection_role": "monitor",
        "development_use": "evaluation_only",
        "exact_gpu_reproducibility_claimed": False,
    }
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=True) if use_amp else None
    paths = stage_paths(context, component)
    guard_resumable_stage(paths, resume=resume)
    state = {
        "epoch_next": 1, "bad_epochs": 0,
        "best_monitor_auprc": -1.0, "best_monitor_auroc": -1.0,
        "best_epoch": 0, "history": [],
    }
    if resume:
        state = restore_resume_checkpoint(
            paths, model=model, optimizer=optimizer, scaler=scaler,
            expected_settings=settings, expected_provenance=provenance,
            protocol=context.protocol, component=component, supervised=True, device=device,
        )
    pos_weight = torch.tensor(positive_weight(fit_labels), dtype=torch.float32, device=device)
    captured: list[str] = []
    with warnings.catch_warnings(record=True) as emitted:
        warnings.simplefilter("always")
        for epoch in range(int(state["epoch_next"]), epochs + 1):
            if int(state["bad_epochs"]) >= patience:
                break
            if hasattr(fit_loader.sampler, "set_epoch"):
                fit_loader.sampler.set_epoch(epoch)
            train_loss = accumulated_binary_epoch(
                model, fit_loader, optimizer, device=device, pos_weight=pos_weight,
                accumulation_steps=accumulation_steps,
                forward=lambda batch: forward(batch, model, device),
                scaler=scaler, freeze_batchnorm=freeze_batchnorm,
            )
            metrics = evaluate_binary(
                model, monitor_loader, device=device, pos_weight=pos_weight,
                forward=lambda batch: forward(batch, model, device),
            )
            best_ap = float(state["best_monitor_auprc"])
            best_auc = float(state["best_monitor_auroc"])
            better = metrics["auprc"] > best_ap + 1e-6 or (
                abs(metrics["auprc"] - best_ap) <= 1e-6 and metrics["auroc"] > best_auc + 1e-6
            )
            if better:
                state["best_monitor_auprc"] = float(metrics["auprc"])
                state["best_monitor_auroc"] = float(metrics["auroc"])
                state["best_epoch"] = int(epoch)
                state["bad_epochs"] = 0
                save_best_checkpoint(
                    paths, model=model, epoch=epoch, monitor=metrics,
                    settings=settings, provenance=provenance,
                )
            else:
                state["bad_epochs"] = int(state["bad_epochs"]) + 1
            row = {
                "epoch": int(epoch), "train_loss": float(train_loss),
                **{f"monitor_{name}": float(value) for name, value in metrics.items()},
                "best_epoch": int(state["best_epoch"]),
                "bad_epochs": int(state["bad_epochs"]),
            }
            state["history"] = [*list(state["history"]), row]
            state["epoch_next"] = int(epoch) + 1
            write_history(paths, state["history"])
            save_resume_checkpoint(
                paths, model=model, optimizer=optimizer, scaler=scaler,
                settings=settings, provenance=provenance, training_state=state,
                include_cuda=device.type == "cuda",
            )
        captured = [str(item.message) for item in emitted]
    append_determinism_warnings(paths, captured)
    if int(state["best_epoch"]) < 1 or not paths.best.is_file():
        raise RuntimeError(f"V2 {component} produced no best monitor-selected checkpoint")
    write_stage_completion(
        paths, context=context, best_epoch=int(state["best_epoch"]),
        settings=settings, provenance=provenance,
    )
    return dict(state)


class B1EHRDataset(Dataset):
    """Read EHR tensors directly from one already-validated B1 role cache."""

    def __init__(self, arrays: Mapping[str, np.ndarray]) -> None:
        self.arrays = arrays
        self.lengths = np.asarray(arrays["ehr_lengths"], dtype=np.int64)
        self.labels = np.asarray(arrays["label"], dtype=np.float32)
        self.stay_ids = np.asarray(arrays["stay_id"]).astype(str)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        length = int(self.lengths[index])
        sample = {
            "times": torch.as_tensor(self.arrays["ehr_times"][index, :length], dtype=torch.float32),
            "values": torch.as_tensor(self.arrays["ehr_values"][index, :length], dtype=torch.float32),
            "categories": torch.as_tensor(
                self.arrays["ehr_categories"][index, :length], dtype=torch.long,
            ),
            "mask": torch.as_tensor(self.arrays["ehr_mask"][index, :length], dtype=torch.float32),
            "delta": torch.as_tensor(self.arrays["ehr_delta"][index, :length], dtype=torch.float32),
        }
        return sample, torch.tensor(float(self.labels[index])), str(self.stay_ids[index])


def b1_ehr_collate(samples: Sequence[tuple[Mapping[str, torch.Tensor], torch.Tensor, str]]):
    lengths = torch.tensor([len(sample[0]["times"]) for sample in samples], dtype=torch.long)
    batch_size, maximum = len(samples), int(lengths.max())
    variables = int(samples[0][0]["values"].shape[1])
    ehr = {
        "times": torch.zeros(batch_size, maximum, dtype=torch.float32),
        "values": torch.zeros(batch_size, maximum, variables, dtype=torch.float32),
        "categories": torch.zeros(batch_size, maximum, variables, dtype=torch.long),
        "mask": torch.zeros(batch_size, maximum, variables, dtype=torch.float32),
        "delta": torch.zeros(batch_size, maximum, variables, dtype=torch.float32),
        "lengths": lengths,
    }
    labels: list[torch.Tensor] = []
    stay_ids: list[str] = []
    for row, (sample, label, stay_id) in enumerate(samples):
        length = int(lengths[row])
        for name in ("times", "values", "categories", "mask", "delta"):
            ehr[name][row, :length] = sample[name]
        labels.append(label)
        stay_ids.append(stay_id)
    return ehr, torch.stack(labels).float(), stay_ids


class B1ImageDataset(Dataset):
    """Load CXR pixels named by one validated B1 role cache."""

    def __init__(self, arrays: Mapping[str, np.ndarray], *, augment: bool) -> None:
        from torchvision import transforms

        self.paths = np.asarray(arrays["cxr_path"]).astype(str)
        self.labels = np.asarray(arrays["label"], dtype=np.float32)
        self.stay_ids = np.asarray(arrays["stay_id"]).astype(str)
        steps: list[Any] = [transforms.Resize(256)]
        if augment:
            steps.append(transforms.RandomAffine(7, translate=(0.025, 0.025), scale=(0.97, 1.03)))
        steps.extend((
            transforms.CenterCrop(224), transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ))
        self.transform = transforms.Compose(steps)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        with Image.open(self.paths[index]) as source:
            image = self.transform(source.convert("RGB"))
        return image, torch.tensor(float(self.labels[index])), str(self.stay_ids[index])


class B1PairedDataset(Dataset):
    def __init__(self, arrays: Mapping[str, np.ndarray]) -> None:
        self.ehr = B1EHRDataset(arrays)
        self.images = B1ImageDataset(arrays, augment=False)
        self.ages = np.asarray(arrays["cxr_age"], dtype=np.float32)
        self.subject_ids = np.asarray(arrays["subject_id"]).astype(str)

    def __len__(self) -> int:
        return len(self.ehr)

    def __getitem__(self, index: int):
        event, label, stay_id = self.ehr[index]
        image, image_label, image_stay = self.images[index]
        if image_stay != stay_id or float(image_label) != float(label):
            raise ValueError("B1 paired EHR/CXR order or label mismatch")
        return event, image, float(self.ages[index]), label, stay_id, self.subject_ids[index]


def b1_paired_collate(samples):
    events, images, ages, labels, stay_ids, subject_ids = zip(*samples)
    ehr, collated_labels, collated_stays = b1_ehr_collate([
        (event, label, stay_id) for event, label, stay_id in zip(events, labels, stay_ids)
    ])
    return (
        ehr, torch.stack(images), torch.tensor(ages, dtype=torch.float32),
        collated_labels, collated_stays, list(subject_ids),
    )


def _move_to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, Mapping):
        return {name: _move_to_device(item, device) for name, item in value.items()}
    if torch.is_tensor(value):
        return value.to(device, non_blocking=device.type == "cuda")
    return value


def _ehr_observation_quality(ehr: Mapping[str, torch.Tensor], index: int) -> np.ndarray:
    length = int(ehr["lengths"][index])
    mask = ehr["mask"][index, :length].detach().cpu().float().numpy()
    times = ehr["times"][index, :length].detach().cpu().float().numpy()
    observed = mask.max(axis=0).astype(bool)
    last_ages = []
    for variable in range(mask.shape[1]):
        values = times[mask[:, variable] > 0.5]
        last_ages.append(48.0 - values[-1] if len(values) else 48.0)
    gaps = np.diff(np.r_[0.0, times, 48.0])
    return np.asarray([
        np.log1p(int(mask.sum())) / np.log1p(1500),
        1.0 - observed.mean(),
        np.median(last_ages) / 48.0,
        gaps.max() / 48.0,
        mask.mean(),
    ], dtype=np.float32)


@torch.inference_mode()
def extract_representation_arrays(
    *,
    ehr_model: nn.Module,
    cxr_model: nn.Module,
    loader: Any,
    b1_arrays: Mapping[str, np.ndarray],
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Extract model representations while copying, never recomputing, B1 features."""
    ehr_model.requires_grad_(False).to(device).eval()
    cxr_model.requires_grad_(False).to(device).eval()
    output: dict[str, list[np.ndarray]] = {name: [] for name in (
        "ehr_at_48", "ehr_at_cxr", "cxr", "cxr_age", "cxr_hour",
        "anchor_valid", "ehr_quality", "cxr_prediction_entropy",
        "label", "stay_id", "subject_id",
    )}
    for ehr_cpu, images, ages, labels, stay_ids, subject_ids in loader:
        quality = np.stack([
            _ehr_observation_quality(ehr_cpu, index) for index in range(len(labels))
        ])
        ehr = _move_to_device(ehr_cpu, device)
        images = images.to(device)
        ages = ages.to(device)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            final, sequence = ehr_model.encoder(ehr, return_sequence=True)
            visual = cxr_model.encoder(images)
        cxr_hour = 48.0 - ages
        valid_time = torch.arange(sequence.shape[1], device=device)[None, :] < ehr["lengths"][:, None]
        before = valid_time & (ehr["times"] <= cxr_hour[:, None] + 1e-6)
        anchor_index = before.long().sum(1) - 1
        valid = anchor_index >= 0
        anchor = sequence[
            torch.arange(len(labels), device=device), anchor_index.clamp(min=0)
        ].float()
        anchor[~valid] = 0.0
        logits = cxr_model.head(visual.float()).reshape(-1)
        probability = torch.sigmoid(logits).clamp(1e-7, 1.0 - 1e-7)
        entropy = -(
            probability * probability.log() + (1.0 - probability) * (1.0 - probability).log()
        ) / math.log(2.0)
        values = {
            "ehr_at_48": final.float().cpu().numpy(),
            "ehr_at_cxr": anchor.cpu().numpy(),
            "cxr": visual.float().cpu().numpy(),
            "cxr_age": ages.float().cpu().numpy(),
            "cxr_hour": cxr_hour.float().cpu().numpy(),
            "anchor_valid": valid.float().cpu().numpy(),
            "ehr_quality": quality,
            "cxr_prediction_entropy": entropy.float().cpu().numpy(),
            "label": labels.detach().cpu().numpy().astype(np.int64),
            "stay_id": np.asarray(stay_ids, dtype=str),
            "subject_id": np.asarray(subject_ids, dtype=str),
        }
        for name, value in values.items():
            output[name].append(value)
    if not output["label"]:
        raise RuntimeError("V2 representation loader yielded no batches")
    arrays = {name: np.concatenate(parts) for name, parts in output.items()}
    for identity in ("stay_id", "subject_id", "label"):
        if not np.array_equal(np.asarray(arrays[identity]).astype(str),
                              np.asarray(b1_arrays[identity]).astype(str)):
            raise ValueError(f"V2 representation {identity} alignment differs from B1 context")
    for name in B1_RELIABILITY_FIELDS:
        if name not in b1_arrays:
            raise ValueError(f"B1 context lacks required reliability field: {name}")
        arrays[name] = np.asarray(b1_arrays[name]).copy()
    return arrays


def validate_representation_arrays(
    arrays: Mapping[str, np.ndarray], context: Any, *, role: str,
) -> None:
    if role not in ROLES:
        raise ValueError(f"unsupported V2 representation role: {role}")
    required = {
        "stay_id", "subject_id", "label", "ehr_at_48", "ehr_at_cxr", "cxr",
        "cxr_hour", "cxr_age", "anchor_valid", "ehr_quality",
        "cxr_prediction_entropy", *B1_RELIABILITY_FIELDS,
    }
    missing = required - set(arrays)
    if missing:
        raise ValueError(f"V2 representation cache missing fields: {sorted(missing)}")
    if "cxr_entropy" in arrays:
        raise ValueError("legacy cxr_entropy must not replace cxr_prediction_entropy")
    frame = context.protocol.manifest.loc[
        context.protocol.manifest.role.eq(role)
    ].reset_index(drop=True)
    n = len(frame)
    if np.asarray(arrays["stay_id"]).astype(str).tolist() != frame.stay_id.astype(str).tolist():
        raise ValueError("V2 representation stay order differs from role manifest")
    if np.asarray(arrays["subject_id"]).astype(str).tolist() != frame.subject_id.astype(str).tolist():
        raise ValueError("V2 representation subject order differs from role manifest")
    if not np.array_equal(np.asarray(arrays["label"], dtype=np.int64), frame.label.to_numpy(np.int64)):
        raise ValueError("V2 representation labels differ from role manifest")
    expected_shapes = {
        "ehr_at_48": (n, 128), "ehr_at_cxr": (n, 128), "cxr": (n, 512),
        "ehr_quality": (n, 5),
    }
    for name, shape in expected_shapes.items():
        if np.asarray(arrays[name]).shape != shape:
            raise ValueError(f"V2 representation {name} shape mismatch")
    if not np.allclose(np.asarray(arrays["cxr_age"], float), frame.cxr_age.to_numpy(float), atol=1e-4):
        raise ValueError("V2 representation image age differs from role manifest")
    if not np.allclose(np.asarray(arrays["cxr_hour"], float), frame.cxr_hour.to_numpy(float), atol=1e-4):
        raise ValueError("V2 representation CXR hour differs from role manifest")
    for name in required:
        value = np.asarray(arrays[name])
        if len(value) != n:
            raise ValueError(f"V2 representation {name} length mismatch")
        if value.dtype.kind in "fci" and not np.isfinite(value).all():
            raise ValueError(f"V2 representation {name} contains non-finite values")


def _representation_paths(context: Any, role: str) -> tuple[Path, Path]:
    root = Path(context.root) / "b2" / "representations"
    path = root / f"{role}.npz"
    return path, path.with_suffix(".complete.json")


def _atomic_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as destination:
        np.savez_compressed(destination, **{name: np.asarray(value) for name, value in arrays.items()})
    os.replace(temporary, path)


def save_representation_cache(
    context: Any, *, role: str, arrays: Mapping[str, np.ndarray],
) -> Path:
    validate_representation_arrays(arrays, context, role=role)
    path, sidecar_path = _representation_paths(context, role)
    if path.exists() or sidecar_path.exists():
        raise FileExistsError(f"V2 representation cache already exists: {path}")
    ehr = read_completed_checkpoint(context, component="ehr_encoder", supervised=True)
    cxr = read_completed_checkpoint(context, component="cxr_encoder", supervised=True)
    contract = representation_cache_contract(
        context, role=role,
        ehr_provenance=ehr["provenance"], cxr_provenance=cxr["provenance"],
    )
    from p4.v2_artifacts import stage_paths as _stage_paths
    ehr_path = _stage_paths(context, "ehr_encoder").best
    cxr_path = _stage_paths(context, "cxr_encoder").best
    b1_path = Path(context.cache_paths[role])
    _atomic_npz(path, arrays)
    atomic_json({
        "status": "complete",
        "representation_cache_version": REPRESENTATION_CACHE_VERSION,
        **contract,
        "feature_versions": dict(context.feature_versions),
        "context_resolved_config_hash": context.metadata.get("resolved_config_hash"),
        "environment": environment_metadata(),
        "ehr_checkpoint_sha256": file_sha256(ehr_path),
        "cxr_checkpoint_sha256": file_sha256(cxr_path),
        "b1_context_sha256": file_sha256(b1_path),
        "cache_sha256": file_sha256(path),
        "contains_patient_identifiers": True,
        "publication_safe": False,
    }, sidecar_path)
    return path


def load_representation_cache(context: Any, *, role: str) -> dict[str, np.ndarray]:
    path, sidecar_path = _representation_paths(context, role)
    if not path.is_file() or not sidecar_path.is_file():
        raise FileNotFoundError(f"V2 representation stage is incomplete for role {role}")
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    if sidecar.get("status") != "complete" or sidecar.get(
        "representation_cache_version"
    ) != REPRESENTATION_CACHE_VERSION:
        raise ValueError("V2 representation completion marker is incompatible")
    ehr = read_completed_checkpoint(context, component="ehr_encoder", supervised=True)
    cxr = read_completed_checkpoint(context, component="cxr_encoder", supervised=True)
    expected = representation_cache_contract(
        context, role=role,
        ehr_provenance=ehr["provenance"], cxr_provenance=cxr["provenance"],
    )
    if any(sidecar.get(name) != value for name, value in expected.items()):
        raise ValueError("V2 representation provenance mismatch")
    from p4.v2_artifacts import stage_paths as _stage_paths
    hashes = {
        "ehr_checkpoint_sha256": file_sha256(_stage_paths(context, "ehr_encoder").best),
        "cxr_checkpoint_sha256": file_sha256(_stage_paths(context, "cxr_encoder").best),
        "b1_context_sha256": file_sha256(context.cache_paths[role]),
        "cache_sha256": file_sha256(path),
    }
    for name, value in hashes.items():
        if sidecar.get(name) != value:
            raise ValueError(f"V2 representation {name} hash mismatch")
    if sidecar.get("feature_versions") != dict(context.feature_versions):
        raise ValueError("V2 representation feature version mismatch")
    if sidecar.get("context_resolved_config_hash") != context.metadata.get(
        "resolved_config_hash"
    ):
        raise ValueError("V2 representation resolved configuration mismatch")
    with np.load(path, allow_pickle=False) as source:
        arrays = {name: np.asarray(source[name]).copy() for name in source.files}
    validate_representation_arrays(arrays, context, role=role)
    return arrays


def run_temporal_alignment(
    context: Any,
    *,
    device: torch.device,
    seed: int,
    epochs: int,
    patience: int,
    batch_size: int,
    learning_rate: float,
    resume: bool,
) -> dict[str, Any]:
    """Fit V2 alignment on fit anchors and select only on monitor anchors."""
    if min(epochs, patience) < 1 or batch_size < 2 or learning_rate <= 0:
        raise ValueError("V2 alignment training settings must be positive")
    configure_reproducibility(seed, device=device)

    representations: dict[str, dict[str, np.ndarray]] = {}
    metadata: dict[str, dict[str, Any]] = {}
    for role in ROLES:
        representations[role] = load_representation_cache(context, role=role)
        _, marker = _representation_paths(context, role)
        metadata[role] = json.loads(marker.read_text(encoding="utf-8"))
    contract = alignment_training_contract(context, metadata)

    fit_valid = representations["fit"]["anchor_valid"].astype(bool)
    monitor_valid = representations["monitor"]["anchor_valid"].astype(bool)
    effective_batch_size, drop_last = alignment_batch_plan(
        valid_anchor_count=int(fit_valid.sum()), requested_batch_size=batch_size,
    )
    if int(monitor_valid.sum()) < 2:
        raise ValueError("too few V2 monitor alignment pairs")

    fit_dataset = TensorDataset(
        torch.tensor(representations["fit"]["ehr_at_cxr"][fit_valid], dtype=torch.float32),
        torch.tensor(representations["fit"]["cxr"][fit_valid], dtype=torch.float32),
    )
    sampler = EpochRandomSampler(fit_dataset, seed=seed)
    loader = DataLoader(
        fit_dataset, batch_size=effective_batch_size, sampler=sampler,
        drop_last=drop_last, num_workers=0,
    )
    monitor_ehr = torch.tensor(
        representations["monitor"]["ehr_at_cxr"][monitor_valid],
        dtype=torch.float32, device=device,
    )
    monitor_cxr = torch.tensor(
        representations["monitor"]["cxr"][monitor_valid],
        dtype=torch.float32, device=device,
    )

    model = AlignmentProjectors().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    provenance = checkpoint_provenance(
        context.protocol,
        component="temporal_alignment",
        fitted_subject_ids=context.protocol.subjects("fit"),
        label_trained_subject_ids=[],
        selection_subject_ids=context.protocol.subjects("monitor"),
        initialization={
            "kind": "random", "uses_development_labels": False, "patient_overlap": "none",
        },
    )
    provenance["encoder_checkpoint_hashes"] = {
        "ehr": file_sha256(stage_paths(context, "ehr_encoder").best),
        "cxr": file_sha256(stage_paths(context, "cxr_encoder").best),
    }
    provenance["representation_contract_hashes"] = contract["representation_contract_hashes"]
    settings = {
        "protocol_version": PROTOCOL_VERSION,
        "split_fingerprint": context.protocol.fingerprint,
        "context_transform_hash": context.transform_hash,
        "resolved_config_hash": context.metadata.get("resolved_config_hash"),
        "source_hashes": dict(context.metadata.get("source_hashes", {})),
        "feature_versions": dict(context.feature_versions),
        "environment": environment_metadata(),
        "component": "temporal_alignment",
        "seed": int(seed), "epochs": int(epochs), "patience": int(patience),
        "requested_batch_size": int(batch_size),
        "effective_batch_size": int(effective_batch_size),
        "learning_rate": float(learning_rate), "device": str(device),
        "fit_role": "fit", "selection_role": "monitor",
        "development_use": "representation_compatibility_only",
        "exact_gpu_reproducibility_claimed": False,
    }
    paths = stage_paths(context, "temporal_alignment")
    guard_resumable_stage(paths, resume=resume)
    state = {
        "epoch_next": 1, "bad_epochs": 0, "best_monitor_loss": float("inf"),
        "best_epoch": 0, "history": [],
    }
    if resume:
        state = restore_resume_checkpoint(
            paths, model=model, optimizer=optimizer, scaler=None,
            expected_settings=settings, expected_provenance=provenance,
            protocol=context.protocol, component="temporal_alignment",
            supervised=False, device=device,
        )

    captured: list[str] = []
    with warnings.catch_warnings(record=True) as emitted:
        warnings.simplefilter("always")
        for epoch in range(int(state["epoch_next"]), epochs + 1):
            if int(state["bad_epochs"]) >= patience:
                break
            sampler.set_epoch(epoch)
            model.train()
            losses: list[float] = []
            for ehr, cxr in loader:
                optimizer.zero_grad(set_to_none=True)
                loss = _alignment_loss(model, ehr.to(device), cxr.to(device))
                if not torch.isfinite(loss) or float(loss.detach()) < 0.0:
                    raise RuntimeError("V2 temporal-alignment loss is invalid")
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                losses.append(float(loss.detach().cpu()))
            if not losses:
                raise RuntimeError("V2 temporal alignment yielded a zero-batch epoch")
            model.eval()
            with torch.inference_mode():
                monitor_loss = float(_alignment_loss(model, monitor_ehr, monitor_cxr).cpu())
            if not np.isfinite(monitor_loss) or monitor_loss < 0.0:
                raise RuntimeError("V2 monitor temporal-alignment loss is invalid")
            if monitor_loss < float(state["best_monitor_loss"]) - 1e-6:
                state["best_monitor_loss"] = monitor_loss
                state["best_epoch"] = int(epoch)
                state["bad_epochs"] = 0
                save_best_checkpoint(
                    paths, model=model, epoch=epoch, monitor={"loss": monitor_loss},
                    settings=settings, provenance=provenance,
                )
            else:
                state["bad_epochs"] = int(state["bad_epochs"]) + 1
            row = {
                "epoch": int(epoch), "train_loss": float(np.mean(losses)),
                "monitor_loss": monitor_loss, "best_epoch": int(state["best_epoch"]),
                "bad_epochs": int(state["bad_epochs"]),
            }
            state["history"] = [*list(state["history"]), row]
            state["epoch_next"] = int(epoch) + 1
            write_history(paths, state["history"])
            save_resume_checkpoint(
                paths, model=model, optimizer=optimizer, scaler=None,
                settings=settings, provenance=provenance, training_state=state,
                include_cuda=device.type == "cuda",
            )
        captured = [str(item.message) for item in emitted]
    append_determinism_warnings(paths, captured)
    if int(state["best_epoch"]) < 1 or not paths.best.is_file():
        raise RuntimeError("V2 temporal alignment produced no monitor-selected checkpoint")
    write_stage_completion(
        paths, context=context, best_epoch=int(state["best_epoch"]),
        settings=settings, provenance=provenance,
    )
    return dict(state)


def _require_context(args: argparse.Namespace, *, allowed_root: str | Path | None = None):
    return require_v2_prepared_context(
        args.context_root, allowed_root=allowed_root,
        source_artifact_root=args.artifact_root,
    )


def _device(name: str) -> torch.device:
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return device


def train_encoder_command(
    args: argparse.Namespace, *, allowed_root: str | Path | None = None,
) -> dict[str, Any]:
    context = _require_context(args, allowed_root=allowed_root)
    device = _device(args.device)
    fit_arrays = load_b1_context_cache(context.cache_paths["fit"], context=context, role="fit")
    monitor_arrays = load_b1_context_cache(
        context.cache_paths["monitor"], context=context, role="monitor",
    )
    if args.model == "ehr":
        preprocessor = json.loads(
            (context.root / "transforms" / "ehr_preprocessor.json").read_text(encoding="utf-8")
        )
        model = construct_seeded_model(
            seed=args.seed, device=device,
            factory=lambda: EHRMortality(preprocessor["categorical_vocab"]),
        )
        fit_dataset: Dataset = B1EHRDataset(fit_arrays)
        monitor_dataset: Dataset = B1EHRDataset(monitor_arrays)
        collate = b1_ehr_collate
        initialization = {
            "kind": "random", "uses_development_labels": False, "patient_overlap": "none",
        }

        def forward(batch, active_model, active_device):
            return active_model(_move_to_device(batch[0], active_device))

        component = "ehr_encoder"
    else:
        if args.batch_size != 1:
            raise ValueError("V2 CXR training requires batch size 1 for the 4 GB profile")
        verified: dict[str, str] = {}
        checkpoint: str | None = None
        if args.cxr_init == "imagenet":
            if not args.imagenet_checkpoint:
                raise ValueError("verified ImageNet initialization requires --imagenet-checkpoint")
            verified = verified_imagenet_resnet34(args.imagenet_checkpoint)
            checkpoint = args.imagenet_checkpoint
        model = construct_seeded_model(
            seed=args.seed, device=device, factory=lambda: CXRMortality(checkpoint),
        )
        fit_dataset = B1ImageDataset(fit_arrays, augment=True)
        monitor_dataset = B1ImageDataset(monitor_arrays, augment=False)
        collate = None
        initialization = {
            "kind": "imagenet_resnet34" if checkpoint else "random",
            "uses_development_labels": False, "patient_overlap": "none",
            "source": verified.get("source"),
            "source_sha256": verified.get("source_sha256"),
            "source_url": verified.get("source_url"),
        }

        def forward(batch, active_model, active_device):
            return active_model(batch[0].to(active_device, non_blocking=active_device.type == "cuda"))

        component = "cxr_encoder"
    sampler = EpochRandomSampler(fit_dataset, seed=args.seed)
    fit_loader = DataLoader(
        fit_dataset, batch_size=args.batch_size, sampler=sampler, collate_fn=collate,
        num_workers=0, pin_memory=device.type == "cuda",
    )
    monitor_loader = DataLoader(
        monitor_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate,
        num_workers=0, pin_memory=device.type == "cuda",
    )
    learning_rate = args.learning_rate
    if learning_rate is None:
        learning_rate = 3e-4 if args.model == "ehr" else 2e-5
    return run_supervised_encoder_training(
        context, component=component, model=model,
        fit_loader=fit_loader, monitor_loader=monitor_loader,
        fit_labels=np.asarray(fit_arrays["label"], dtype=np.int64),
        initialization=initialization, forward=forward, device=device,
        seed=args.seed, epochs=args.epochs, patience=args.patience,
        accumulation_steps=args.accumulation_steps, learning_rate=learning_rate,
        resume=args.resume, use_amp=device.type == "cuda" and not args.no_amp,
        freeze_batchnorm=args.freeze_batchnorm,
    )


def cache_representations_command(
    args: argparse.Namespace, *, allowed_root: str | Path | None = None,
) -> dict[str, Any]:
    context = _require_context(args, allowed_root=allowed_root)
    device = _device(args.device)
    configure_reproducibility(args.seed, device=device)
    preprocessor = json.loads(
        (context.root / "transforms" / "ehr_preprocessor.json").read_text(encoding="utf-8")
    )
    ehr = EHRMortality(preprocessor["categorical_vocab"])
    cxr = CXRMortality(None)
    load_completed_checkpoint(
        context, component="ehr_encoder", model=ehr, supervised=True,
    )
    load_completed_checkpoint(
        context, component="cxr_encoder", model=cxr, supervised=True,
    )
    arrays = load_b1_context_cache(
        context.cache_paths[args.role], context=context, role=args.role,
    )
    loader = DataLoader(
        B1PairedDataset(arrays), batch_size=args.batch_size, shuffle=False,
        collate_fn=b1_paired_collate, num_workers=0, pin_memory=device.type == "cuda",
    )
    representations = extract_representation_arrays(
        ehr_model=ehr, cxr_model=cxr, loader=loader, b1_arrays=arrays, device=device,
    )
    output = save_representation_cache(context, role=args.role, arrays=representations)
    return {"status": "complete", "role": args.role, "cache": str(output)}


def train_alignment_command(
    args: argparse.Namespace, *, allowed_root: str | Path | None = None,
) -> dict[str, Any]:
    context = _require_context(args, allowed_root=allowed_root)
    return run_temporal_alignment(
        context, device=_device(args.device), seed=args.seed,
        epochs=args.epochs, patience=args.patience, batch_size=args.batch_size,
        learning_rate=args.learning_rate, resume=args.resume,
    )


def verify_completion_command(
    args: argparse.Namespace, *, allowed_root: str | Path | None = None,
) -> dict[str, Any]:
    context = _require_context(args, allowed_root=allowed_root)
    requested = (
        ["context", "ehr", "cxr", "representations", "alignment"]
        if args.stage == "all" else [args.stage]
    )
    verified: list[str] = []
    role_counts: dict[str, int] = {}
    for stage in requested:
        if stage == "context":
            verified.append(stage)
        elif stage in {"ehr", "cxr"}:
            read_completed_checkpoint(
                context, component=f"{stage}_encoder", supervised=True,
            )
            verified.append(stage)
        elif stage == "representations":
            for role in ROLES:
                role_counts[role] = len(load_representation_cache(context, role=role)["label"])
            verified.append(stage)
        elif stage == "alignment":
            read_completed_checkpoint(
                context, component="temporal_alignment", supervised=False,
            )
            verified.append(stage)
    summary = {
        "status": "complete", "verified": verified,
        "protocol_version": PROTOCOL_VERSION,
        "split_fingerprint": context.protocol.fingerprint,
        "role_counts": role_counts,
        "historical_validation_accessed": False,
        "historical_test_accessed": False,
    }
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return summary


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    subparsers = parser.add_subparsers(dest="command", required=True)

    encoder = subparsers.add_parser("train-encoder", allow_abbrev=False)
    encoder.add_argument("--context-root", required=True)
    encoder.add_argument("--artifact-root", required=True)
    encoder.add_argument("--model", choices=("ehr", "cxr"), required=True)
    encoder.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    encoder.add_argument("--seed", type=int, default=42)
    encoder.add_argument("--epochs", type=int, default=50)
    encoder.add_argument("--patience", type=int, default=8)
    encoder.add_argument("--batch-size", type=int)
    encoder.add_argument("--accumulation-steps", type=int, default=8)
    encoder.add_argument("--learning-rate", type=float)
    encoder.add_argument("--cxr-init", choices=("random", "imagenet"), default="random")
    encoder.add_argument("--imagenet-checkpoint")
    encoder.add_argument(
        "--freeze-batchnorm", action=argparse.BooleanOptionalAction, default=True,
    )
    encoder.add_argument("--no-amp", action="store_true")
    encoder.add_argument("--resume", action="store_true")

    cache = subparsers.add_parser("cache-representations", allow_abbrev=False)
    cache.add_argument("--context-root", required=True)
    cache.add_argument("--artifact-root", required=True)
    cache.add_argument("--role", choices=ROLES, required=True)
    cache.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    cache.add_argument("--batch-size", type=int, default=1)
    cache.add_argument("--seed", type=int, default=42)

    alignment = subparsers.add_parser("train-alignment", allow_abbrev=False)
    alignment.add_argument("--context-root", required=True)
    alignment.add_argument("--artifact-root", required=True)
    alignment.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    alignment.add_argument("--seed", type=int, default=42)
    alignment.add_argument("--epochs", type=int, default=50)
    alignment.add_argument("--patience", type=int, default=8)
    alignment.add_argument("--batch-size", type=int, default=128)
    alignment.add_argument("--learning-rate", type=float, default=1e-3)
    alignment.add_argument("--resume", action="store_true")

    verify = subparsers.add_parser("verify-completion", allow_abbrev=False)
    verify.add_argument("--context-root", required=True)
    verify.add_argument("--artifact-root", required=True)
    verify.add_argument(
        "--stage", choices=("context", "ehr", "cxr", "representations", "alignment", "all"),
        default="all",
    )

    args = parser.parse_args(argv)
    if args.command == "train-encoder" and args.batch_size is None:
        args.batch_size = 1 if args.model == "cxr" else 16
    numeric = [
        getattr(args, name) for name in (
            "batch_size", "epochs", "patience", "accumulation_steps",
        ) if hasattr(args, name)
    ]
    if any(value < 1 for value in numeric):
        parser.error("batch, epoch, patience, and accumulation values must be positive")
    if hasattr(args, "learning_rate") and args.learning_rate is not None and args.learning_rate <= 0:
        parser.error("learning rate must be positive")
    if args.command == "train-encoder" and args.model == "ehr" and (
        args.cxr_init != "random" or args.imagenet_checkpoint is not None
    ):
        parser.error("CXR initialization arguments are invalid for the EHR encoder")
    if args.command == "train-encoder" and args.model == "cxr" and not args.freeze_batchnorm:
        parser.error("CXR microbatch training requires frozen BatchNorm running statistics")
    return args


def main(
    argv: list[str] | None = None, *, allowed_root: str | Path | None = None,
) -> dict[str, Any]:
    args = parse_arguments(argv)
    commands = {
        "train-encoder": train_encoder_command,
        "cache-representations": cache_representations_command,
        "train-alignment": train_alignment_command,
        "verify-completion": verify_completion_command,
    }
    return commands[args.command](args, allowed_root=allowed_root)


if __name__ == "__main__":
    main()
