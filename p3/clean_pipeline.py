"""Leakage-free staged P3 development pipeline.

The outer development subjects are assigned before preprocessing or supervised
encoder fitting.  No command in this module accepts P1R validation/test rows.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, TensorDataset

from p1r.ehr import build_stay, fit_preprocessor
from p3.checkpointing import (
    atomic_json, atomic_torch_save, capture_rng_state, resolve_p3_output_dir,
)
from p3.clean_protocol import (
    PROTOCOL_VERSION, ROLES, CleanSplit, assert_checkpoint_provenance,
    checkpoint_provenance, load_clean_split, make_clean_split,
    preprocessor_fit_manifest, save_clean_split, subject_hash,
)
from p3.data import FEATURE_FIELDS, validate_corrected_artifact_root
from p3.datasets import EpochRandomSampler, raw_paired_collate
from p3.metrics import binary_metrics
from p3.models import (
    CorrectedSafeTRCG, FrozenMLPFusionModel, SelectiveEncoderMLPFusionModel,
    parameter_counts, safe_trcg_loss,
)
from p3.train import mlp_loss, move_to_device, seed_everything
from src.models.trcg_encoders import CXRMortality, EHRMortality


CLEAN_CHECKPOINT_VERSION = "p3-clean-checkpoint-v1"
TORCHVISION_RESNET34_SHA256_PREFIX = "b627a593"


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verified_imagenet_resnet34(path: str | Path) -> dict[str, str]:
    source = Path(path).expanduser().resolve()
    digest = _sha256_file(source)
    if not digest.startswith(TORCHVISION_RESNET34_SHA256_PREFIX):
        raise ValueError(
            "ImageNet ResNet-34 SHA-256 does not match torchvision "
            f"IMAGENET1K_V1 ({TORCHVISION_RESNET34_SHA256_PREFIX}...)"
        )
    return {
        "source": str(source), "source_sha256": digest,
        "source_url": "https://download.pytorch.org/models/resnet34-b627a593.pth",
    }


def guard_resumable_stage(complete: Path, last: Path, *, resume: bool) -> None:
    if complete.exists():
        raise FileExistsError(f"completed clean P3 stage is immutable: {complete}")
    if resume and not last.is_file():
        raise FileNotFoundError(f"resume requested but checkpoint is missing: {last}")
    if not resume and last.exists():
        raise FileExistsError(f"clean P3 stage already started; use --resume: {last}")


def _atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temporary, path)


def _atomic_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def _positive_weight(labels: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=np.int64)
    positive = int(labels.sum())
    negative = int(len(labels) - positive)
    if positive <= 0 or negative <= 0:
        raise ValueError("clean P3 fit role must contain both outcome classes")
    return float(negative / positive)


def _role_frame(protocol: CleanSplit, role: str) -> pd.DataFrame:
    if role not in ROLES:
        raise ValueError(f"unknown clean P3 role: {role}")
    frame = protocol.manifest.loc[protocol.manifest.role.eq(role)].copy()
    if frame.empty:
        raise ValueError(f"clean P3 role is empty: {role}")
    return frame.reset_index(drop=True)


def _load_preprocessor(clean_root: Path, protocol: CleanSplit) -> dict[str, Any]:
    payload = json.loads((clean_root / "cache" / "ehr_preprocessor.json").read_text("utf-8"))
    if payload.get("clean_protocol_version") != PROTOCOL_VERSION:
        raise ValueError("clean P3 preprocessor version mismatch")
    if payload.get("split_fingerprint") != protocol.fingerprint:
        raise ValueError("clean P3 preprocessor split fingerprint mismatch")
    if payload.get("fit_subject_hash") != subject_hash(protocol.inner_training_subjects):
        raise ValueError("clean P3 preprocessor fit subjects mismatch")
    return payload


def prepare_clean_artifacts(args: argparse.Namespace) -> None:
    artifact_root = validate_corrected_artifact_root(args.artifact_root)
    source_manifest = artifact_root / "cache" / "trcg_manifest.csv"
    source_manifest_sha256 = _sha256_file(source_manifest)
    clean_root = resolve_p3_output_dir(args.clean_root)
    protocol_path = clean_root / "protocol.json"
    if protocol_path.exists():
        protocol = load_clean_split(clean_root)
        expected = {
            "seed": args.seed, "split_seed": args.split_seed,
            "outer_folds": args.outer_folds, "outer_fold": args.outer_fold,
            "monitor_folds": args.monitor_folds, "monitor_fold": args.monitor_fold,
        }
        if protocol.settings != expected:
            raise ValueError("existing clean protocol settings differ from command")
        required = [clean_root / "cache" / "ehr_preprocessor.json",
                    *(clean_root / "cache" / f"{role}_events.pt" for role in ROLES)]
        if (clean_root / "prepare_complete.json").is_file() and all(path.is_file() for path in required):
            completed = json.loads((clean_root / "prepare_complete.json").read_text("utf-8"))
            if completed.get("source_corrected_manifest_sha256") != source_manifest_sha256:
                raise ValueError("corrected P1R manifest changed after clean protocol preparation")
            print(f"Verified existing complete clean protocol: {clean_root}", flush=True)
            return
        print(f"Resuming incomplete clean preparation: {clean_root}", flush=True)
    else:
        manifest = pd.read_csv(
            source_manifest,
            dtype={"stay_id": str, "subject_id": str},
        )
        manifest = manifest.loc[manifest.split.eq("train")].reset_index(drop=True)
        protocol = make_clean_split(
            manifest, seed=args.seed, split_seed=args.split_seed,
            outer_folds=args.outer_folds, outer_fold=args.outer_fold,
            monitor_folds=args.monitor_folds, monitor_fold=args.monitor_fold,
        )
        save_clean_split(protocol, clean_root)

    fitted = fit_preprocessor(preprocessor_fit_manifest(protocol.manifest))
    fitted.update({
        "clean_protocol_version": PROTOCOL_VERSION,
        "split_fingerprint": protocol.fingerprint,
        "fit_roles": ["fit", "monitor"],
        "fit_subject_hash": subject_hash(protocol.inner_training_subjects),
        "outer_development_used": False,
        "source_corrected_manifest": str(source_manifest),
        "source_corrected_manifest_sha256": source_manifest_sha256,
    })
    atomic_json(fitted, clean_root / "cache" / "ehr_preprocessor.json")
    for role in ROLES:
        samples = [build_stay(row, fitted) for _, row in _role_frame(protocol, role).iterrows()]
        atomic_torch_save({
            "protocol_version": PROTOCOL_VERSION,
            "split_fingerprint": protocol.fingerprint,
            "role": role,
            "samples": samples,
        }, clean_root / "cache" / f"{role}_events.pt")
    atomic_json({
        "status": "complete", "split_fingerprint": protocol.fingerprint,
        "counts": {
            role: int((protocol.manifest.role == role).sum()) for role in ROLES
        },
        "preprocessing_fit_roles": ["fit", "monitor"],
        "outer_development_used_for_preprocessing": False,
        "source_corrected_manifest": str(source_manifest),
        "source_corrected_manifest_sha256": source_manifest_sha256,
    }, clean_root / "prepare_complete.json")


def _load_events(clean_root: Path, protocol: CleanSplit, role: str) -> list[dict[str, Any]]:
    payload = torch.load(
        clean_root / "cache" / f"{role}_events.pt", map_location="cpu", weights_only=False,
    )
    if payload.get("protocol_version") != PROTOCOL_VERSION or payload.get(
        "split_fingerprint"
    ) != protocol.fingerprint or payload.get("role") != role:
        raise ValueError("clean P3 event-cache provenance mismatch")
    expected = _role_frame(protocol, role).stay_id.astype(str).tolist()
    actual = [str(item["stay_id"]) for item in payload["samples"]]
    if actual != expected:
        raise ValueError("clean P3 event-cache stay IDs mismatch")
    return payload["samples"]


def _ehr_collate(samples):
    lengths = torch.tensor([len(sample["times"]) for sample in samples], dtype=torch.long)
    batch_size, max_time, variables = len(samples), int(lengths.max()), 17
    ehr = {
        "values": torch.zeros(batch_size, max_time, variables),
        "categories": torch.zeros(batch_size, max_time, variables, dtype=torch.long),
        "mask": torch.zeros(batch_size, max_time, variables),
        "delta": torch.zeros(batch_size, max_time, variables),
        "times": torch.zeros(batch_size, max_time), "lengths": lengths,
    }
    for row, sample in enumerate(samples):
        length = int(lengths[row])
        times = sample["times"].float()
        if not torch.isfinite(times).all() or torch.any(times < 0) or torch.any(times > 48.00001):
            raise ValueError("clean P3 EHR event outside [0,48]")
        for name in ("values", "categories", "mask", "delta"):
            ehr[name][row, :length] = sample[name]
        ehr["times"][row, :length] = times
    labels = torch.tensor([float(sample["label"]) for sample in samples])
    ids = [str(sample["stay_id"]) for sample in samples]
    return ehr, labels, ids


class _ImageDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, *, augment: bool) -> None:
        from torchvision import transforms
        self.rows = frame.to_dict("records")
        steps: list[Any] = [transforms.Resize(256)]
        if augment:
            steps.append(transforms.RandomAffine(7, translate=(0.025, 0.025), scale=(0.97, 1.03)))
        steps.extend((
            transforms.CenterCrop(224), transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ))
        self.transform = transforms.Compose(steps)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        with Image.open(row["cxr_path"]) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, torch.tensor(float(row["label"])), str(row["stay_id"])


class _PairedDataset(Dataset):
    def __init__(self, clean_root: Path, protocol: CleanSplit, role: str, *, augment: bool) -> None:
        self.frame = _role_frame(protocol, role)
        events = _load_events(clean_root, protocol, role)
        self.events = {str(item["stay_id"]): item for item in events}
        self.images = _ImageDataset(self.frame, augment=augment)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        image, _, stay_id = self.images[index]
        return (
            self.events[stay_id], image, float(row.cxr_age), float(row.label),
            stay_id, str(row.subject_id),
        )


def _paired_collate(samples):
    events, images, ages, labels, stay_ids, subject_ids = zip(*samples)
    ehr, _, _ = _ehr_collate(list(events))
    return (
        ehr, torch.stack(images), torch.tensor(ages, dtype=torch.float32),
        torch.tensor(labels, dtype=torch.float32), list(stay_ids), list(subject_ids),
    )


def accumulated_binary_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    *,
    device: torch.device,
    pos_weight: torch.Tensor,
    accumulation_steps: int,
    forward: Callable[[Any], torch.Tensor],
    scaler,
) -> float:
    if accumulation_steps < 1:
        raise ValueError("accumulation_steps must be positive")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    losses: list[float] = []
    for index, batch in enumerate(loader):
        labels = batch[1].to(device)
        group_start = (index // accumulation_steps) * accumulation_steps
        group_size = min(accumulation_steps, len(loader) - group_start)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = forward(batch)
            raw_loss = F.binary_cross_entropy_with_logits(
                logits.float(), labels.float(), pos_weight=pos_weight,
            )
        if not torch.isfinite(raw_loss) or float(raw_loss.detach()) < 0:
            raise RuntimeError("clean P3 encoder loss is negative or non-finite")
        scaled_loss = raw_loss / group_size
        if scaler is None:
            scaled_loss.backward()
        else:
            scaler.scale(scaled_loss).backward()
        is_boundary = (index + 1) % accumulation_steps == 0 or index + 1 == len(loader)
        if is_boundary:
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
    if not losses:
        raise RuntimeError("clean P3 training loader yielded no batches")
    return float(np.mean(losses))


@torch.inference_mode()
def _evaluate_binary(
    model: nn.Module, loader: DataLoader, *, device: torch.device,
    pos_weight: torch.Tensor, forward: Callable[[Any], torch.Tensor],
) -> dict[str, float]:
    model.eval()
    labels: list[float] = []
    probabilities: list[float] = []
    losses: list[tuple[float, int]] = []
    for batch in loader:
        y = batch[1].to(device)
        logits = forward(batch).float()
        loss = F.binary_cross_entropy_with_logits(logits, y.float(), pos_weight=pos_weight)
        labels.extend(y.cpu().tolist())
        probabilities.extend(torch.sigmoid(logits).cpu().tolist())
        losses.append((float(loss.cpu()), len(y)))
    metrics = binary_metrics(np.asarray(labels), np.asarray(probabilities))
    metrics["loss"] = sum(value * count for value, count in losses) / sum(
        count for _, count in losses
    )
    return metrics


def load_clean_model_checkpoint(
    path: str | Path,
    model: nn.Module,
    protocol: CleanSplit,
    *,
    component: str,
    supervised: bool,
) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("checkpoint_version") != CLEAN_CHECKPOINT_VERSION:
        raise ValueError("unsupported clean P3 checkpoint version")
    provenance = checkpoint.get("provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError("clean P3 checkpoint has no provenance")
    assert_checkpoint_provenance(
        provenance, protocol, component=component, supervised=supervised,
    )
    model.load_state_dict(checkpoint["model"], strict=True)
    return checkpoint


def require_completed_stage(
    clean_root: str | Path, protocol: CleanSplit, *, component: str,
) -> Path:
    """Return a best checkpoint only when its stage completion marker is valid."""
    root = Path(clean_root)
    checkpoint = root / "checkpoints" / f"{component}_best.pt"
    marker = root / "checkpoints" / f"{component}_complete.json"
    if not marker.is_file():
        raise FileNotFoundError(f"clean P3 stage is not complete: {marker}")
    completion = json.loads(marker.read_text("utf-8"))
    if completion.get("status") != "complete" or completion.get("component") != component:
        raise ValueError(f"invalid clean P3 completion marker: {marker}")
    if completion.get("split_fingerprint") != protocol.fingerprint:
        raise ValueError(f"clean P3 completion-marker fingerprint mismatch: {marker}")
    recorded = completion.get("best_checkpoint")
    if not isinstance(recorded, str) or Path(recorded).expanduser().resolve() != checkpoint.resolve():
        raise ValueError(f"clean P3 completion marker names an incompatible checkpoint: {marker}")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"completed clean P3 checkpoint is missing: {checkpoint}")
    return checkpoint


def load_completed_model_checkpoint(
    clean_root: str | Path,
    model: nn.Module,
    protocol: CleanSplit,
    *,
    component: str,
    supervised: bool,
) -> dict[str, Any]:
    checkpoint = require_completed_stage(clean_root, protocol, component=component)
    return load_clean_model_checkpoint(
        checkpoint, model, protocol, component=component, supervised=supervised,
    )


def _restore_stage(
    path: Path, model: nn.Module, optimizer: torch.optim.Optimizer, scaler,
    *, settings: dict[str, Any], provenance: dict[str, Any], device: torch.device,
) -> dict[str, Any]:
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("checkpoint_version") != CLEAN_CHECKPOINT_VERSION:
        raise RuntimeError("unsupported clean P3 resume checkpoint")
    if state.get("settings") != settings or state.get("provenance") != provenance:
        raise RuntimeError("clean P3 resume settings or provenance changed")
    model.load_state_dict(state["model"], strict=True)
    model.to(device)
    optimizer.load_state_dict(state["optimizer"])
    if scaler is not None:
        scaler.load_state_dict(state["scaler"])
    random.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])
    torch.random.set_rng_state(state["torch_rng"])
    if device.type == "cuda" and state["cuda_rng"] is not None:
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    return state


def _save_stage_last(
    path: Path, model: nn.Module, optimizer: torch.optim.Optimizer, scaler,
    *, settings: dict[str, Any], provenance: dict[str, Any], state: dict[str, Any],
) -> None:
    atomic_torch_save({
        "checkpoint_version": CLEAN_CHECKPOINT_VERSION,
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "scaler": None if scaler is None else scaler.state_dict(),
        "settings": settings, "provenance": provenance, **state,
        **capture_rng_state(include_cuda=scaler is not None),
    }, path)


def train_clean_encoder(args: argparse.Namespace) -> None:
    clean_root = resolve_p3_output_dir(args.clean_root)
    protocol = load_clean_split(clean_root)
    preprocessor = _load_preprocessor(clean_root, protocol)
    device = torch.device(args.device)
    seed_everything(args.seed, include_cuda=device.type == "cuda")
    if args.model == "ehr":
        model = EHRMortality(preprocessor["categorical_vocab"])
        fit_dataset = _load_events(clean_root, protocol, "fit")
        monitor_dataset = _load_events(clean_root, protocol, "monitor")
        collate = _ehr_collate
        initialization = {"kind": "random", "uses_development_labels": False,
                          "patient_overlap": "none"}
        forward = lambda batch: model(move_to_device(batch[0], device))
    else:
        imagenet = (
            verified_imagenet_resnet34(args.imagenet_checkpoint)
            if args.cxr_init == "imagenet" else {}
        )
        model = CXRMortality(args.imagenet_checkpoint if args.cxr_init == "imagenet" else None)
        fit_dataset = _ImageDataset(_role_frame(protocol, "fit"), augment=True)
        monitor_dataset = _ImageDataset(_role_frame(protocol, "monitor"), augment=False)
        collate = None
        initialization = {
            "kind": "imagenet_resnet34" if args.cxr_init == "imagenet" else "random",
            "uses_development_labels": False, "patient_overlap": "none",
            "source": imagenet.get("source"), "source_sha256": imagenet.get("source_sha256"),
            "source_url": imagenet.get("source_url"),
        }
        forward = lambda batch: model(batch[0].to(device))
    model.to(device)
    sampler = EpochRandomSampler(fit_dataset, seed=args.seed)
    fit_loader = DataLoader(
        fit_dataset, batch_size=args.batch_size, sampler=sampler, collate_fn=collate,
        num_workers=0, pin_memory=device.type == "cuda",
    )
    monitor_loader = DataLoader(
        monitor_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate,
        num_workers=0, pin_memory=device.type == "cuda",
    )
    fit_labels = _role_frame(protocol, "fit").label.to_numpy(dtype=np.int64)
    pos_weight = torch.tensor(_positive_weight(fit_labels), device=device)
    lr = args.lr if args.lr is not None else (3e-4 if args.model == "ehr" else 2e-5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    component = f"{args.model}_encoder"
    provenance = checkpoint_provenance(
        protocol, component=component, fitted_subject_ids=protocol.subjects("fit"),
        label_trained_subject_ids=protocol.subjects("fit"), initialization=initialization,
        selection_subject_ids=protocol.subjects("monitor"),
    )
    settings = {
        "protocol_version": PROTOCOL_VERSION, "component": component, "seed": args.seed,
        "epochs": args.epochs, "patience": args.patience, "batch_size": args.batch_size,
        "accumulation_steps": args.accumulation_steps, "lr": lr,
        "outer_development_used_for_training_or_selection": False,
    }
    checkpoint_dir = clean_root / "checkpoints"
    last = checkpoint_dir / f"{component}_last.pt"
    best = checkpoint_dir / f"{component}_best.pt"
    history_path = clean_root / "logs" / f"{component}_history.csv"
    complete = clean_root / "checkpoints" / f"{component}_complete.json"
    guard_resumable_stage(complete, last, resume=args.resume)
    start, bad, best_ap, best_auc, best_epoch, history = 1, 0, -1.0, -1.0, 0, []
    if args.resume:
        restored = _restore_stage(
            last, model, optimizer, scaler if device.type == "cuda" else None,
            settings=settings, provenance=provenance, device=device,
        )
        start, bad = int(restored["epoch_next"]), int(restored["bad"])
        best_ap, best_auc = float(restored["best_ap"]), float(restored["best_auc"])
        best_epoch, history = int(restored["best_epoch"]), list(restored["history"])
    for epoch in range(start, args.epochs + 1):
        if bad >= args.patience:
            break
        sampler.set_epoch(epoch)
        train_loss = accumulated_binary_epoch(
            model, fit_loader, optimizer, device=device, pos_weight=pos_weight,
            accumulation_steps=args.accumulation_steps, forward=forward,
            scaler=scaler if device.type == "cuda" else None,
        )
        metrics = _evaluate_binary(
            model, monitor_loader, device=device, pos_weight=pos_weight, forward=forward,
        )
        better = metrics["auprc"] > best_ap + 1e-6 or (
            abs(metrics["auprc"] - best_ap) <= 1e-6 and metrics["auroc"] > best_auc + 1e-6
        )
        if better:
            best_ap, best_auc, best_epoch, bad = metrics["auprc"], metrics["auroc"], epoch, 0
            atomic_torch_save({
                "checkpoint_version": CLEAN_CHECKPOINT_VERSION,
                "model": model.state_dict(), "epoch": epoch, "metrics": metrics,
                "settings": settings, "provenance": provenance,
            }, best)
        else:
            bad += 1
        history.append({"epoch": epoch, "train_loss": train_loss,
                        **{f"monitor_{k}": v for k, v in metrics.items()},
                        "best_epoch": best_epoch, "bad": bad})
        _atomic_csv(history, history_path)
        _save_stage_last(
            last, model, optimizer, scaler if device.type == "cuda" else None,
            settings=settings, provenance=provenance,
            state={"epoch_next": epoch + 1, "bad": bad, "best_ap": best_ap,
                   "best_auc": best_auc, "best_epoch": best_epoch, "history": history},
        )
        print(f"{component} epoch {epoch}: monitor AUPRC={metrics['auprc']:.5f}", flush=True)
    if not best.is_file():
        raise RuntimeError(f"clean P3 encoder produced no best checkpoint: {best}")
    atomic_json({"status": "complete", "component": component,
                 "split_fingerprint": protocol.fingerprint, "best_epoch": best_epoch,
                 "best_checkpoint": str(best)}, complete)


def _ehr_quality(event: Mapping[str, Any]) -> np.ndarray:
    mask = event["mask"].float().numpy()
    times = event["times"].float().numpy()
    observed = mask.max(axis=0).astype(bool)
    last_ages = []
    for variable in range(17):
        values = times[mask[:, variable] > 0.5]
        last_ages.append(48.0 - values[-1] if len(values) else 48.0)
    gaps = np.diff(np.r_[0.0, times, 48.0])
    return np.asarray([
        np.log1p(int(mask.sum())) / np.log1p(1500), 1.0 - observed.mean(),
        np.median(last_ages) / 48.0, gaps.max() / 48.0, mask.mean(),
    ], dtype=np.float32)


def validate_feature_arrays(
    arrays: Mapping[str, np.ndarray], *, expected_stay_ids: list[str],
    expected_subject_ids: list[str], expected_labels: np.ndarray,
    expected_cxr_age: np.ndarray,
) -> None:
    required = set(FEATURE_FIELDS) | {"label", "stay_id", "subject_id"}
    missing = required - set(arrays)
    if missing:
        raise ValueError(f"clean feature cache missing fields: {sorted(missing)}")
    n = len(expected_stay_ids)
    if np.asarray(arrays["stay_id"]).astype(str).tolist() != list(expected_stay_ids):
        raise ValueError("clean feature-cache stay IDs differ from role manifest")
    if np.asarray(arrays["subject_id"]).astype(str).tolist() != list(expected_subject_ids):
        raise ValueError("clean feature-cache subject IDs differ from role manifest")
    if not np.array_equal(np.asarray(arrays["label"]).astype(int), expected_labels.astype(int)):
        raise ValueError("clean feature-cache labels differ from role manifest")
    if not np.allclose(np.asarray(arrays["cxr_age"]).reshape(-1), expected_cxr_age, atol=1e-4):
        raise ValueError("clean feature-cache Delta_t differs from role manifest")
    shapes = {"ehr_at_48": (n, 128), "ehr_at_cxr": (n, 128), "cxr": (n, 512),
              "ehr_quality": (n, 5)}
    for name, shape in shapes.items():
        if np.asarray(arrays[name]).shape != shape:
            raise ValueError(f"clean feature-cache {name} shape is invalid")
    for name in FEATURE_FIELDS:
        if len(np.asarray(arrays[name])) != n or not np.isfinite(np.asarray(arrays[name])).all():
            raise ValueError(f"clean feature-cache {name} is invalid")


def _feature_sidecar(clean_root: Path, role: str) -> Path:
    return clean_root / "cache" / f"{role}_features.provenance.json"


def _load_feature_sidecar(
    clean_root: Path, protocol: CleanSplit, role: str,
) -> dict[str, Any]:
    cache_path = clean_root / "cache" / f"{role}_features.npz"
    sidecar_path = _feature_sidecar(clean_root, role)
    if not cache_path.is_file() or not sidecar_path.is_file():
        raise FileNotFoundError(
            f"clean feature-cache stage is not complete for role {role!r}"
        )
    sidecar = json.loads(sidecar_path.read_text("utf-8"))
    if sidecar.get("status", "complete") != "complete":
        raise ValueError("clean feature-cache completion marker is invalid")
    if sidecar.get("protocol_version") != PROTOCOL_VERSION or sidecar.get(
        "split_fingerprint"
    ) != protocol.fingerprint or sidecar.get("role") != role:
        raise ValueError("clean feature-cache provenance mismatch")
    if sidecar.get("role_subject_hash") != subject_hash(protocol.subjects(role)):
        raise ValueError("clean feature-cache subject provenance mismatch")
    for component in ("ehr_encoder", "cxr_encoder"):
        checkpoint_path = require_completed_stage(clean_root, protocol, component=component)
        assert_checkpoint_provenance(
            sidecar[f"{component}_provenance"], protocol,
            component=component, supervised=True,
        )
        if sidecar.get(f"{component.split('_')[0]}_checkpoint_sha256") != _sha256_file(checkpoint_path):
            raise ValueError(f"clean feature-cache {component} checkpoint hash mismatch")
    return sidecar


def cache_clean_features(args: argparse.Namespace) -> None:
    clean_root = resolve_p3_output_dir(args.clean_root)
    protocol = load_clean_split(clean_root)
    preprocessor = _load_preprocessor(clean_root, protocol)
    role = args.role
    path = clean_root / "cache" / f"{role}_features.npz"
    sidecar_path = _feature_sidecar(clean_root, role)
    if path.exists() and sidecar_path.exists() and not args.force:
        raise FileExistsError(f"complete clean feature cache exists: {path}")
    if path.exists() != sidecar_path.exists() and not args.force:
        print(f"Rebuilding incomplete clean feature cache: {path}", flush=True)
    device = torch.device(args.device)
    ehr = EHRMortality(preprocessor["categorical_vocab"])
    cxr = CXRMortality(None)
    ehr_ckpt = load_completed_model_checkpoint(
        clean_root, ehr, protocol,
        component="ehr_encoder", supervised=True,
    )
    cxr_ckpt = load_completed_model_checkpoint(
        clean_root, cxr, protocol,
        component="cxr_encoder", supervised=True,
    )
    ehr.requires_grad_(False).to(device).eval()
    cxr.requires_grad_(False).to(device).eval()
    dataset = _PairedDataset(clean_root, protocol, role, augment=False)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, collate_fn=_paired_collate,
        num_workers=0, pin_memory=device.type == "cuda",
    )
    output: dict[str, list[np.ndarray]] = {name: [] for name in (
        "ehr_at_48", "ehr_at_cxr", "cxr", "cxr_age", "anchor_valid",
        "ehr_quality", "cxr_entropy", "label", "stay_id", "subject_id",
    )}
    with torch.inference_mode():
        for ehr_batch, images, ages, labels, stay_ids, subject_ids in loader:
            ehr_batch = move_to_device(ehr_batch, device)
            images = images.to(device)
            ages = ages.to(device)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                final, sequence = ehr.encoder(ehr_batch, return_sequence=True)
                visual = cxr.encoder(images)
            cxr_hour = 48.0 - ages
            valid_time = torch.arange(sequence.shape[1], device=device)[None, :] < ehr_batch[
                "lengths"
            ][:, None]
            before = valid_time & (ehr_batch["times"] <= cxr_hour[:, None] + 1e-6)
            index = before.long().sum(1) - 1
            valid = index >= 0
            anchor = sequence[torch.arange(len(labels), device=device), index.clamp(min=0)].float()
            anchor[~valid] = 0.0
            cxr_logits = cxr.head(visual).float().reshape(-1)
            probability = torch.sigmoid(cxr_logits).clamp(1e-7, 1 - 1e-7)
            entropy = -(probability * probability.log() + (1 - probability) * (1 - probability).log()) / math.log(2)
            quality = np.stack([_ehr_quality(dataset.events[stay]) for stay in stay_ids])
            values = {
                "ehr_at_48": final.float().cpu().numpy(),
                "ehr_at_cxr": anchor.cpu().numpy(), "cxr": visual.float().cpu().numpy(),
                "cxr_age": ages.cpu().numpy(), "anchor_valid": valid.float().cpu().numpy(),
                "ehr_quality": quality, "cxr_entropy": entropy.cpu().numpy(),
                "label": labels.numpy().astype(np.int64), "stay_id": np.asarray(stay_ids),
                "subject_id": np.asarray(subject_ids),
            }
            for name, value in values.items():
                output[name].append(value)
    arrays = {name: np.concatenate(parts) for name, parts in output.items()}
    frame = _role_frame(protocol, role)
    validate_feature_arrays(
        arrays, expected_stay_ids=frame.stay_id.astype(str).tolist(),
        expected_subject_ids=frame.subject_id.astype(str).tolist(),
        expected_labels=frame.label.to_numpy(dtype=np.int64),
        expected_cxr_age=frame.cxr_age.to_numpy(dtype=float),
    )
    _atomic_npz(path, **arrays)
    atomic_json({
        "status": "complete", "protocol_version": PROTOCOL_VERSION,
        "split_fingerprint": protocol.fingerprint,
        "role": role, "role_subject_hash": subject_hash(protocol.subjects(role)),
        "ehr_encoder_provenance": ehr_ckpt["provenance"],
        "cxr_encoder_provenance": cxr_ckpt["provenance"],
        "ehr_checkpoint_sha256": _sha256_file(clean_root / "checkpoints" / "ehr_encoder_best.pt"),
        "cxr_checkpoint_sha256": _sha256_file(clean_root / "checkpoints" / "cxr_encoder_best.pt"),
        "development_labels_used_for_encoder_fitting": False,
    }, sidecar_path)


def _load_feature_cache(clean_root: Path, protocol: CleanSplit, role: str) -> dict[str, np.ndarray]:
    _load_feature_sidecar(clean_root, protocol, role)
    with np.load(clean_root / "cache" / f"{role}_features.npz", allow_pickle=False) as source:
        arrays = {name: np.asarray(source[name]).copy() for name in source.files}
    frame = _role_frame(protocol, role)
    validate_feature_arrays(
        arrays, expected_stay_ids=frame.stay_id.astype(str).tolist(),
        expected_subject_ids=frame.subject_id.astype(str).tolist(),
        expected_labels=frame.label.to_numpy(dtype=np.int64),
        expected_cxr_age=frame.cxr_age.to_numpy(dtype=float),
    )
    return arrays


class AlignmentProjectors(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.ehr = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 128))
        self.cxr = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 128), nn.GELU(), nn.Linear(128, 128))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def forward(self, ehr: torch.Tensor, cxr: torch.Tensor):
        return F.normalize(self.ehr(ehr), dim=1), F.normalize(self.cxr(cxr), dim=1)


def _alignment_loss(model: AlignmentProjectors, ehr: torch.Tensor, cxr: torch.Tensor) -> torch.Tensor:
    left, right = model(ehr, cxr)
    similarity = model.logit_scale.exp().clamp(max=100) * (left @ right.T)
    target = torch.arange(len(left), device=left.device)
    return 0.5 * (F.cross_entropy(similarity, target) + F.cross_entropy(similarity.T, target))


def alignment_batch_plan(
    *, valid_anchor_count: int, requested_batch_size: int,
) -> tuple[int, bool]:
    """Keep a contrastive batch nonempty while retaining drop-last semantics."""
    if valid_anchor_count < 2:
        raise ValueError("too few clean fit alignment pairs")
    if requested_batch_size < 2:
        raise ValueError("clean alignment batch size must be at least 2")
    return min(valid_anchor_count, requested_batch_size), True


def train_clean_alignment(args: argparse.Namespace) -> None:
    clean_root = resolve_p3_output_dir(args.clean_root)
    protocol = load_clean_split(clean_root)
    fit = _load_feature_cache(clean_root, protocol, "fit")
    monitor = _load_feature_cache(clean_root, protocol, "monitor")
    fit_valid = fit["anchor_valid"].astype(bool)
    monitor_valid = monitor["anchor_valid"].astype(bool)
    if int(monitor_valid.sum()) < 2:
        raise ValueError("too few clean monitor alignment pairs")
    device = torch.device(args.device)
    seed_everything(args.seed, include_cuda=device.type == "cuda")
    model = AlignmentProjectors().to(device)
    dataset = TensorDataset(
        torch.tensor(fit["ehr_at_cxr"][fit_valid], dtype=torch.float32),
        torch.tensor(fit["cxr"][fit_valid], dtype=torch.float32),
    )
    effective_batch_size, drop_last = alignment_batch_plan(
        valid_anchor_count=len(dataset), requested_batch_size=args.batch_size,
    )
    if effective_batch_size != args.batch_size:
        print(
            "clean alignment: shrinking batch size from "
            f"{args.batch_size} to {effective_batch_size} for {len(dataset)} valid anchors",
            flush=True,
        )
    sampler = EpochRandomSampler(dataset, seed=args.seed)
    loader = DataLoader(
        dataset, batch_size=effective_batch_size, sampler=sampler, drop_last=drop_last,
    )
    monitor_ehr = torch.tensor(monitor["ehr_at_cxr"][monitor_valid], device=device)
    monitor_cxr = torch.tensor(monitor["cxr"][monitor_valid], device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    provenance = checkpoint_provenance(
        protocol, component="temporal_alignment", fitted_subject_ids=protocol.subjects("fit"),
        label_trained_subject_ids=[],
        selection_subject_ids=protocol.subjects("monitor"),
        initialization={"kind": "random", "uses_development_labels": False,
                        "patient_overlap": "none"},
    )
    settings = {"protocol_version": PROTOCOL_VERSION, "component": "temporal_alignment",
                "seed": args.seed, "epochs": args.epochs, "patience": args.patience,
                "batch_size": args.batch_size, "lr": args.lr,
                "outer_development_used_for_training_or_selection": False}
    last = clean_root / "checkpoints" / "temporal_alignment_last.pt"
    best = clean_root / "checkpoints" / "temporal_alignment_best.pt"
    complete = clean_root / "checkpoints" / "temporal_alignment_complete.json"
    guard_resumable_stage(complete, last, resume=args.resume)
    start, bad, best_loss, best_epoch, history = 1, 0, float("inf"), 0, []
    if args.resume:
        state = _restore_stage(last, model, optimizer, None, settings=settings,
                               provenance=provenance, device=device)
        start, bad, best_loss = state["epoch_next"], state["bad"], state["best_loss"]
        best_epoch, history = state["best_epoch"], state["history"]
    for epoch in range(start, args.epochs + 1):
        if bad >= args.patience:
            break
        sampler.set_epoch(epoch)
        model.train(); losses = []
        for ehr, cxr in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = _alignment_loss(model, ehr.to(device), cxr.to(device))
            if not torch.isfinite(loss) or float(loss) < 0:
                raise RuntimeError("clean alignment loss is invalid")
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
            losses.append(float(loss.detach().cpu()))
        model.eval()
        with torch.inference_mode():
            monitor_loss = float(_alignment_loss(model, monitor_ehr, monitor_cxr).cpu())
        if monitor_loss < best_loss - 1e-6:
            best_loss, best_epoch, bad = monitor_loss, epoch, 0
            atomic_torch_save({"checkpoint_version": CLEAN_CHECKPOINT_VERSION,
                               "model": model.state_dict(), "epoch": epoch,
                               "monitor_loss": monitor_loss, "settings": settings,
                               "provenance": provenance}, best)
        else:
            bad += 1
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                        "monitor_loss": monitor_loss, "best_epoch": best_epoch, "bad": bad})
        _atomic_csv(history, clean_root / "logs" / "temporal_alignment_history.csv")
        _save_stage_last(last, model, optimizer, None, settings=settings, provenance=provenance,
                         state={"epoch_next": epoch + 1, "bad": bad, "best_loss": best_loss,
                                "best_epoch": best_epoch, "history": history})
    if not best.is_file():
        raise RuntimeError("clean P3 alignment produced no best checkpoint")
    atomic_json({"status": "complete", "component": "temporal_alignment",
                 "split_fingerprint": protocol.fingerprint, "best_epoch": best_epoch,
                 "best_checkpoint": str(best)}, complete)


class _FeatureDataset(Dataset):
    def __init__(self, arrays: Mapping[str, np.ndarray]) -> None:
        self.features = {name: torch.tensor(arrays[name], dtype=torch.float32) for name in FEATURE_FIELDS}
        self.labels = torch.tensor(arrays["label"], dtype=torch.float32)
        self.stay_ids = np.asarray(arrays["stay_id"]).astype(str)
        self.subject_ids = np.asarray(arrays["subject_id"]).astype(str)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        return ({name: value[index] for name, value in self.features.items()},
                self.labels[index], self.stay_ids[index], self.subject_ids[index])


def _build_clean_fusion_model(
    args: argparse.Namespace, clean_root: Path, protocol: CleanSplit,
) -> tuple[nn.Module, dict[str, Any]]:
    common = {"hidden_dim": args.hidden_dim, "fusion_dim": args.fusion_dim, "dropout": args.dropout}
    if args.config == "frozen_mlp":
        sidecar = _load_feature_sidecar(clean_root, protocol, "fit")
        return FrozenMLPFusionModel(**common), {
            "clean_feature_cache": True,
            "ehr": sidecar["ehr_encoder_provenance"],
            "cxr": sidecar["cxr_encoder_provenance"],
            "ehr_checkpoint_sha256": sidecar["ehr_checkpoint_sha256"],
            "cxr_checkpoint_sha256": sidecar["cxr_checkpoint_sha256"],
        }
    preprocessor = _load_preprocessor(clean_root, protocol)
    ehr = EHRMortality(preprocessor["categorical_vocab"])
    cxr = CXRMortality(None)
    ehr_ckpt = load_completed_model_checkpoint(
        clean_root, ehr, protocol,
        component="ehr_encoder", supervised=True,
    )
    cxr_ckpt = load_completed_model_checkpoint(
        clean_root, cxr, protocol,
        component="cxr_encoder", supervised=True,
    )
    sources = {"ehr": ehr_ckpt["provenance"], "cxr": cxr_ckpt["provenance"],
               "ehr_checkpoint_sha256": _sha256_file(clean_root / "checkpoints" / "ehr_encoder_best.pt"),
               "cxr_checkpoint_sha256": _sha256_file(clean_root / "checkpoints" / "cxr_encoder_best.pt")}
    if args.config == "selective_mlp":
        return SelectiveEncoderMLPFusionModel(ehr, cxr, **common), sources
    alignment = AlignmentProjectors()
    alignment_ckpt = load_completed_model_checkpoint(
        clean_root, alignment, protocol,
        component="temporal_alignment", supervised=False,
    )
    sources["alignment"] = alignment_ckpt["provenance"]
    sources["alignment_checkpoint_sha256"] = _sha256_file(
        clean_root / "checkpoints" / "temporal_alignment_best.pt"
    )
    return CorrectedSafeTRCG(
        {"weight": ehr.state_dict()["head.weight"], "bias": ehr.state_dict()["head.bias"]},
        {"weight": cxr.state_dict()["head.weight"], "bias": cxr.state_dict()["head.bias"]},
        alignment.state_dict(),
    ), sources


def _fusion_epoch(
    model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer, *,
    device: torch.device, pos_weight: torch.Tensor, config: str,
    accumulation_steps: int, scaler,
) -> float:
    model.train(); optimizer.zero_grad(set_to_none=True); losses = []
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    for index, (batch, labels, _, _) in enumerate(loader):
        batch = move_to_device(batch, device); labels = labels.to(device)
        group_start = (index // accumulation_steps) * accumulation_steps
        group_size = min(accumulation_steps, len(loader) - group_start)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            output = model(batch)
            loss = (safe_trcg_loss(output, batch, labels, pos_weight)
                    if config == "safe_trcg" else mlp_loss(output, batch, labels, pos_weight))
        if not torch.isfinite(loss) or float(loss.detach()) < 0:
            raise RuntimeError("clean P3 fusion loss is invalid")
        scaled = loss / group_size
        (scaled.backward() if scaler is None else scaler.scale(scaled).backward())
        boundary = (index + 1) % accumulation_steps == 0 or index + 1 == len(loader)
        if boundary:
            if scaler is None:
                nn.utils.clip_grad_norm_(trainable, 1.0); optimizer.step()
            else:
                scaler.unscale_(optimizer); nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(optimizer); scaler.update()
            optimizer.zero_grad(set_to_none=True)
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses))


@torch.inference_mode()
def _evaluate_fusion(model, loader, *, device, pos_weight, config, include_rows=False):
    model.eval(); labels_all = []; probabilities = []; rows = []; losses = []
    for batch, labels, stays, subjects in loader:
        batch = move_to_device(batch, device); labels = labels.to(device); output = model(batch)
        loss = (safe_trcg_loss(output, batch, labels, pos_weight)
                if config == "safe_trcg" else mlp_loss(output, batch, labels, pos_weight))
        probability = torch.sigmoid(output["logits"].float()).cpu().numpy()
        y = labels.cpu().numpy(); labels_all.extend(y.tolist()); probabilities.extend(probability.tolist())
        losses.append((float(loss.cpu()), len(y)))
        if include_rows:
            rows.extend({"stay_id": str(stay), "subject_id": str(subject),
                         "label": int(label), "probability": float(prob)}
                        for stay, subject, label, prob in zip(stays, subjects, y, probability, strict=True))
    metrics = binary_metrics(np.asarray(labels_all), np.asarray(probabilities))
    metrics["loss"] = sum(value * count for value, count in losses) / sum(count for _, count in losses)
    return metrics, rows


def train_clean_fusion(args: argparse.Namespace) -> None:
    clean_root = resolve_p3_output_dir(args.clean_root)
    protocol = load_clean_split(clean_root)
    device = torch.device(args.device)
    seed_everything(args.seed, include_cuda=device.type == "cuda")
    model, sources = _build_clean_fusion_model(args, clean_root, protocol)
    model.to(device)
    if args.config == "selective_mlp":
        datasets = [_PairedDataset(clean_root, protocol, role, augment=role == "fit") for role in ROLES]
        collate = raw_paired_collate
    else:
        datasets = [_FeatureDataset(_load_feature_cache(clean_root, protocol, role)) for role in ROLES]
        collate = None
    sampler = EpochRandomSampler(datasets[0], seed=args.seed)
    loaders = [
        DataLoader(dataset, batch_size=args.batch_size,
                   sampler=sampler if index == 0 else None, shuffle=False,
                   collate_fn=collate, num_workers=0, pin_memory=device.type == "cuda")
        for index, dataset in enumerate(datasets)
    ]
    lr = args.lr if args.lr is not None else (3e-5 if args.config == "safe_trcg" else 3e-4)
    if args.config == "selective_mlp":
        fusion = list(model.fusion.parameters()); fusion_ids = {id(value) for value in fusion}
        encoders = [value for value in model.parameters() if value.requires_grad and id(value) not in fusion_ids]
        optimizer = torch.optim.AdamW([{"params": fusion, "lr": lr},
                                       {"params": encoders, "lr": args.encoder_lr}], weight_decay=1e-4)
    else:
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    fit_labels = _role_frame(protocol, "fit").label.to_numpy(dtype=np.int64)
    pos_weight = torch.tensor(_positive_weight(fit_labels), device=device)
    provenance = checkpoint_provenance(
        protocol, component=f"fusion_{args.config}", fitted_subject_ids=protocol.subjects("fit"),
        label_trained_subject_ids=protocol.subjects("fit"),
        selection_subject_ids=protocol.subjects("monitor"),
        initialization={"kind": "clean_p3_encoder", "uses_development_labels": False,
                        "patient_overlap": "none"},
    )
    settings = {"protocol_version": PROTOCOL_VERSION, "config": args.config, "seed": args.seed,
                "epochs": args.epochs, "patience": args.patience, "batch_size": args.batch_size,
                "accumulation_steps": args.accumulation_steps, "lr": lr,
                "encoder_lr": args.encoder_lr, "hidden_dim": args.hidden_dim,
                "fusion_dim": args.fusion_dim, "dropout": args.dropout,
                "source_provenance": sources,
                "outer_development_used_for_training_or_selection": False}
    run_root = resolve_p3_output_dir(args.output_dir)
    run_root.mkdir(parents=True, exist_ok=True)
    last, best = run_root / "last.pt", run_root / "best.pt"
    if (run_root / "complete.json").exists():
        raise FileExistsError(f"completed clean P3 run is immutable: {run_root}")
    start, bad, best_ap, best_auc, best_epoch, history = 1, 0, -1.0, -1.0, 0, []
    if args.resume:
        state = _restore_stage(last, model, optimizer, scaler if device.type == "cuda" else None,
                               settings=settings, provenance=provenance, device=device)
        start, bad, best_ap, best_auc = state["epoch_next"], state["bad"], state["best_ap"], state["best_auc"]
        best_epoch, history = state["best_epoch"], state["history"]
    elif any(run_root.iterdir()):
        raise FileExistsError(f"clean P3 output is not empty: {run_root}")
    for epoch in range(start, args.epochs + 1):
        if bad >= args.patience:
            break
        sampler.set_epoch(epoch)
        train_loss = _fusion_epoch(model, loaders[0], optimizer, device=device,
                                   pos_weight=pos_weight, config=args.config,
                                   accumulation_steps=args.accumulation_steps,
                                   scaler=scaler if device.type == "cuda" else None)
        monitor, _ = _evaluate_fusion(model, loaders[1], device=device, pos_weight=pos_weight,
                                      config=args.config)
        better = monitor["auprc"] > best_ap + 1e-6 or (
            abs(monitor["auprc"] - best_ap) <= 1e-6 and monitor["auroc"] > best_auc + 1e-6)
        if better:
            best_ap, best_auc, best_epoch, bad = monitor["auprc"], monitor["auroc"], epoch, 0
            atomic_torch_save({"checkpoint_version": CLEAN_CHECKPOINT_VERSION,
                               "model": model.state_dict(), "epoch": epoch,
                               "monitor_metrics": monitor, "settings": settings,
                               "provenance": provenance, "parameter_counts": parameter_counts(model)}, best)
        else:
            bad += 1
        history.append({"epoch": epoch, "train_loss": train_loss,
                        **{f"monitor_{k}": v for k, v in monitor.items()},
                        "best_epoch": best_epoch, "bad": bad})
        _atomic_csv(history, run_root / "history.csv")
        _save_stage_last(last, model, optimizer, scaler if device.type == "cuda" else None,
                         settings=settings, provenance=provenance,
                         state={"epoch_next": epoch + 1, "bad": bad, "best_ap": best_ap,
                                "best_auc": best_auc, "best_epoch": best_epoch, "history": history})
    selected = torch.load(best, map_location="cpu", weights_only=True)
    assert_checkpoint_provenance(selected["provenance"], protocol,
                                 component=f"fusion_{args.config}", supervised=True)
    model.load_state_dict(selected["model"], strict=True); model.to(device)
    development, rows = _evaluate_fusion(model, loaders[2], device=device, pos_weight=pos_weight,
                                         config=args.config, include_rows=True)
    _atomic_csv(rows, run_root / "development_predictions.csv")
    summary = {"protocol_version": PROTOCOL_VERSION, "configuration": args.config,
               "evaluation_classification": "leakage_free_internal_development",
               "development_metrics": development, "best_epoch": selected["epoch"],
               "parameter_counts": parameter_counts(model), "split_fingerprint": protocol.fingerprint,
               "fit_subject_hash": subject_hash(protocol.subjects("fit")),
               "monitor_subject_hash": subject_hash(protocol.subjects("monitor")),
               "development_subject_hash": subject_hash(protocol.subjects("development")),
               "outer_development_used_for_training_or_selection": False,
               "historical_validation_accessed": False, "historical_test_accessed": False,
               "settings": settings}
    atomic_json(summary, run_root / "summary.json"); atomic_json(summary, run_root / "complete.json")


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare", allow_abbrev=False)
    prepare.add_argument("--artifact-root", required=True); prepare.add_argument("--clean-root", required=True)
    prepare.add_argument("--seed", type=int, default=42); prepare.add_argument("--split-seed", type=int, default=12046)
    prepare.add_argument("--outer-folds", type=int, default=5); prepare.add_argument("--outer-fold", type=int, default=0)
    prepare.add_argument("--monitor-folds", type=int, default=4); prepare.add_argument("--monitor-fold", type=int, default=0)

    encoder = subparsers.add_parser("train-encoder", allow_abbrev=False)
    encoder.add_argument("--clean-root", required=True); encoder.add_argument("--model", choices=("ehr", "cxr"), required=True)
    encoder.add_argument("--seed", type=int, default=42); encoder.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    encoder.add_argument("--epochs", type=int, default=35); encoder.add_argument("--patience", type=int, default=8)
    encoder.add_argument("--batch-size", type=int, default=2); encoder.add_argument("--accumulation-steps", type=int, default=8)
    encoder.add_argument("--lr", type=float); encoder.add_argument("--resume", action="store_true")
    encoder.add_argument("--cxr-init", choices=("imagenet", "random"), default="imagenet")
    encoder.add_argument("--imagenet-checkpoint", type=Path)

    cache = subparsers.add_parser("cache-features", allow_abbrev=False)
    cache.add_argument("--clean-root", required=True); cache.add_argument("--role", choices=ROLES, required=True)
    cache.add_argument("--device", choices=("cpu", "cuda"), default="cuda"); cache.add_argument("--batch-size", type=int, default=2)
    cache.add_argument("--force", action="store_true")

    alignment = subparsers.add_parser("train-alignment", allow_abbrev=False)
    alignment.add_argument("--clean-root", required=True); alignment.add_argument("--seed", type=int, default=42)
    alignment.add_argument("--device", choices=("cpu", "cuda"), default="cuda"); alignment.add_argument("--batch-size", type=int, default=128)
    alignment.add_argument("--epochs", type=int, default=50); alignment.add_argument("--patience", type=int, default=8)
    alignment.add_argument("--lr", type=float, default=1e-3); alignment.add_argument("--resume", action="store_true")

    fusion = subparsers.add_parser("train-fusion", allow_abbrev=False)
    fusion.add_argument("--clean-root", required=True); fusion.add_argument("--output-dir", required=True)
    fusion.add_argument("--config", choices=("frozen_mlp", "selective_mlp", "safe_trcg"), required=True)
    fusion.add_argument("--seed", type=int, default=42); fusion.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    fusion.add_argument("--epochs", type=int, default=30); fusion.add_argument("--patience", type=int, default=6)
    fusion.add_argument("--batch-size", type=int, default=1); fusion.add_argument("--accumulation-steps", type=int, default=8)
    fusion.add_argument("--lr", type=float); fusion.add_argument("--encoder-lr", type=float, default=1e-5)
    fusion.add_argument("--hidden-dim", type=int, default=256); fusion.add_argument("--fusion-dim", type=int, default=128)
    fusion.add_argument("--dropout", type=float, default=0.2); fusion.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    for name in ("epochs", "patience", "batch_size", "accumulation_steps"):
        if hasattr(args, name) and getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.command == "train-encoder" and args.model == "cxr" and args.cxr_init == "imagenet":
        if args.imagenet_checkpoint is None or not args.imagenet_checkpoint.is_file():
            parser.error("CXR ImageNet initialization requires an existing --imagenet-checkpoint")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_arguments(argv)
    actions = {"prepare": prepare_clean_artifacts, "train-encoder": train_clean_encoder,
               "cache-features": cache_clean_features, "train-alignment": train_clean_alignment,
               "train-fusion": train_clean_fusion}
    actions[args.command](args)


if __name__ == "__main__":
    main()
