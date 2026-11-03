"""Development-only P3 training CLI for MLP and corrected SafeTRCG."""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
from pathlib import Path
from typing import Callable, Mapping

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from p3.checkpointing import (
    atomic_json,
    atomic_torch_save,
    prepare_run_directory,
    restore_last_checkpoint,
    save_last_checkpoint,
)
from p3.data import (
    DevelopmentSplit,
    FeatureBundle,
    load_corrected_training_features,
    make_development_split,
    validate_corrected_artifact_root,
)
from p3.datasets import (
    CachedFeatureDataset,
    EpochRandomSampler,
    RawPairedDataset,
    raw_paired_collate,
)
from p3.metrics import binary_metrics
from p3.models import (
    CorrectedSafeTRCG,
    FrozenMLPFusionModel,
    SelectiveEncoderMLPFusionModel,
    parameter_counts,
    safe_trcg_loss,
)
from src.models.trcg_encoders import CXRMortality, EHRMortality


LossFunction = Callable[[Mapping[str, torch.Tensor], Mapping[str, object], torch.Tensor, torch.Tensor], torch.Tensor]
INHERITED_MODE_CLASSIFICATION = "exploratory_pretrained_encoder_overlap_not_leakage_free"


def seed_everything(seed: int, *, include_cuda: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if include_cuda:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA seeding requested but CUDA is unavailable")
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def _source_names(seed: int) -> dict[str, str]:
    if seed == 42:
        return {
            "ehr": "trcg_stage2_ehr_seed42_best.pt",
            "cxr": "trcg_stage2_cxr_seed42_best.pt",
            "alignment": "trcg_stage3_align_seed42_best.pt",
        }
    if seed in {43, 44}:
        return {
            "ehr": f"trcg_stage11_ehr_seed{seed}_best.pt",
            "cxr": f"trcg_stage11_cxr_seed{seed}_best.pt",
            "alignment": f"trcg_stage11_align_seed{seed}_best.pt",
        }
    if seed in {45, 46}:
        return {
            "ehr": f"trcg_stage12_ehr_seed{seed}_best.pt",
            "cxr": f"trcg_stage12_cxr_seed{seed}_best.pt",
            "alignment": f"trcg_stage12_align_seed{seed}_best.pt",
        }
    raise ValueError("seed must be one of 42, 43, 44, 45, 46")


def corrected_source_paths(artifact_root: str | Path, seed: int) -> dict[str, Path]:
    root = validate_corrected_artifact_root(artifact_root)
    paths = {
        name: root / "checkpoints" / filename
        for name, filename in _source_names(seed).items()
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing corrected P1R source checkpoint(s): " + ", ".join(missing))
    return paths


def build_model(
    config: str,
    *,
    artifact_root: str | Path,
    seed: int,
    hidden_dim: int,
    fusion_dim: int,
    dropout: float,
) -> tuple[nn.Module, dict[str, str]]:
    if config == "frozen_mlp":
        return FrozenMLPFusionModel(
            hidden_dim=hidden_dim,
            fusion_dim=fusion_dim,
            dropout=dropout,
        ), {}

    paths = corrected_source_paths(artifact_root, seed)
    ehr_checkpoint = torch.load(paths["ehr"], map_location="cpu", weights_only=True)
    cxr_checkpoint = torch.load(paths["cxr"], map_location="cpu", weights_only=True)
    if config == "selective_mlp":
        root = Path(artifact_root).resolve()
        preprocessing = json.loads(
            (root / "cache" / "ehr_preprocessor.json").read_text(encoding="utf-8")
        )
        ehr_model = EHRMortality(preprocessing["categorical_vocab"])
        cxr_model = CXRMortality(None)
        ehr_model.load_state_dict(ehr_checkpoint["model"], strict=True)
        cxr_model.load_state_dict(cxr_checkpoint["model"], strict=True)
        model = SelectiveEncoderMLPFusionModel(
            ehr_model,
            cxr_model,
            hidden_dim=hidden_dim,
            fusion_dim=fusion_dim,
            dropout=dropout,
        )
    elif config == "safe_trcg":
        alignment = torch.load(paths["alignment"], map_location="cpu", weights_only=True)
        ehr_state = ehr_checkpoint["model"]
        cxr_state = cxr_checkpoint["model"]
        model = CorrectedSafeTRCG(
            {"weight": ehr_state["head.weight"], "bias": ehr_state["head.bias"]},
            {"weight": cxr_state["head.weight"], "bias": cxr_state["head.bias"]},
            alignment["model"],
        )
    else:
        raise ValueError(f"unknown P3 configuration: {config}")
    return model, {name: str(path) for name, path in paths.items()}


def move_to_device(value, device: torch.device):
    if isinstance(value, dict):
        return {name: move_to_device(item, device) for name, item in value.items()}
    if torch.is_tensor(value):
        return value.to(device, non_blocking=device.type == "cuda")
    return value


def mlp_loss(
    output: Mapping[str, torch.Tensor],
    batch: Mapping[str, object],
    labels: torch.Tensor,
    pos_weight: torch.Tensor,
) -> torch.Tensor:
    del batch
    return F.binary_cross_entropy_with_logits(
        output["logits"], labels.float(), pos_weight=pos_weight,
    )


def _safe_loss(output, batch, labels, pos_weight):
    return safe_trcg_loss(output, batch, labels, pos_weight)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    *,
    scaler,
    device: torch.device,
    pos_weight: torch.Tensor,
    loss_function: LossFunction,
    max_batches: int | None,
) -> float:
    model.train()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    losses: list[float] = []
    for batch_index, (batch, labels, _, _) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        batch = move_to_device(batch, device)
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            output = model(batch)
        loss = loss_function(output, batch, labels, pos_weight)
        if not torch.isfinite(loss) or float(loss.detach()) < 0:
            raise RuntimeError("P3 training loss is negative or non-finite")
        if scaler is None:
            loss.backward()
            nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
        else:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(optimizer)
            scaler.update()
        losses.append(float(loss.detach().cpu()))
    if not losses:
        raise RuntimeError("P3 training loader yielded no batches")
    return float(np.mean(losses))


@torch.inference_mode()
def smoke_validation_loss(
    model: nn.Module,
    loader: DataLoader,
    *,
    device: torch.device,
    pos_weight: torch.Tensor,
    loss_function: LossFunction,
) -> float:
    """Validate one development batch without computing cohort metrics."""
    model.eval()
    try:
        batch, labels, _, _ = next(iter(loader))
    except StopIteration as exc:
        raise RuntimeError("P3 development loader yielded no smoke batch") from exc
    batch = move_to_device(batch, device)
    labels = labels.to(device)
    output = model(batch)
    loss = loss_function(output, batch, labels, pos_weight)
    value = float(loss.detach().cpu())
    if not np.isfinite(value) or value < 0:
        raise RuntimeError("P3 smoke development loss is negative or non-finite")
    return value


@torch.inference_mode()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    *,
    device: torch.device,
    pos_weight: torch.Tensor,
    loss_function: LossFunction,
    max_batches: int | None = None,
) -> tuple[dict[str, float], list[dict[str, object]]]:
    model.eval()
    labels_all: list[float] = []
    probabilities: list[float] = []
    rows: list[dict[str, object]] = []
    losses: list[tuple[float, int]] = []
    for batch_index, (batch, labels, stay_ids, subject_ids) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        batch = move_to_device(batch, device)
        labels = labels.to(device)
        output = model(batch)
        loss = loss_function(output, batch, labels, pos_weight)
        if not torch.isfinite(loss) or float(loss) < 0:
            raise RuntimeError("P3 development loss is negative or non-finite")
        probability = torch.sigmoid(output["logits"].float()).cpu().numpy()
        label_array = labels.cpu().numpy()
        losses.append((float(loss.cpu()), len(label_array)))
        labels_all.extend(label_array.tolist())
        probabilities.extend(probability.tolist())
        for stay_id, subject_id, label, predicted in zip(
            stay_ids, subject_ids, label_array, probability, strict=True,
        ):
            rows.append({
                "stay_id": str(stay_id),
                "subject_id": str(subject_id),
                "label": int(label),
                "probability": float(predicted),
            })
    metrics = binary_metrics(np.asarray(labels_all), np.asarray(probabilities))
    metrics["loss"] = float(
        sum(loss * count for loss, count in losses) / sum(count for _, count in losses)
    )
    return metrics, rows


def _positive_class_weight(labels: np.ndarray) -> float:
    y = np.asarray(labels, dtype=np.int64)
    positives = int(y.sum())
    negatives = int(len(y) - positives)
    if positives <= 0 or negatives <= 0:
        raise ValueError("P3 inner-training fold must contain both outcome classes")
    value = negatives / positives
    if not np.isfinite(value) or value <= 0:
        raise ValueError("P3 positive class weight must be finite and positive")
    return float(value)


def _make_datasets(
    config: str,
    artifact_root: Path,
    bundle: FeatureBundle,
    split: DevelopmentSplit,
):
    if config == "selective_mlp":
        return (
            RawPairedDataset(
                artifact_root, bundle, split.train_indices, augment=True,
            ),
            RawPairedDataset(
                artifact_root, bundle, split.dev_indices, augment=False,
            ),
            raw_paired_collate,
        )
    return (
        CachedFeatureDataset(bundle, split.train_indices),
        CachedFeatureDataset(bundle, split.dev_indices),
        None,
    )


def _optimizer_for(
    model: nn.Module,
    config: str,
    *,
    learning_rate: float,
    encoder_learning_rate: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    if config != "selective_mlp":
        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        return torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=weight_decay)
    fusion_parameters = list(model.fusion.parameters())
    fusion_ids = {id(parameter) for parameter in fusion_parameters}
    encoder_parameters = [
        parameter for parameter in model.parameters()
        if parameter.requires_grad and id(parameter) not in fusion_ids
    ]
    return torch.optim.AdamW([
        {"params": fusion_parameters, "lr": learning_rate},
        {"params": encoder_parameters, "lr": encoder_learning_rate},
    ], weight_decay=weight_decay)


def _atomic_csv(rows: list[dict[str, object]], path: Path) -> None:
    if not rows:
        raise ValueError("cannot write an empty P3 CSV")
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def run(args: argparse.Namespace) -> dict[str, object] | None:
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    seed_everything(args.seed, include_cuda=device.type == "cuda")
    artifact_root = validate_corrected_artifact_root(args.artifact_root)
    bundle = load_corrected_training_features(artifact_root, seed=args.seed)
    development = make_development_split(
        bundle.subject_ids,
        bundle.labels,
        n_splits=args.n_folds,
        fold=args.dev_fold,
        split_seed=args.split_seed,
    )
    model, sources = build_model(
        args.config,
        artifact_root=artifact_root,
        seed=args.seed,
        hidden_dim=args.hidden_dim,
        fusion_dim=args.fusion_dim,
        dropout=args.dropout,
    )
    model.to(device)
    counts = parameter_counts(model)
    train_dataset, dev_dataset, collate = _make_datasets(
        args.config, artifact_root, bundle, development,
    )
    batch_size = args.batch_size
    if batch_size is None:
        batch_size = 2 if args.config == "selective_mlp" else 128
    sampler = EpochRandomSampler(train_dataset, seed=args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=sampler,
        collate_fn=collate,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    dev_loader = DataLoader(
        dev_dataset,
        batch_size=max(batch_size, 64) if args.config != "selective_mlp" else batch_size,
        shuffle=False,
        collate_fn=collate,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    learning_rate = args.lr
    if learning_rate is None:
        learning_rate = 3e-5 if args.config == "safe_trcg" else 3e-4
    optimizer = _optimizer_for(
        model,
        args.config,
        learning_rate=learning_rate,
        encoder_learning_rate=args.encoder_lr,
        weight_decay=args.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    loss_function = _safe_loss if args.config == "safe_trcg" else mlp_loss
    pos_weight_value = _positive_class_weight(bundle.labels[development.train_indices])
    pos_weight = torch.tensor(pos_weight_value, dtype=torch.float32, device=device)
    settings = {
        "pipeline_version": "p3-v1",
        "protocol": "inherited_pretrained_exploratory",
        "evaluation_classification": INHERITED_MODE_CLASSIFICATION,
        "development_encoder_overlap": True,
        "config": args.config,
        "seed": args.seed,
        "split_seed": args.split_seed,
        "n_folds": args.n_folds,
        "dev_fold": args.dev_fold,
        "batch_size": batch_size,
        "epochs": args.epochs,
        "patience": args.patience,
        "lr": learning_rate,
        "encoder_lr": args.encoder_lr,
        "weight_decay": args.weight_decay,
        "hidden_dim": args.hidden_dim,
        "fusion_dim": args.fusion_dim,
        "dropout": args.dropout,
        "prediction_hour": 48.0,
        "delta_t_definition": "48-cxr_hour",
        "development_source": "corrected_p1r_train_subject_grouped_fold",
        "historical_validation_accessed": False,
        "historical_test_accessed": False,
        "source_feature_cache": str(bundle.cache_path),
        "source_checkpoints": sources,
    }

    if args.smoke:
        sampler.set_epoch(1)
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scaler=scaler if device.type == "cuda" else None,
            device=device,
            pos_weight=pos_weight,
            loss_function=loss_function,
            max_batches=1,
        )
        dev_loss = smoke_validation_loss(
            model,
            dev_loader,
            device=device,
            pos_weight=pos_weight,
            loss_function=loss_function,
        )
        print(json.dumps({
            "smoke": "passed",
            "config": args.config,
            "train_loss": train_loss,
            "development_one_batch_loss": dev_loss,
            "parameters": counts,
            "test_accessed": False,
        }, indent=2))
        return None

    output = prepare_run_directory(args.output_dir, resume=args.resume)
    start_epoch = 1
    best_auprc = -1.0
    best_auroc = -1.0
    best_epoch = 0
    bad_epochs = 0
    history: list[dict[str, object]] = []
    if args.resume:
        restored = restore_last_checkpoint(
            output / "last.pt",
            model=model,
            optimizer=optimizer,
            scaler=scaler if device.type == "cuda" else None,
            expected_settings=settings,
            expected_split_fingerprint=development.fingerprint,
            device=device,
        )
        start_epoch = int(restored["epoch_next"])
        best_auprc = float(restored["best_auprc"])
        best_auroc = float(restored["best_auroc"])
        best_epoch = int(restored["best_epoch"])
        bad_epochs = int(restored["bad_epochs"])
        history = list(restored["history"])

    for epoch in range(start_epoch, args.epochs + 1):
        if bad_epochs >= args.patience:
            break
        sampler.set_epoch(epoch)
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scaler=scaler if device.type == "cuda" else None,
            device=device,
            pos_weight=pos_weight,
            loss_function=loss_function,
            max_batches=None,
        )
        dev_metrics, _ = evaluate_model(
            model,
            dev_loader,
            device=device,
            pos_weight=pos_weight,
            loss_function=loss_function,
        )
        improved = (
            dev_metrics["auprc"] > best_auprc + 1e-6
            or (
                abs(dev_metrics["auprc"] - best_auprc) <= 1e-6
                and dev_metrics["auroc"] > best_auroc + 1e-6
            )
        )
        if improved:
            best_auprc = dev_metrics["auprc"]
            best_auroc = dev_metrics["auroc"]
            best_epoch = epoch
            bad_epochs = 0
            atomic_torch_save({
                "checkpoint_version": "p3-v1",
                "model": model.state_dict(),
                "epoch": epoch,
                "development_metrics": dev_metrics,
                "settings": settings,
                "split_fingerprint": development.fingerprint,
                "parameter_counts": counts,
            }, output / "best.pt")
        else:
            bad_epochs += 1
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            **{f"dev_{name}": value for name, value in dev_metrics.items()},
            "best_epoch": best_epoch,
            "bad_epochs": bad_epochs,
        }
        history.append(row)
        _atomic_csv(history, output / "history.csv")
        save_last_checkpoint(
            output / "last.pt",
            model=model,
            optimizer=optimizer,
            scaler=scaler if device.type == "cuda" else None,
            training_state={
                "epoch_next": epoch + 1,
                "best_auprc": best_auprc,
                "best_auroc": best_auroc,
                "best_epoch": best_epoch,
                "bad_epochs": bad_epochs,
                "history": history,
            },
            settings=settings,
            split_fingerprint=development.fingerprint,
        )
        print(
            f"{args.config} epoch {epoch}: dev AUPRC={dev_metrics['auprc']:.5f} "
            f"AUROC={dev_metrics['auroc']:.5f} best={best_epoch} "
            f"patience={bad_epochs}/{args.patience}",
            flush=True,
        )

    best_path = output / "best.pt"
    if not best_path.is_file():
        raise RuntimeError("P3 training produced no best checkpoint")
    best = torch.load(best_path, map_location="cpu", weights_only=True)
    if best["settings"] != settings or best["split_fingerprint"] != development.fingerprint:
        raise RuntimeError("P3 best checkpoint provenance mismatch")
    model.load_state_dict(best["model"], strict=True)
    model.to(device)
    final_metrics, predictions = evaluate_model(
        model,
        dev_loader,
        device=device,
        pos_weight=pos_weight,
        loss_function=loss_function,
    )
    _atomic_csv(predictions, output / "development_predictions.csv")
    summary = {
        "pipeline_version": "p3-v1",
        "configuration": args.config,
        "evaluation_scope": "training_derived_subject_grouped_development_fold",
        "evaluation_classification": INHERITED_MODE_CLASSIFICATION,
        "development_encoder_overlap": True,
        "best_epoch": int(best["epoch"]),
        "development_metrics": final_metrics,
        "parameter_counts": counts,
        "positive_class_weight": pos_weight_value,
        "train_stays": int(len(development.train_indices)),
        "development_stays": int(len(development.dev_indices)),
        "split_fingerprint": development.fingerprint,
        "settings": settings,
        "best_checkpoint": str(best_path),
        "development_predictions": str(output / "development_predictions.csv"),
        "historical_validation_accessed": False,
        "historical_test_accessed": False,
    }
    atomic_json(summary, output / "summary.json")
    atomic_json(summary, output / "complete.json")
    return summary


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train P3 fusion configurations on a P1R training-derived development fold.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--config",
        required=True,
        choices=("frozen_mlp", "selective_mlp", "safe_trcg"),
    )
    parser.add_argument("--artifact-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=12046)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--dev-fold", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--encoder-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--fusion-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.patience < 1:
        parser.error("--epochs and --patience must be positive")
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be positive")
    return args


def main(argv: list[str] | None = None) -> None:
    run(parse_arguments(argv))


if __name__ == "__main__":
    main()
