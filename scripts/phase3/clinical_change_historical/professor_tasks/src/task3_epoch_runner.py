"""Stage 4C2 eight-cell authenticated fit/monitor trainer with immutable epochs.

No CLI, cache creation, calibration, outer evaluation, or approval creation.
Public entry requires a genuine Task 3 APPROVED authorization and verified P5
runtime. Lower-level train_one_head is for synthetic tests and is NOT a
patient-data entrypoint. The approval manifest must hash-bind this source.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn
from torch.utils.data import DataLoader

from professor_tasks.src.task3_head_models import (
    TASK3_CELLS, TASK3_FOLDS, TASK3_SEEDS,
    build_head, verify_common_initialization, trainable_state_sha256,
)
from professor_tasks.src.task3_head_training import (
    EXPECTED_TRAINING, SharedEpochSampler, Task3Dataset,
    fit_epoch, fit_positive_weight, monitor_epoch, monitor_is_better,
    require_training_runtime_authorization,
)
from professor_tasks.src.task3_head_artifacts import (
    HeadCheckpointBinding, load_latest, save_epoch, seal_training_complete,
)


@dataclass(frozen=True)
class TrainingSummary:
    fold: int
    seed: int
    cell: str
    status: str
    epochs_completed: int
    best_epoch: int
    monitor_auprc: float
    monitor_auroc: float
    # No patient IDs, outer metrics, or row-level predictions.


def train_one_head(
    *, cell: str, fold: int, seed: int, model: nn.Module,
    fit: Task3Dataset, monitor: Task3Dataset,
    binding: HeadCheckpointBinding, run_root: str | Path,
    generated_root: str | Path, device: str = "cpu",
) -> TrainingSummary:
    """Resumable epoch loop for pre-authenticated data; synthetic-test callable.

    NEVER call this on patient data directly. Public real-data entry is
    `run_authorized_fold_seed`, which performs the live approval and P5 gates.
    """
    if cell not in TASK3_CELLS or fold not in TASK3_FOLDS or seed not in TASK3_SEEDS:
        raise ValueError("Task 3 run outside locked cell/fold/seed schedule")
    if (binding.fold, binding.seed, binding.cell) != (fold, seed, cell):
        raise ValueError("Task 3 training/checkpoint identity mismatch")
    if fit.role != "fit" or monitor.role != "monitor":
        raise PermissionError("Task 3 head training requires only fit/monitor roles")
    if trainable_state_sha256(model) != binding.initial_trainable_state_sha256:
        raise ValueError("Task 3 head initial state differs from common initialization binding")
    dev = torch.device(device)
    if dev.type not in ("cpu", "cuda") or (dev.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError("Task 3 training device is unavailable or unsupported")
    gpu_devices = [dev.index if dev.index is not None else torch.cuda.current_device()] if dev.type == "cuda" else []
    run_dir = Path(run_root)

    with torch.random.fork_rng(devices=gpu_devices):
        torch.manual_seed(seed)
        model = model.to(dev)
        optimizer = torch.optim.AdamW(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            lr=3e-5, weight_decay=1e-4,
        )
        weight = fit_positive_weight(fit.labels).to(dev)
        sampler = SharedEpochSampler(len(fit), seed)
        fit_loader = DataLoader(fit, batch_size=128, sampler=sampler, num_workers=0)
        monitor_loader = DataLoader(monitor, batch_size=128, shuffle=False, num_workers=0)
        checkpoint, _ = load_latest(run_dir, binding, generated_root=generated_root)
        if checkpoint is None:
            best_ap = best_auc = -1.0
            best_epoch = bad_epochs = 0
            best_state: dict[str, torch.Tensor] = {}
            best_monitor: dict[str, float] = {}
            history: list[dict[str, float | int]] = []
            first_epoch = 1
        else:
            model.load_state_dict(checkpoint["model_state"], strict=True)
            optimizer.load_state_dict(checkpoint["optimizer_state"])
            best_epoch = int(checkpoint["best_epoch"])
            best_monitor = dict(checkpoint["best_monitor"])
            best_ap, best_auc = float(best_monitor["auprc"]), float(best_monitor["auroc"])
            best_state = dict(checkpoint["best_state"])
            bad_epochs = int(checkpoint["bad_epochs"])
            history = list(checkpoint["history"])
            first_epoch = int(checkpoint["epoch"]) + 1
            torch.set_rng_state(checkpoint["cpu_rng_state"].cpu())
            if dev.type == "cuda":
                if "cuda_rng_state" not in checkpoint:
                    raise ValueError("Task 3 CUDA resume missing RNG state")
                torch.cuda.set_rng_state(checkpoint["cuda_rng_state"].cpu(), device=dev)

        marker = run_dir / "training.complete.json"
        if marker.exists():
            # load_latest authenticated both the epoch chain and completion.
            return TrainingSummary(fold, seed, cell, "already_complete", len(history),
                                   best_epoch, best_ap, best_auc)

        for epoch in range(first_epoch, 31):
            if bad_epochs >= 6:
                break
            sampler.set_epoch(epoch)
            loss = fit_epoch(model, fit_loader, optimizer, device=dev, pos_weight=weight)
            measured = monitor_epoch(model, monitor_loader, device=dev, pos_weight=weight)
            if monitor_is_better(measured, best_ap=best_ap, best_auc=best_auc):
                best_ap = float(measured["auprc"])
                best_auc = float(measured["auroc"])
                best_epoch = epoch
                best_monitor = dict(measured)
                best_state = {name: item.detach().cpu().clone()
                              for name, item in model.state_dict().items()}
                bad_epochs = 0
            else:
                bad_epochs += 1
            history.append({
                "epoch": epoch, "fit_loss": float(loss),
                "monitor_auprc": float(measured["auprc"]),
                "monitor_auroc": float(measured["auroc"]),
                "best_epoch": best_epoch, "bad_epochs": bad_epochs,
            })
            current = {
                "epoch": epoch,
                "model_state": {name: value.detach().cpu().clone()
                                for name, value in model.state_dict().items()},
                "optimizer_state": copy.deepcopy(optimizer.state_dict()),
                "best_state": best_state,
                "best_epoch": best_epoch,
                "best_monitor": best_monitor,
                "bad_epochs": bad_epochs,
                "history": list(history),
                "cpu_rng_state": torch.get_rng_state().clone(),
            }
            if dev.type == "cuda":
                current["cuda_rng_state"] = torch.cuda.get_rng_state(device=dev).cpu()
            save_epoch(run_dir, binding, epoch, current, generated_root=generated_root)

        if not history or best_epoch == 0:
            raise RuntimeError("Task 3 head training completed without monitor selection")
        if bad_epochs >= 6:
            reason = "early_stopping"
        elif len(history) == 30:
            reason = "max_epochs"
        else:
            raise RuntimeError("Task 3 stopped outside the locked early-stopping/epoch policy")
        seal_training_complete(run_dir, binding, generated_root=generated_root,
                               best_epoch=best_epoch, stop_reason=reason)
        return TrainingSummary(fold, seed, cell, "complete", len(history),
                               best_epoch, best_ap, best_auc)


def _hash_current_sources() -> dict[str, str]:
    from p5.hashing import file_sha256
    root = Path(__file__).resolve().parents[2]
    sources = (
        "professor_tasks/src/task3_head_models.py",
        "professor_tasks/src/task3_head_training.py",
        "professor_tasks/src/task3_runtime_bridge.py",
        "professor_tasks/src/task3_head_artifacts.py",
        "professor_tasks/src/task3_epoch_runner.py",
    )
    return {name: file_sha256(root / name) for name in sources}


def run_authorized_fold_seed(
    *, runtime: Any, cache_context: Any,
    authorization_path: str | Path, generated_root: str | Path,
    clinical_scaler_hash: str,
    clinical_cache_paths: Mapping[str, tuple[str | Path, str | Path]],
    representation_sources: Mapping[str, tuple[str | Path, str | Path]],
    device: str = "cpu",
) -> tuple[TrainingSummary, ...]:
    """Only real-data training entry. Cannot run with the present PENDING protocol.

    The expected successor manifest must bind the exact new source hashes and
    have genuine Task 3 training authorization. No outer arrays are loaded.
    """
    from p5.hashing import canonical_hash
    from professor_tasks.src.task3_runtime_bridge import load_authorized_training_inputs
    from professor_tasks.src.task3_clinical_cache import GENERATED_ROOT

    if Path(generated_root).resolve() != GENERATED_ROOT.resolve():
        raise ValueError("Task 3 output root must be professor_tasks/generated, never original P5")
    # Check authentication and all local source bytes BEFORE the patient loader.
    approved = require_training_runtime_authorization(str(authorization_path), expected_context=cache_context)
    source_hashes = _hash_current_sources()
    readiness = approved.get("implementation_readiness", {})
    if (readiness.get("stage4c2_runner_source_files") != source_hashes
            or readiness.get("stage4c2_runner_source_sha256") != canonical_hash(source_hashes)):
        raise ValueError("Task 3 epoch-runner implementation is not hash-bound in the approval")
    if runtime.outer_fold != cache_context.fold or runtime.seed not in TASK3_SEEDS:
        raise ValueError("Task 3 run fold/seed incompatible with authenticated cache context")
    data = load_authorized_training_inputs(
        runtime=runtime, cache_context=cache_context,
        authorization_path=authorization_path, generated_root=generated_root,
        scaler_hash=clinical_scaler_hash, clinical_cache_paths=clinical_cache_paths,
        representation_sources=representation_sources,
    )
    # Build and verify all eight initial states before ANY training writes.
    heads = {
        cell: build_head(cell, ehr_head=data.ehr_head, alignment=data.alignment, seed=runtime.seed)
        for cell in TASK3_CELLS
    }
    initial_hash, _ = verify_common_initialization(heads)
    inventory = approved["_verified_upstream_inventory_entries"]
    f, s = int(runtime.outer_fold), int(runtime.seed)
    entry_pair_hash = canonical_hash({
        role: inventory[f"fold{f}/seed{s}/{role}"] for role in ("fit", "monitor")
    })
    settings_hash = canonical_hash(EXPECTED_TRAINING)
    sources_hash = canonical_hash(source_hashes)
    summaries: list[TrainingSummary] = []
    for cell in TASK3_CELLS:
        # Recheck approval before every individual model. Each head has its
        # own RNG fork and identical fit epoch sampler.
        require_training_runtime_authorization(str(authorization_path), expected_context=cache_context)
        binding = HeadCheckpointBinding(
            fold=f, seed=s, cell=cell,
            task3_authorization_seal_sha256=cache_context.task3_authorization_seal_sha256,
            task3_scientific_configuration_sha256=approved["scientific_configuration_sha256"],
            p5_protocol_seal_sha256=cache_context.protocol_seal_sha256,
            p5_split_fingerprint_sha256=cache_context.split_fingerprint,
            upstream_inventory_entry_sha256=entry_pair_hash,
            fit_clinical_cache_sha256=data.provenance["fit_cache_sha256"],
            monitor_clinical_cache_sha256=data.provenance["monitor_cache_sha256"],
            fit_representation_sha256=data.provenance["fit_representation_sha256"],
            monitor_representation_sha256=data.provenance["monitor_representation_sha256"],
            clinical_scaler_sha256=clinical_scaler_hash,
            initial_trainable_state_sha256=initial_hash,
            training_settings_sha256=settings_hash,
            training_source_sha256=sources_hash,
        )
        directory = Path(generated_root).resolve() / "task3_head_runs" / f"fold{f}" / f"seed{s}" / cell
        summaries.append(train_one_head(
            cell=cell, fold=f, seed=s, model=heads[cell],
            fit=data.fit, monitor=data.monitor, binding=binding,
            run_root=directory, generated_root=generated_root,
            device=device,
        ))
    return tuple(summaries)
