"""Task 3 Stage 4C2: outcome-embargoed reliability-head fitting primitives.

NO CLI, no real-data discovery, no patient cache generation, no outer evaluation,
and no executable-approval creation are provided here. These functions operate
on caller-supplied arrays; the eventual real runner MUST load those arrays
through the sealed Stage 4C1 overlay and authenticate upstream checkpoints.
"""
from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

from professor_tasks.src.task3_head_models import (
    CELLS, TASK3_CELLS, TASK3_FOLDS, TASK3_SEEDS,
    Task3ReliabilityHead, assert_task3_scientific_cells,
    build_head, trainable_schema, trainable_state_sha256,
)

# Exactly the P4 trainer's 18 model fields. Identifiers are deliberately NOT
# model inputs; role and identity authentication precede this adapter.
MODEL_FIELDS = (
    "ehr_at_48", "ehr_at_cxr", "cxr", "cxr_age", "anchor_valid", "ehr_quality",
    "clinical_signed_standardized", "clinical_absolute_standardized", "clinical_pair_mask",
    "clinical_change_magnitude", "clinical_change_coverage",
    "clinical_post_observation_count", "clinical_post_variable_count",
    "clinical_change_available", "quality_proxy_normalized", "quality_proxy_available",
    "quality_proxy_low_reliability", "quality_proxy_any_available",
)
ROLE_NAMES = ("fit", "monitor")  # no calibration / outer role accepted here
EXPECTED_TRAINING = {
    "loss": "fit-label weighted BCE with logits",
    "positive_weight": "fit negatives / fit positives",
    "optimizer": "AdamW",
    "learning_rate": 3e-5,
    "weight_decay": 1e-4,
    "batch_size": 128,
    "accumulation_steps": 1,
    "epoch_limit": 30,
    "patience": 6,
    "dropout": 0.2,
    "hidden_dim": 128,
    "gradient_clip_norm": 1.0,
    "fit_role_only": True,
    "checkpoint_selection": {
        "role": "monitor", "primary": "auprc", "tie_break": "auroc",
        "outer_evaluation_used": False,
    },
    "upstream": {
        "reuse": "authenticated immutable P5 v6 EHR, CXR, representation, and temporal-alignment artifacts",
        "frozen": True, "encoder_retraining": False,
        "all_zero_p5_clinical_placeholders_rejected": True,
        "supplemental_clinical_cache_required": True,
    },
    "common_initialization": {
        "scope": "all primary and secondary cells within each fold and model seed",
        "seed": "model seed", "identical_trainable_state_required": True,
        "initial_state_sha256_required": True,
        "same_fit_sampler_order_required": True,
        "same_topology_and_parameter_count_required": True,
    },
}


def assert_locked_schedule(scientific: Mapping[str, Any]) -> None:
    assert_task3_scientific_cells(scientific)
    if scientific.get("training") != EXPECTED_TRAINING:
        raise ValueError("Task 3 hyperparameters differ from Stage 4B lock")
    cohort = scientific.get("cohort_and_roles", {})
    if (cohort.get("outer_folds") != list(TASK3_FOLDS)
            or cohort.get("model_seeds") != list(TASK3_SEEDS)
            or cohort.get("roles") != ["fit", "monitor", "calibration", "outer_evaluation"]):
        raise ValueError("Task 3 folds, seeds or roles differ from Stage 4B lock")
    evaluation = scientific.get("evaluation", {})
    if (evaluation.get("raw_predictions_primary") is not True
            or evaluation.get("primary_contrast") != "ac_vs_a"
            or evaluation.get("complete_schedule_required_before_release") is not True):
        raise ValueError("Task 3 outcome-embargo contract differs")
    calibration = scientific.get("calibration_sensitivity", {})
    if calibration.get("enabled_in_current_pending_protocol") is not False:
        raise ValueError("Task 3 calibration is not part of this schedule")


class Task3Dataset(Dataset):
    """Tensorized, authenticated-by-caller input; only fit/monitor accepted.

    Never substitute this class for Stage 4C1 identity+provenance verification.
    It does not know the source manifest, representation cache or approvals.
    """
    def __init__(self, arrays: Mapping[str, np.ndarray], *, role: str) -> None:
        if role not in ROLE_NAMES:
            raise PermissionError("Task 3 training cannot access calibration or outer outcomes")
        if not isinstance(arrays, Mapping):
            raise TypeError("Task 3 arrays must be a mapping")
        missing = (set(MODEL_FIELDS) | {"label"}) - set(arrays)
        if missing:
            raise ValueError(f"Task 3 training fields missing: {sorted(missing)}")
        labels = np.asarray(arrays["label"])
        if labels.ndim != 1 or labels.size == 0 or not np.isin(labels, [0, 1]).all():
            raise ValueError("Task 3 labels must be a nonempty binary vector")
        self.labels = torch.as_tensor(labels, dtype=torch.float32).clone()
        n = len(self.labels)
        self.features: dict[str, torch.Tensor] = {}
        for field in MODEL_FIELDS:
            value = np.asarray(arrays[field])
            if value.dtype.kind not in ("i", "u", "f", "b"):
                raise ValueError(f"Task 3 {field} is not numerical")
            if value.ndim not in (1, 2) or len(value) != n:
                raise ValueError(f"Task 3 {field} dimensionality or length mismatch")
            if not np.isfinite(value).all():
                raise ValueError(f"Task 3 {field} contains nonfinite values")
            self.features[field] = torch.as_tensor(value, dtype=torch.float32).clone()
        for field, width in (("ehr_at_48", 128), ("ehr_at_cxr", 128),
                             ("cxr", 512), ("ehr_quality", 5),
                             ("clinical_signed_standardized", 10),
                             ("clinical_absolute_standardized", 10),
                             ("clinical_pair_mask", 10),
                             ("quality_proxy_normalized", 10),
                             ("quality_proxy_available", 10)):
            if self.features[field].shape != (n, width):
                raise ValueError(f"Task 3 {field} has invalid feature width")
        for field in (set(MODEL_FIELDS) - {
            "ehr_at_48", "ehr_at_cxr", "cxr", "ehr_quality",
            "clinical_signed_standardized", "clinical_absolute_standardized",
            "clinical_pair_mask", "quality_proxy_normalized", "quality_proxy_available",
        }):
            if self.features[field].shape != (n,):
                raise ValueError(f"Task 3 {field} must be a scalar per row")
        for field in ("clinical_pair_mask", "clinical_change_available", "anchor_valid"):
            if not torch.isin(self.features[field], torch.tensor([0., 1.])).all():
                raise ValueError(f"Task 3 {field} must be binary")
        pair = self.features["clinical_pair_mask"]
        avail = self.features["clinical_change_available"]
        if not torch.equal((pair.sum(dim=1) > 0).float(), avail):
            raise ValueError("Task 3 clinical availability mask mismatch")
        age = self.features["cxr_age"]
        if bool(((age < 0) | (age > 48)).any()):
            raise ValueError("Task 3 image age outside 0..48")
        self.role = role

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int):
        return {key: arr[i] for key, arr in self.features.items()}, self.labels[i]


class SharedEpochSampler(Sampler[int]):
    """P4-compatible epoch permutation; variant name intentionally absent."""
    def __init__(self, size: int, seed: int) -> None:
        if size < 1 or seed not in TASK3_SEEDS:
            raise ValueError("Task 3 sampler size/seed invalid")
        self.size = int(size)
        self.seed = int(seed)
        self.epoch = 1

    def set_epoch(self, epoch: int) -> None:
        if epoch < 1:
            raise ValueError("Task 3 epoch must start from 1")
        self.epoch = int(epoch)

    def __iter__(self):
        return iter(np.random.default_rng(self.seed + self.epoch)
                    .permutation(self.size).tolist())

    def __len__(self):
        return self.size


def fit_positive_weight(labels: torch.Tensor) -> torch.Tensor:
    if labels.ndim != 1 or not bool(torch.isin(labels, torch.tensor([0., 1.])).all()):
        raise ValueError("Task 3 fit targets must be binary")
    positives = int(labels.sum().item())
    negatives = len(labels) - positives
    if min(positives, negatives) < 1:
        raise ValueError("Task 3 fit role requires both classes")
    return torch.tensor(negatives / positives, dtype=torch.float32)


def weighted_bce_sum(logits: torch.Tensor, labels: torch.Tensor, *, pos_weight: torch.Tensor) -> torch.Tensor:
    logits = logits.float().reshape(-1)
    labels = labels.float().reshape(-1)
    if logits.shape != labels.shape or not torch.isfinite(logits).all():
        raise ValueError("Task 3 logits/labels mismatch")
    return F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_weight, reduction="sum")


def _device_batch(inputs: Mapping[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {name: value.to(device, non_blocking=False) for name, value in inputs.items()}


def fit_epoch(
    model: Task3ReliabilityHead, loader: DataLoader, optimizer: torch.optim.Optimizer,
    *, device: torch.device, pos_weight: torch.Tensor, accumulation_steps: int = 1,
) -> float:
    if accumulation_steps != 1:
        raise ValueError("Task 3 locked accumulation steps must equal 1")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss, n = 0.0, 0
    trainable = [p for p in model.parameters() if p.requires_grad]
    for features, labels in loader:
        features = _device_batch(features, device)
        labels = labels.to(device)
        logits = model(features)["logits"]
        loss_sum = weighted_bce_sum(logits, labels, pos_weight=pos_weight)
        if not torch.isfinite(loss_sum):
            raise RuntimeError("Task 3 fit loss is nonfinite")
        loss_sum.backward()
        batch_n = int(labels.numel())
        for parameter in trainable:
            if parameter.grad is not None:
                parameter.grad.div_(batch_n)
        nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        n += batch_n
        total_loss += float(loss_sum.detach().cpu())
    if not n:
        raise ValueError("Task 3 fit dataset is empty")
    return total_loss / n


@torch.no_grad()
def monitor_epoch(
    model: Task3ReliabilityHead, loader: DataLoader, *, device: torch.device,
    pos_weight: torch.Tensor,
) -> dict[str, float]:
    model.eval()
    ys: list[float] = []
    ps: list[float] = []
    loss_sum, n = 0.0, 0
    for features, labels in loader:
        x = _device_batch(features, device)
        y = labels.to(device)
        logits = model(x)["logits"]
        batch_loss = weighted_bce_sum(logits, y, pos_weight=pos_weight)
        prob = torch.sigmoid(logits).cpu().numpy()
        ys.extend(labels.numpy().tolist())
        ps.extend(prob.tolist())
        loss_sum += float(batch_loss.cpu())
        n += len(labels)
    if n < 2 or len(set(ys)) != 2:
        raise ValueError("Task 3 monitor requires both classes")
    result = {
        "auprc": float(average_precision_score(ys, ps)),
        "auroc": float(roc_auc_score(ys, ps)),
        "loss": float(loss_sum / n),
    }
    if not all(np.isfinite(list(result.values()))):
        raise ValueError("Task 3 monitor metrics are nonfinite")
    return result


def monitor_is_better(metrics: Mapping[str, float], *, best_ap: float, best_auc: float) -> bool:
    ap = float(metrics["auprc"])
    auc = float(metrics["auroc"])
    return ap > best_ap + 1e-6 or (abs(ap - best_ap) <= 1e-6 and auc > best_auc + 1e-6)


@dataclass
class FitResult:
    cell: str
    fold: int
    seed: int
    initial_state_sha256: str
    best_epoch: int
    best_monitor: dict[str, float]
    best_state_dict: dict[str, torch.Tensor]
    epochs_completed: int
    history: list[dict[str, float | int]]
    # No patient-level outcomes, identifiers or outer/calibration metrics are exposed.


def train_head_core(
    *, cell: str, fold: int, seed: int, fit: Task3Dataset,
    monitor: Task3Dataset, ehr_head: nn.Module, alignment: nn.Module,
    device: str = "cpu", max_epochs: int = 30, patience: int = 6,
) -> FitResult:
    """Pure, disk-free model-fitting core; real callers require a future sealed runner.

    This function does not verify the provenance of inputs/dependencies. It is
    exported for synthetic tests and a future authenticated orchestration layer;
    it MUST NOT be called directly on patient-bearing arrays.
    """
    if cell not in CELLS or fold not in TASK3_FOLDS or seed not in TASK3_SEEDS:
        raise ValueError("Task 3 cell/fold/seed not prespecified")
    if fit.role != "fit" or monitor.role != "monitor":
        raise PermissionError("Task 3 fit/monitor roles mismatched")
    if max_epochs < 1 or max_epochs > 30 or patience != 6:
        raise ValueError("Task 3 epoch/patience settings conflict with lock")
    target = torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Task 3 CUDA requested but unavailable")
    devices = [target.index if target.index is not None else torch.cuda.current_device()] if target.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        model = build_head(cell, ehr_head=ehr_head, alignment=alignment, seed=seed).to(target)
        initial_hash = trainable_state_sha256(model)
        pos_weight = fit_positive_weight(fit.labels).to(target)
        sampler = SharedEpochSampler(len(fit), seed)
        fit_loader = DataLoader(fit, batch_size=128, sampler=sampler, num_workers=0)
        monitor_loader = DataLoader(monitor, batch_size=128, shuffle=False, num_workers=0)
        optimizer = torch.optim.AdamW(
            (p for p in model.parameters() if p.requires_grad), lr=3e-5, weight_decay=1e-4,
        )
        best_ap, best_auc = -1.0, -1.0
        best_epoch, bad_epochs = 0, 0
        best_state: dict[str, torch.Tensor] = {}
        best_monitor: dict[str, float] = {}
        history: list[dict[str, float | int]] = []
        for epoch in range(1, max_epochs + 1):
            sampler.set_epoch(epoch)
            fit_loss = fit_epoch(model, fit_loader, optimizer, device=target, pos_weight=pos_weight)
            measured = monitor_epoch(model, monitor_loader, device=target, pos_weight=pos_weight)
            if monitor_is_better(measured, best_ap=best_ap, best_auc=best_auc):
                best_ap, best_auc = measured["auprc"], measured["auroc"]
                best_monitor = measured
                best_epoch = epoch
                bad_epochs = 0
                best_state = {name: value.detach().cpu().clone()
                              for name, value in model.state_dict().items()}
            else:
                bad_epochs += 1
            history.append({"epoch": epoch, "fit_loss": fit_loss,
                            "monitor_auprc": measured["auprc"],
                            "monitor_auroc": measured["auroc"],
                            "best_epoch": best_epoch, "bad_epochs": bad_epochs})
            if bad_epochs >= patience:
                break
        if best_epoch < 1:
            raise RuntimeError("Task 3 no monitor-selected checkpoint")
        return FitResult(cell, fold, seed, initial_hash, best_epoch,
                         best_monitor, best_state, len(history), history)


def training_matrix() -> tuple[tuple[int, int, str], ...]:
    return tuple((fold, seed, cell) for fold in TASK3_FOLDS
                 for seed in TASK3_SEEDS for cell in TASK3_CELLS)


def require_training_runtime_authorization(
    authorization_path: str, *, expected_context: Any,
) -> Mapping[str, Any]:
    """Fail-closed early gate for the future runner; does NOT load patient data.

    The future runtime must additionally verify: each EHR file-to-stay binding,
    the P5 checkpoint completion wrappers, and Stage 4C1 overlay identity.
    """
    from pathlib import Path
    path = Path(authorization_path)
    if not path.name.endswith(".APPROVED.json") or not path.is_file():
        raise FileNotFoundError("Task 3 approved training authorization is missing")
    from p5.hashing import file_sha256
    from professor_tasks.src.task3_clinical_cache import require_task3_authorization

    approved = require_task3_authorization(
        authorization_path, operation="training", expected_context=expected_context,
    )
    readiness = approved.get("implementation_readiness", {})
    binding = readiness.get("stage4c2_source_files")
    expected_files = {
        "professor_tasks/src/task3_head_models.py": file_sha256(Path(__file__).with_name("task3_head_models.py")),
        "professor_tasks/src/task3_head_training.py": file_sha256(Path(__file__)),
    }
    if binding != expected_files:
        raise ValueError("Task 3 Stage 4C2 source is not hash-bound in the approved manifest")
    if readiness.get("training_authorized") is not True:
        raise PermissionError("Task 3 training approval flag absent")
    return approved
