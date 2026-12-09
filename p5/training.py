"""Reusable, fail-closed P5 fit/monitor training primitives.

This module deliberately has no real-cohort loader. Phase 2B must connect these
primitives only after an approved successor protocol and eligible-fold ledger
exist.
"""
from __future__ import annotations

import json
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from p3.metrics import binary_metrics
from p5.hashing import canonical_hash, file_sha256, seal_record, verify_record_seal
from p5.modeling import MODEL_SPECS, loss_mode, loss_sum_for_primary
from p5.splitting import GENERATED_ROOT


TRAINING_CHECKPOINT_VERSION = "p5-training-checkpoint-v1"
TRAINING_COMPLETION_VERSION = "p5-training-completion-v1"


def _is_sha256(value: Any) -> bool:
    text = str(value).lower()
    return len(text) == 64 and all(c in "0123456789abcdef" for c in text)


@dataclass(frozen=True)
class TrainingContract:
    protocol_version: str
    protocol_seal_sha256: str
    ledger_sha256: str
    split_fingerprint: str
    source_code_sha256: str
    configuration_sha256: str
    upstream_hashes: dict[str, str]
    training_settings: dict[str, Any]
    model_name: str
    seed: int
    loss_mode: str
    preprocessing_fit_subject_hash: str
    fit_subject_hash: str
    monitor_subject_hash: str
    historical_validation_accessed: bool
    historical_test_accessed: bool
    outer_evaluation_accessed: bool
    authorization_status: str
    synthetic_test_only: bool
    training_role: str = "fit"
    checkpoint_selection_role: str = "monitor"
    calibration_accessed_during_training: bool = False

    @property
    def fingerprint(self) -> str:
        return canonical_hash(asdict(self))


def validate_training_contract(
    contract: TrainingContract,
    *,
    expected_model: str,
    expected_seed: int,
) -> str:
    if expected_model not in MODEL_SPECS or contract.model_name != expected_model:
        raise ValueError("P5 training contract model mismatch")
    if int(contract.seed) != int(expected_seed):
        raise ValueError("P5 training contract seed mismatch")
    if contract.loss_mode != loss_mode(expected_model):
        raise ValueError("P5 training contract loss mode mismatch")
    if contract.synthetic_test_only:
        if contract.authorization_status != "SYNTHETIC_TEST_ONLY" or not contract.protocol_version.endswith(
            "synthetic-test"
        ):
            raise PermissionError("P5 synthetic training contract is not explicitly test-only")
    elif contract.authorization_status != "APPROVED":
        raise PermissionError("P5 production training contract is not approved")
    required_settings = {
        "learning_rate", "weight_decay", "batch_size", "accumulation_steps",
        "epoch_limit", "patience",
    }
    if set(contract.training_settings) != required_settings:
        raise ValueError("P5 training contract settings are incomplete or unexpected")
    hash_fields = (
        contract.protocol_seal_sha256, contract.ledger_sha256,
        contract.split_fingerprint, contract.source_code_sha256,
        contract.configuration_sha256, contract.preprocessing_fit_subject_hash,
        contract.fit_subject_hash, contract.monitor_subject_hash,
        *contract.upstream_hashes.values(),
    )
    if any(not _is_sha256(value) for value in hash_fields):
        raise ValueError("P5 training contract contains an invalid SHA-256")
    if contract.preprocessing_fit_subject_hash != contract.fit_subject_hash:
        raise ValueError("P5 learned preprocessing is not bound to fit subjects only")
    if contract.fit_subject_hash == contract.monitor_subject_hash:
        raise ValueError("P5 fit and monitor subject fingerprints must differ")
    if contract.historical_validation_accessed or contract.historical_test_accessed:
        raise ValueError("P5 training contract accessed historical evaluation data")
    if contract.outer_evaluation_accessed:
        raise ValueError("P5 training contract accessed outer evaluation")
    if contract.calibration_accessed_during_training:
        raise ValueError("P5 training contract accessed calibration during fitting")
    if contract.training_role != "fit" or contract.checkpoint_selection_role != "monitor":
        raise ValueError("P5 fitting/selection roles are not fit/monitor")
    return contract.fingerprint


class RoleTensorDataset(Dataset):
    """Identifier-free tensors plus role/preprocessing fingerprints."""
    def __init__(
        self,
        features: Mapping[str, Any],
        labels: Any,
        *,
        role: str,
        subject_hash: str,
        preprocessing_fit_subject_hash: str,
        synthetic_only: bool = False,
    ) -> None:
        if role not in {"fit", "monitor", "calibration", "outer_evaluation"}:
            raise ValueError("P5 dataset role is invalid")
        if not _is_sha256(subject_hash) or not _is_sha256(preprocessing_fit_subject_hash):
            raise ValueError("P5 dataset role/preprocessing hash is invalid")
        self.features = {
            name: torch.as_tensor(np.asarray(value), dtype=torch.float32)
            for name, value in features.items()
        }
        self.labels = torch.as_tensor(np.asarray(labels), dtype=torch.float32).reshape(-1)
        if not self.features or len(self.labels) < 1 or any(
            len(value) != len(self.labels) for value in self.features.values()
        ):
            raise ValueError("P5 dataset features and labels are empty or unaligned")
        if not torch.isin(self.labels, torch.tensor([0.0, 1.0])).all() or any(
            not torch.isfinite(value).all() for value in self.features.values()
        ):
            raise ValueError("P5 dataset contains invalid labels or features")
        self.role = role
        self.subject_hash = subject_hash
        self.preprocessing_fit_subject_hash = preprocessing_fit_subject_hash
        self.synthetic_only = bool(synthetic_only)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        return ({name: value[index] for name, value in self.features.items()}, self.labels[index])


def validate_training_loaders(
    fit_loader: DataLoader,
    monitor_loader: DataLoader,
    contract: TrainingContract,
) -> None:
    fit = fit_loader.dataset
    monitor = monitor_loader.dataset
    required = ("role", "subject_hash", "preprocessing_fit_subject_hash")
    if any(not hasattr(dataset, name) for dataset in (fit, monitor) for name in required):
        raise ValueError("P5 role-bound dataset metadata is missing")
    if fit.role != "fit" or monitor.role != "monitor":
        raise ValueError("P5 training loaders are not fit/monitor scoped")
    if fit.subject_hash != contract.fit_subject_hash or monitor.subject_hash != contract.monitor_subject_hash:
        raise ValueError("P5 training loader subject fingerprint mismatch")
    if fit.preprocessing_fit_subject_hash != contract.fit_subject_hash or (
        monitor.preprocessing_fit_subject_hash != contract.fit_subject_hash
    ):
        raise ValueError("P5 loaders do not use frozen fit-only preprocessing")
    if contract.synthetic_test_only and not (fit.synthetic_only and monitor.synthetic_only):
        raise PermissionError("P5 synthetic contract cannot consume non-synthetic datasets")
    if not contract.synthetic_test_only and (fit.synthetic_only or monitor.synthetic_only):
        raise ValueError("P5 production contract cannot consume synthetic test datasets")


def _normalized_model_training_settings(model_name: str, manifest: Mapping[str, Any]) -> dict[str, Any]:
    recipe = (
        manifest["upstream_training"]["ehr_encoder"]
        if model_name == "ehr" else manifest["model_recipes"][model_name]
    )
    return {
        "learning_rate": float(recipe["learning_rate"]),
        "weight_decay": float(recipe["weight_decay"]),
        "batch_size": int(recipe["batch_size"]),
        "accumulation_steps": int(recipe.get("accumulation_steps", 1)),
        "epoch_limit": int(recipe["epoch_limit"]),
        "patience": int(recipe["patience"]),
    }


def build_authorized_training_contract(
    manifest: Mapping[str, Any],
    ledger: Mapping[str, Any],
    ledger_sha256: str,
    *,
    outer_fold: int,
    seed: int,
    model_name: str,
    split_fingerprint: str,
    fit_subject_hash: str,
    monitor_subject_hash: str,
    preprocessing_fit_subject_hash: str,
    upstream_hashes: Mapping[str, str],
    source_artifact_hashes: Mapping[str, str],
) -> TrainingContract:
    """Construct a production contract only after the full P5 gate passes."""
    from p5.phase2_protocol import require_phase2_training_authorization

    require_phase2_training_authorization(
        manifest, ledger, ledger_sha256, outer_fold=outer_fold, seed=seed,
        source_artifact_hashes=source_artifact_hashes,
    )
    if model_name not in manifest["models"]:
        raise ValueError("P5 model is not declared by the approved protocol")
    contract = TrainingContract(
        protocol_version=str(manifest["protocol_version"]),
        protocol_seal_sha256=str(manifest["seal_sha256"]),
        ledger_sha256=str(ledger_sha256), split_fingerprint=str(split_fingerprint),
        source_code_sha256=str(manifest["hashes"]["source_code_sha256"]),
        configuration_sha256=str(manifest["hashes"]["configuration_sha256"]),
        upstream_hashes=dict(upstream_hashes),
        training_settings=_normalized_model_training_settings(model_name, manifest),
        model_name=model_name, seed=int(seed),
        loss_mode=str(manifest["model_recipes"][model_name]["loss"]),
        preprocessing_fit_subject_hash=str(preprocessing_fit_subject_hash),
        fit_subject_hash=str(fit_subject_hash), monitor_subject_hash=str(monitor_subject_hash),
        historical_validation_accessed=False, historical_test_accessed=False,
        outer_evaluation_accessed=False, authorization_status="APPROVED",
        synthetic_test_only=False,
    )
    validate_training_contract(contract, expected_model=model_name, expected_seed=seed)
    return contract


def configure_reproducibility(seed: int, *, device: torch.device) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        torch.cuda.manual_seed_all(int(seed))


def _move(batch: Mapping[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {name: value.to(device) for name, value in batch.items()}


def train_accumulation_epoch(
    model_name: str,
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    *,
    device: torch.device,
    fit_pos_weight: torch.Tensor,
    accumulation_steps: int,
) -> float:
    if accumulation_steps < 1 or len(loader) < 1:
        raise ValueError("P5 accumulation settings or fit loader are invalid")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    total_loss, total_samples, group_samples = 0.0, 0, 0
    for index, (features, labels) in enumerate(loader):
        batch = _move(features, device)
        y = labels.to(device).float().reshape(-1)
        output = model(batch)
        loss_sum = loss_sum_for_primary(
            model_name, output, batch, y, fit_pos_weight=fit_pos_weight,
        )
        if not torch.isfinite(loss_sum) or float(loss_sum.detach()) < 0:
            raise RuntimeError("P5 supervised loss is nonfinite or negative")
        loss_sum.backward()
        count = len(y)
        group_samples += count
        total_samples += count
        total_loss += float(loss_sum.detach().cpu())
        if (index + 1) % int(accumulation_steps) == 0 or index + 1 == len(loader):
            if group_samples < 1:
                raise RuntimeError("P5 gradient accumulation group is empty")
            for parameter in trainable:
                if parameter.grad is not None:
                    parameter.grad.div_(group_samples)
            nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            group_samples = 0
    if total_samples < 1:
        raise RuntimeError("P5 fit loader yielded no samples")
    return total_loss / total_samples


@torch.inference_mode()
def evaluate_monitor(
    model_name: str,
    model: nn.Module,
    loader: DataLoader,
    *,
    device: torch.device,
    fit_pos_weight: torch.Tensor,
) -> dict[str, float]:
    if len(loader) < 1:
        raise ValueError("P5 monitor loader is empty")
    model.eval()
    labels_out: list[float] = []
    probabilities: list[float] = []
    total_loss, total_samples = 0.0, 0
    for features, labels in loader:
        batch = _move(features, device)
        y = labels.to(device).float().reshape(-1)
        output = model(batch)
        loss_sum = loss_sum_for_primary(
            model_name, output, batch, y, fit_pos_weight=fit_pos_weight,
        )
        if not torch.isfinite(loss_sum):
            raise RuntimeError("P5 monitor loss is nonfinite")
        logits = output["logits"].float().reshape(-1)
        labels_out.extend(y.cpu().tolist())
        probabilities.extend(torch.sigmoid(logits).cpu().tolist())
        total_loss += float(loss_sum.cpu())
        total_samples += len(y)
    result = binary_metrics(np.asarray(labels_out), np.asarray(probabilities))
    result["loss"] = total_loss / total_samples
    return result


def _atomic_torch_save(payload: Mapping[str, Any], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    torch.save(dict(payload), temporary)
    os.replace(temporary, destination)


def _atomic_json(payload: Mapping[str, Any], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, destination)


def save_training_checkpoint(
    checkpoint_path: str | Path,
    sidecar_path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    contract: TrainingContract,
    training_state: Mapping[str, Any],
) -> None:
    validate_training_contract(contract, expected_model=contract.model_name, expected_seed=contract.seed)
    checkpoint = Path(checkpoint_path)
    sidecar = Path(sidecar_path)
    payload = {
        "checkpoint_version": TRAINING_CHECKPOINT_VERSION,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "contract": asdict(contract),
        "training_state": dict(training_state),
        "torch_rng": torch.random.get_rng_state(),
        "numpy_rng": np.random.get_state(),
        "python_rng": random.getstate(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    _atomic_torch_save(payload, checkpoint)
    _atomic_json(seal_record({
        "status": "epoch_checkpoint",
        "checkpoint_version": TRAINING_CHECKPOINT_VERSION,
        "checkpoint_sha256": file_sha256(checkpoint),
        "contract_sha256": contract.fingerprint,
    }), sidecar)


def restore_training_checkpoint(
    checkpoint_path: str | Path,
    sidecar_path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    expected_contract: TrainingContract,
) -> dict[str, Any]:
    validate_training_contract(
        expected_contract, expected_model=expected_contract.model_name,
        expected_seed=expected_contract.seed,
    )
    checkpoint, sidecar = Path(checkpoint_path), Path(sidecar_path)
    if not checkpoint.is_file() or not sidecar.is_file():
        raise FileNotFoundError("P5 resume checkpoint pair is incomplete")
    marker = json.loads(sidecar.read_text(encoding="utf-8"))
    verify_record_seal(marker, label="P5 training checkpoint sidecar")
    if marker.get("checkpoint_sha256") != file_sha256(checkpoint):
        raise ValueError("P5 resume checkpoint hash mismatch")
    if marker.get("contract_sha256") != expected_contract.fingerprint:
        raise ValueError("P5 resume training contract mismatch")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload.get("checkpoint_version") != TRAINING_CHECKPOINT_VERSION:
        raise ValueError("P5 resume checkpoint version is incompatible")
    if payload.get("contract") != asdict(expected_contract):
        raise ValueError("P5 resume payload training contract mismatch")
    # Mutation begins only after all scientific compatibility checks pass.
    model.load_state_dict(payload["model"], strict=True)
    optimizer.load_state_dict(payload["optimizer"])
    torch.random.set_rng_state(payload["torch_rng"])
    np.random.set_state(payload["numpy_rng"])
    random.setstate(payload["python_rng"])
    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")
    if device.type == "cuda" and payload.get("cuda_rng") is not None:
        torch.cuda.set_rng_state_all(payload["cuda_rng"])
    return dict(payload["training_state"])


def write_training_completion(
    path: str | Path,
    *,
    best_checkpoint_path: str | Path,
    best_epoch: int,
    monitor_metrics: Mapping[str, float],
    contract: TrainingContract,
) -> dict[str, Any]:
    checkpoint = Path(best_checkpoint_path)
    if not checkpoint.is_file() or best_epoch < 1:
        raise ValueError("P5 selected checkpoint is absent or has an invalid epoch")
    record = seal_record({
        "status": "complete",
        "completion_version": TRAINING_COMPLETION_VERSION,
        "best_checkpoint_sha256": file_sha256(checkpoint),
        "best_epoch": int(best_epoch),
        "monitor_metrics": {name: float(value) for name, value in monitor_metrics.items()},
        "contract_sha256": contract.fingerprint,
        "model_name": contract.model_name,
        "seed": int(contract.seed),
        "loss_mode": contract.loss_mode,
    })
    _atomic_json(record, Path(path))
    return record


def verify_training_completion(
    record: Mapping[str, Any],
    *,
    best_checkpoint_path: str | Path,
    expected_contract: TrainingContract,
) -> None:
    verify_record_seal(record, label="P5 training completion")
    checkpoint = Path(best_checkpoint_path)
    required = {
        "status": "complete",
        "completion_version": TRAINING_COMPLETION_VERSION,
        "best_checkpoint_sha256": file_sha256(checkpoint),
        "contract_sha256": expected_contract.fingerprint,
        "model_name": expected_contract.model_name,
        "seed": int(expected_contract.seed),
        "loss_mode": expected_contract.loss_mode,
    }
    for name, expected in required.items():
        if record.get(name) != expected:
            raise ValueError(f"P5 training completion mismatch: {name}")
    checkpoint_payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if checkpoint_payload.get("checkpoint_version") != TRAINING_CHECKPOINT_VERSION:
        raise ValueError("P5 selected checkpoint version is incompatible")
    if checkpoint_payload.get("contract") != asdict(expected_contract):
        raise ValueError("P5 selected checkpoint contract mismatch")
    if int(checkpoint_payload.get("epoch", -1)) != int(record.get("best_epoch", -2)):
        raise ValueError("P5 completion best epoch differs from selected checkpoint")
    if checkpoint_payload.get("monitor_metrics") != record.get("monitor_metrics"):
        raise ValueError("P5 completion monitor metrics differ from selected checkpoint")


def _private_training_root(path: str | Path) -> Path:
    root = Path(path).resolve()
    if not root.is_relative_to(GENERATED_ROOT.resolve()) or root == GENERATED_ROOT.resolve():
        raise ValueError("P5 training output must be a child of p5/generated")
    return root


def _save_best_training_checkpoint(
    destination: Path,
    *,
    model: nn.Module,
    contract: TrainingContract,
    epoch: int,
    monitor_metrics: Mapping[str, float],
) -> None:
    _atomic_torch_save({
        "checkpoint_version": TRAINING_CHECKPOINT_VERSION,
        "model": model.state_dict(),
        "contract": asdict(contract),
        "epoch": int(epoch),
        "monitor_metrics": {name: float(value) for name, value in monitor_metrics.items()},
    }, destination)


def run_fit_monitor_training(
    model_name: str,
    model: nn.Module,
    fit_loader: DataLoader,
    monitor_loader: DataLoader,
    *,
    contract: TrainingContract,
    run_root: str | Path,
    device: torch.device,
    learning_rate: float,
    weight_decay: float,
    accumulation_steps: int,
    epoch_limit: int,
    patience: int,
    resume: bool,
    production_manifest: Mapping[str, Any] | None = None,
    production_ledger: Mapping[str, Any] | None = None,
    production_ledger_sha256: str | None = None,
    production_outer_fold: int | None = None,
    production_source_artifact_hashes: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Fit on fit, select on monitor, and seal a resume-compatible checkpoint."""
    from p4.factorial_pipeline import binary_pos_weight, is_better

    validate_training_contract(contract, expected_model=model_name, expected_seed=contract.seed)
    if not contract.synthetic_test_only:
        from p5.phase2_protocol import require_phase2_training_authorization
        if any(value is None for value in (
            production_manifest, production_ledger, production_ledger_sha256,
            production_outer_fold, production_source_artifact_hashes,
        )):
            raise PermissionError("P5 production training requires live protocol authorization")
        require_phase2_training_authorization(
            production_manifest, production_ledger, str(production_ledger_sha256),
            outer_fold=int(production_outer_fold), seed=contract.seed,
            source_artifact_hashes=production_source_artifact_hashes,
        )
        if production_manifest.get("seal_sha256") != contract.protocol_seal_sha256 or (
            str(production_ledger_sha256) != contract.ledger_sha256
        ):
            raise ValueError("P5 live authorization differs from the training contract")
    validate_training_loaders(fit_loader, monitor_loader, contract)
    if learning_rate <= 0 or weight_decay < 0 or min(accumulation_steps, epoch_limit, patience) < 1:
        raise ValueError("P5 training hyperparameters are invalid")
    runtime_settings = {
        "learning_rate": float(learning_rate), "weight_decay": float(weight_decay),
        "batch_size": int(fit_loader.batch_size or 0),
        "accumulation_steps": int(accumulation_steps), "epoch_limit": int(epoch_limit),
        "patience": int(patience),
    }
    if runtime_settings != contract.training_settings or monitor_loader.batch_size != fit_loader.batch_size:
        raise ValueError("P5 runtime training settings differ from the sealed contract")
    root = _private_training_root(run_root)
    last, sidecar = root / "last.pt", root / "last.json"
    best, complete = root / "best.pt", root / "complete.json"
    if root.exists() and any(root.iterdir()) and not resume:
        raise FileExistsError("P5 training run already contains artifacts")
    if resume and (not last.is_file() or not sidecar.is_file()):
        raise FileNotFoundError("P5 resume requested without a complete last-checkpoint pair")
    root.mkdir(parents=True, exist_ok=True)
    configure_reproducibility(contract.seed, device=device)
    model.to(device)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=float(learning_rate), weight_decay=float(weight_decay),
    )
    state: dict[str, Any] = {
        "epoch_next": 1, "best_auprc": -1.0, "best_auroc": -1.0,
        "best_epoch": 0, "bad_epochs": 0, "history": [],
    }
    if resume:
        state = restore_training_checkpoint(
            last, sidecar, model=model, optimizer=optimizer, expected_contract=contract,
        )
    labels = getattr(fit_loader.dataset, "labels", None)
    if not isinstance(labels, torch.Tensor):
        raise ValueError("P5 fit dataset does not expose labels for class weighting")
    pos_weight = torch.tensor(
        binary_pos_weight(labels), dtype=torch.float32, device=device,
    )
    for epoch in range(int(state["epoch_next"]), int(epoch_limit) + 1):
        if int(state["bad_epochs"]) >= int(patience):
            break
        if hasattr(fit_loader.sampler, "set_epoch"):
            fit_loader.sampler.set_epoch(epoch)
        train_loss = train_accumulation_epoch(
            model_name, model, fit_loader, optimizer, device=device,
            fit_pos_weight=pos_weight, accumulation_steps=accumulation_steps,
        )
        monitor = evaluate_monitor(
            model_name, model, monitor_loader, device=device,
            fit_pos_weight=pos_weight,
        )
        history_row = {"epoch": epoch, "fit_loss": float(train_loss), **monitor}
        state["history"] = [*state["history"], history_row]
        if is_better(monitor, float(state["best_auprc"]), float(state["best_auroc"])):
            state.update({
                "best_auprc": float(monitor["auprc"]),
                "best_auroc": float(monitor["auroc"]),
                "best_epoch": int(epoch), "bad_epochs": 0,
            })
            _save_best_training_checkpoint(
                best, model=model, contract=contract, epoch=epoch, monitor_metrics=monitor,
            )
        else:
            state["bad_epochs"] = int(state["bad_epochs"]) + 1
        state["epoch_next"] = int(epoch) + 1
        save_training_checkpoint(
            last, sidecar, model=model, optimizer=optimizer,
            contract=contract, training_state=state,
        )
    if int(state["best_epoch"]) < 1 or not best.is_file():
        raise RuntimeError("P5 training produced no monitor-selected checkpoint")
    selected = torch.load(best, map_location="cpu", weights_only=False)
    record = write_training_completion(
        complete, best_checkpoint_path=best,
        best_epoch=int(selected["epoch"]), monitor_metrics=selected["monitor_metrics"],
        contract=contract,
    )
    verify_training_completion(record, best_checkpoint_path=best, expected_contract=contract)
    return {
        "status": "complete", "best_epoch": int(selected["epoch"]),
        "monitor_metrics": dict(selected["monitor_metrics"]),
        "history_length": len(state["history"]), "run_root": str(root),
    }

