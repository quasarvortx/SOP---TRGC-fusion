"""Completion-gated, resumable artifact contracts for P4 Stage B2."""
from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from p3.checkpointing import atomic_json, atomic_torch_save
from p4.context_pipeline import file_sha256
from p4.v2_protocol import (
    PROTOCOL_VERSION,
    assert_v2_checkpoint_provenance,
    canonical_hash,
    environment_metadata,
    require_generated_path,
)


B2_CHECKPOINT_VERSION = "p4-stage-b2-checkpoint-v1"
B2_COMPLETION_VERSION = "p4-stage-b2-completion-v1"


@dataclass(frozen=True)
class StagePaths:
    root: Path
    last: Path
    last_sidecar: Path
    best: Path
    complete: Path
    history: Path
    warnings: Path


def stage_paths(context: Any, component: str) -> StagePaths:
    if component not in {"ehr_encoder", "cxr_encoder", "temporal_alignment"}:
        raise ValueError(f"unsupported B2 stage component: {component}")
    context_root = require_generated_path(context.root, allowed_root=context.allowed_root)
    root = context_root / "b2" / component
    return StagePaths(
        root=root,
        last=root / "last.pt",
        last_sidecar=root / "last.provenance.json",
        best=root / "best.pt",
        complete=root / "complete.json",
        history=root / "history.json",
        warnings=root / "determinism_warnings.log",
    )


def guard_resumable_stage(paths: StagePaths, *, resume: bool) -> None:
    if paths.complete.exists():
        raise FileExistsError(f"completed B2 stage is immutable: {paths.complete}")
    if resume:
        if not paths.last.is_file() or not paths.last_sidecar.is_file():
            raise FileNotFoundError(f"resume checkpoint pair is incomplete: {paths.last}")
    elif paths.last.exists() or paths.last_sidecar.exists() or paths.best.exists():
        raise FileExistsError(f"B2 stage already started; use --resume: {paths.root}")


def _capture_rng_state(*, include_cuda: bool) -> dict[str, Any]:
    return {
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.random.get_rng_state(),
        "cuda_rng": (
            torch.cuda.get_rng_state_all()
            if include_cuda and torch.cuda.is_available() else None
        ),
    }


def _restore_rng_state(state: Mapping[str, Any], *, device: torch.device) -> None:
    random.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])
    torch.random.set_rng_state(state["torch_rng"])
    if device.type == "cuda" and state.get("cuda_rng") is not None:
        torch.cuda.set_rng_state_all(state["cuda_rng"])


def save_resume_checkpoint(
    paths: StagePaths,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    settings: Mapping[str, Any],
    provenance: Mapping[str, Any],
    training_state: Mapping[str, Any],
    include_cuda: bool,
) -> None:
    paths.root.mkdir(parents=True, exist_ok=True)
    payload = {
        "checkpoint_version": B2_CHECKPOINT_VERSION,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": None if scaler is None else scaler.state_dict(),
        "settings": dict(settings),
        "provenance": dict(provenance),
        "training_state": dict(training_state),
        **_capture_rng_state(include_cuda=include_cuda),
    }
    atomic_torch_save(payload, paths.last)
    atomic_json({
        "status": "epoch_checkpoint",
        "checkpoint_version": B2_CHECKPOINT_VERSION,
        "settings_hash": canonical_hash(dict(settings)),
        "provenance_hash": canonical_hash(dict(provenance)),
        "checkpoint_sha256": file_sha256(paths.last),
    }, paths.last_sidecar)


def restore_resume_checkpoint(
    paths: StagePaths,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    expected_settings: Mapping[str, Any],
    expected_provenance: Mapping[str, Any],
    protocol: Any,
    component: str,
    supervised: bool,
    device: torch.device,
) -> dict[str, Any]:
    # Validate expected scientific provenance before deserializing or mutating state.
    assert_v2_checkpoint_provenance(
        expected_provenance, protocol, component=component, supervised=supervised,
    )
    if not paths.last.is_file() or not paths.last_sidecar.is_file():
        raise FileNotFoundError(f"B2 resume checkpoint pair is missing: {paths.last}")
    sidecar = json.loads(paths.last_sidecar.read_text(encoding="utf-8"))
    expected_sidecar = {
        "status": "epoch_checkpoint",
        "checkpoint_version": B2_CHECKPOINT_VERSION,
        "settings_hash": canonical_hash(dict(expected_settings)),
        "provenance_hash": canonical_hash(dict(expected_provenance)),
        "checkpoint_sha256": file_sha256(paths.last),
    }
    if sidecar.get("checkpoint_sha256") != expected_sidecar["checkpoint_sha256"]:
        raise ValueError("B2 resume checkpoint hash mismatch")
    if any(sidecar.get(name) != value for name, value in expected_sidecar.items()):
        raise ValueError("B2 resume settings or provenance mismatch")
    checkpoint = torch.load(paths.last, map_location="cpu", weights_only=False)
    if checkpoint.get("checkpoint_version") != B2_CHECKPOINT_VERSION:
        raise ValueError("V1 or incompatible resume checkpoint is forbidden")
    if checkpoint.get("settings") != dict(expected_settings) or checkpoint.get(
        "provenance"
    ) != dict(expected_provenance):
        raise ValueError("B2 resume payload differs from verified sidecar")
    if scaler is not None and checkpoint.get("scaler") is None:
        raise ValueError("B2 resume checkpoint has no AMP scaler state")
    # All compatibility checks precede state mutation.
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device)
    optimizer.load_state_dict(checkpoint["optimizer"])
    if scaler is not None:
        scaler.load_state_dict(checkpoint["scaler"])
    _restore_rng_state(checkpoint, device=device)
    return dict(checkpoint["training_state"])


def save_best_checkpoint(
    paths: StagePaths,
    *,
    model: torch.nn.Module,
    epoch: int,
    monitor: Mapping[str, float],
    settings: Mapping[str, Any],
    provenance: Mapping[str, Any],
) -> None:
    paths.root.mkdir(parents=True, exist_ok=True)
    atomic_torch_save({
        "checkpoint_version": B2_CHECKPOINT_VERSION,
        "model": model.state_dict(),
        "epoch": int(epoch),
        "monitor": dict(monitor),
        "settings": dict(settings),
        "provenance": dict(provenance),
    }, paths.best)


def write_history(paths: StagePaths, history: Sequence[Mapping[str, Any]]) -> None:
    atomic_json({"history": [dict(item) for item in history]}, paths.history)


def write_stage_completion(
    paths: StagePaths,
    *,
    context: Any,
    best_epoch: int,
    settings: Mapping[str, Any],
    provenance: Mapping[str, Any],
) -> None:
    component = str(provenance.get("component"))
    supervised = component in {"ehr_encoder", "cxr_encoder"}
    assert_v2_checkpoint_provenance(
        provenance, context.protocol, component=component, supervised=supervised,
    )
    if not paths.best.is_file():
        raise FileNotFoundError(f"B2 best checkpoint is missing: {paths.best}")
    atomic_json({
        "status": "complete",
        "completion_version": B2_COMPLETION_VERSION,
        "checkpoint_version": B2_CHECKPOINT_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "split_fingerprint": context.protocol.fingerprint,
        "context_transform_hash": context.transform_hash,
        "component": component,
        "best_epoch": int(best_epoch),
        "best_checkpoint": str(paths.best.resolve()),
        "best_checkpoint_sha256": file_sha256(paths.best),
        "settings_hash": canonical_hash(dict(settings)),
        "provenance_hash": canonical_hash(dict(provenance)),
        "environment": environment_metadata(),
        "exact_gpu_reproducibility_established": False,
        "historical_validation_accessed": False,
        "historical_test_accessed": False,
    }, paths.complete)


def load_completed_checkpoint(
    context: Any,
    *,
    component: str,
    model: torch.nn.Module,
    supervised: bool,
) -> dict[str, Any]:
    checkpoint = read_completed_checkpoint(
        context, component=component, supervised=supervised,
    )
    model.load_state_dict(checkpoint["model"], strict=True)
    return checkpoint


def read_completed_checkpoint(
    context: Any,
    *,
    component: str,
    supervised: bool,
) -> dict[str, Any]:
    """Verify completion and provenance before returning deserialized state."""
    paths = stage_paths(context, component)
    if not paths.complete.is_file():
        raise FileNotFoundError(f"B2 stage is not complete: {paths.complete}")
    marker = json.loads(paths.complete.read_text(encoding="utf-8"))
    required = {
        "status": "complete",
        "completion_version": B2_COMPLETION_VERSION,
        "checkpoint_version": B2_CHECKPOINT_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "split_fingerprint": context.protocol.fingerprint,
        "context_transform_hash": context.transform_hash,
        "component": component,
    }
    if any(marker.get(name) != value for name, value in required.items()):
        raise ValueError("B2 completion marker is incompatible or incomplete")
    if Path(str(marker.get("best_checkpoint", ""))).resolve() != paths.best.resolve():
        raise ValueError("B2 completion marker names an incompatible checkpoint")
    if not paths.best.is_file():
        raise FileNotFoundError(f"B2 completed checkpoint is missing: {paths.best}")
    if marker.get("best_checkpoint_sha256") != file_sha256(paths.best):
        raise ValueError("B2 completed checkpoint hash mismatch")
    checkpoint = torch.load(paths.best, map_location="cpu", weights_only=True)
    if checkpoint.get("checkpoint_version") != B2_CHECKPOINT_VERSION:
        raise ValueError("V1 or incompatible completed checkpoint is forbidden")
    settings = checkpoint.get("settings")
    provenance = checkpoint.get("provenance")
    if not isinstance(settings, Mapping) or marker.get("settings_hash") != canonical_hash(dict(settings)):
        raise ValueError("B2 completed checkpoint settings hash mismatch")
    if not isinstance(provenance, Mapping) or marker.get("provenance_hash") != canonical_hash(dict(provenance)):
        raise ValueError("B2 completed checkpoint provenance hash mismatch")
    assert_v2_checkpoint_provenance(
        provenance, context.protocol, component=component, supervised=supervised,
    )
    if component == "temporal_alignment":
        encoder_hashes = provenance.get("encoder_checkpoint_hashes")
        if not isinstance(encoder_hashes, Mapping) or set(encoder_hashes) != {"ehr", "cxr"}:
            raise ValueError("B2 alignment encoder checkpoint hashes are missing")
        current_encoder_hashes = {
            "ehr": file_sha256(stage_paths(context, "ehr_encoder").best),
            "cxr": file_sha256(stage_paths(context, "cxr_encoder").best),
        }
        if dict(encoder_hashes) != current_encoder_hashes:
            raise ValueError("B2 alignment encoder checkpoint hash mismatch")

        representation_hashes = provenance.get("representation_contract_hashes")
        if not isinstance(representation_hashes, Mapping) or set(representation_hashes) != {
            "fit", "monitor", "development"
        }:
            raise ValueError("B2 alignment representation contract hashes are missing")
        for role, expected_hash in representation_hashes.items():
            marker_path = Path(context.root) / "b2" / "representations" / f"{role}.complete.json"
            if not marker_path.is_file():
                raise FileNotFoundError(
                    f"B2 alignment upstream representation is missing: {marker_path}"
                )
            marker_payload = json.loads(marker_path.read_text(encoding="utf-8"))
            if canonical_hash(marker_payload) != expected_hash:
                raise ValueError("B2 alignment representation contract hash mismatch")
    return checkpoint


def append_determinism_warnings(paths: StagePaths, messages: Sequence[str]) -> None:
    paths.root.mkdir(parents=True, exist_ok=True)
    header = (
        "Deterministic algorithms are requested with warn_only=True; exact GPU "
        "reproducibility is not bitwise-exact unless separately demonstrated.\n"
    )
    if not paths.warnings.exists():
        paths.warnings.write_text(header, encoding="utf-8")
    if messages:
        with paths.warnings.open("a", encoding="utf-8") as destination:
            for message in messages:
                destination.write(str(message).replace("\n", " ") + "\n")
