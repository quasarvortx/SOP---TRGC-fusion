"""P3-only output confinement and exact resumable checkpoints."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
P3_ROOT = (PROJECT_ROOT / "p3").resolve()


def resolve_p3_output_dir(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    candidate = candidate.resolve()
    if candidate == P3_ROOT or P3_ROOT not in candidate.parents:
        raise ValueError("P3 outputs must be written below p3/")
    return candidate


def atomic_torch_save(payload: dict[str, Any], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, target)


def atomic_json(payload: dict[str, Any], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8",
    )
    os.replace(temporary, target)


def capture_rng_state(*, include_cuda: bool) -> dict[str, Any]:
    return {
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.random.get_rng_state(),
        "cuda_rng": (
            torch.cuda.get_rng_state_all()
            if include_cuda and torch.cuda.is_available() else None
        ),
    }


def save_last_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler,
    training_state: dict[str, Any],
    settings: dict[str, Any],
    split_fingerprint: str,
) -> None:
    payload = {
        "checkpoint_version": "p3-v1",
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": None if scaler is None else scaler.state_dict(),
        "training_state": dict(training_state),
        "settings": dict(settings),
        "split_fingerprint": str(split_fingerprint),
        **capture_rng_state(include_cuda=scaler is not None),
    }
    atomic_torch_save(payload, path)


def restore_last_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler,
    expected_settings: dict[str, Any],
    expected_split_fingerprint: str,
    device: torch.device,
) -> dict[str, Any]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    if checkpoint.get("checkpoint_version") != "p3-v1":
        raise RuntimeError("unsupported P3 checkpoint version")
    if checkpoint.get("settings") != expected_settings:
        raise RuntimeError("resume settings differ from the checkpoint")
    if checkpoint.get("split_fingerprint") != expected_split_fingerprint:
        raise RuntimeError("resume development split differs from the checkpoint")

    # Mutate training state only after every compatibility check has passed.
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device)
    optimizer.load_state_dict(checkpoint["optimizer"])
    if scaler is not None:
        if checkpoint["scaler"] is None:
            raise RuntimeError("resume checkpoint has no AMP scaler state")
        scaler.load_state_dict(checkpoint["scaler"])
    random.setstate(checkpoint["python_rng"])
    np.random.set_state(checkpoint["numpy_rng"])
    torch.random.set_rng_state(checkpoint["torch_rng"])
    if device.type == "cuda" and checkpoint["cuda_rng"] is not None:
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
    return dict(checkpoint["training_state"])


def prepare_run_directory(path: str | Path, *, resume: bool) -> Path:
    output = resolve_p3_output_dir(path)
    if output.exists():
        if (output / "complete.json").exists():
            raise FileExistsError(f"completed P3 run is immutable: {output}")
        contents = list(output.iterdir())
        if resume:
            if not (output / "last.pt").is_file():
                raise FileNotFoundError(f"resume requested but last.pt is missing: {output}")
        elif contents:
            raise FileExistsError(
                f"P3 output directory is not empty; use --resume only for a compatible run: {output}"
            )
    elif resume:
        raise FileNotFoundError(f"resume requested but run directory is missing: {output}")
    else:
        output.mkdir(parents=True)
    return output
