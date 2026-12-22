"""Stage 4C2 immutable per-epoch head checkpoints with provenance and resume checks.

A file seal is tamper-evident, NOT an external signature. This library has no
patient-data loader or training entrypoint. An approved, authenticated runner
must construct its binding before using it with real data.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import torch

SHA256 = re.compile(r"^[a-f0-9]{64}$")
CELLS = ("null", "a", "c", "ac", "c_phys", "ac_phys", "c_doc", "ac_doc")
FOLDS = (2, 3, 4)
SEEDS = (42, 43, 44)
ARTIFACT_VERSION = "task3-head-epoch-v1"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(value: Mapping[str, Any]) -> str:
    payload = json.dumps(dict(value), sort_keys=True, ensure_ascii=False,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _seal(record: Mapping[str, Any]) -> dict[str, Any]:
    value = dict(record)
    if "seal_sha256" in value:
        raise ValueError("Task 3 record already contains a seal")
    value["seal_sha256"] = canonical_hash(value)
    return value


def _verify_seal(record: Mapping[str, Any]) -> None:
    unsealed = dict(record)
    sealed_hash = unsealed.pop("seal_sha256", None)
    if not isinstance(sealed_hash, str) or sealed_hash != canonical_hash(unsealed):
        raise ValueError("Task 3 checkpoint metadata has a missing or invalid seal")


@dataclass(frozen=True)
class HeadCheckpointBinding:
    fold: int
    seed: int
    cell: str
    task3_authorization_seal_sha256: str
    task3_scientific_configuration_sha256: str
    p5_protocol_seal_sha256: str
    p5_split_fingerprint_sha256: str
    upstream_inventory_entry_sha256: str
    fit_clinical_cache_sha256: str
    monitor_clinical_cache_sha256: str
    fit_representation_sha256: str
    monitor_representation_sha256: str
    clinical_scaler_sha256: str
    initial_trainable_state_sha256: str
    training_settings_sha256: str
    training_source_sha256: str

    def __post_init__(self) -> None:
        if self.fold not in FOLDS or self.seed not in SEEDS or self.cell not in CELLS:
            raise ValueError("Task 3 checkpoint fold/seed/cell is not prespecified")
        values = asdict(self)
        for field, value in values.items():
            if field.endswith("sha256") and not SHA256.fullmatch(value):
                raise ValueError(f"Task 3 checkpoint binding has invalid hash: {field}")

    @property
    def fingerprint(self) -> str:
        return canonical_hash(asdict(self))


def _private_run_root(root: str | Path, *, generated_root: str | Path) -> Path:
    path = Path(root).expanduser().resolve()
    generated = Path(generated_root).expanduser().resolve()
    if path == generated or not path.is_relative_to(generated):
        raise ValueError("Task 3 training artifacts must stay below generated root")
    return path


def _json_read(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Task 3 checkpoint marker must be an object")
    _verify_seal(data)
    return data


def _epoch_dir(root: Path, epoch: int) -> Path:
    if not 1 <= epoch <= 30:
        raise ValueError("Task 3 epoch must be in the locked 1..30 range")
    return root / f"epoch_{epoch:04d}"


def _existing_epochs(root: Path) -> list[int]:
    if not root.exists():
        return []
    values: list[int] = []
    for child in root.iterdir():
        if child.name.startswith("epoch_"):
            if child.is_symlink() or not child.is_dir() or not re.fullmatch(r"epoch_[0-9]{4}", child.name):
                raise ValueError("Task 3 unrecognized epoch directory")
            values.append(int(child.name.removeprefix("epoch_")))
    result = sorted(values)
    if result != list(range(1, len(result) + 1)):
        raise ValueError("Task 3 checkpoint epoch chain has gaps")
    if len(result) > 30:
        raise ValueError("Task 3 checkpoint exceeds epoch limit")
    return result


def _verify_epoch(root: Path, epoch: int, binding: HeadCheckpointBinding, previous: str | None) -> dict[str, Any]:
    directory = _epoch_dir(root, epoch)
    marker = directory / "epoch.complete.json"
    weights = directory / "state.pt"
    if not marker.is_file() or not weights.is_file():
        raise FileNotFoundError("Task 3 incomplete epoch checkpoint")
    record = _json_read(marker)
    expected = {
        "status": "complete", "version": ARTIFACT_VERSION,
        "epoch": epoch, "fold": binding.fold, "seed": binding.seed,
        "cell": binding.cell, "binding_fingerprint_sha256": binding.fingerprint,
        "binding": asdict(binding), "previous_marker_sha256": previous,
        "checkpoint_sha256": sha256_file(weights),
    }
    for key, value in expected.items():
        if record.get(key) != value:
            raise ValueError(f"Task 3 epoch contract mismatch: {key}")
    return record


def _verify_chain(root: Path, binding: HeadCheckpointBinding) -> tuple[list[int], str | None]:
    epochs = _existing_epochs(root)
    previous: str | None = None
    for epoch in epochs:
        _verify_epoch(root, epoch, binding, previous)
        previous = sha256_file(_epoch_dir(root, epoch) / "epoch.complete.json")
    return epochs, previous


def _lock(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    lock = root / ".writer.lock"
    try:
        handle = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise FileExistsError("Task 3 checkpoint run is claimed by another writer") from exc
    os.close(handle)
    return lock


def _validate_checkpoint_state(value: Mapping[str, Any], *, epoch: int) -> None:
    required = {"epoch", "model_state", "optimizer_state", "best_state",
                "best_epoch", "best_monitor", "bad_epochs", "history", "cpu_rng_state"}
    if not isinstance(value, Mapping) or required - set(value):
        raise ValueError("Task 3 checkpoint state is incomplete")
    if type(value["epoch"]) is not int or value["epoch"] != epoch:
        raise ValueError("Task 3 checkpoint payload epoch mismatch")
    if not isinstance(value["model_state"], Mapping) or not isinstance(value["optimizer_state"], Mapping):
        raise ValueError("Task 3 checkpoint state/optimizer absent")
    if not isinstance(value["cpu_rng_state"], torch.Tensor) or value["cpu_rng_state"].dtype != torch.uint8:
        raise ValueError("Task 3 CPU RNG state missing")
    if not isinstance(value["history"], list) or len(value["history"]) != epoch:
        raise ValueError("Task 3 checkpoint history/epoch mismatch")
    if not 1 <= int(value["best_epoch"]) <= epoch or not 0 <= int(value["bad_epochs"]) <= epoch:
        raise ValueError("Task 3 best/early-stopping epoch invalid")
    if not isinstance(value["best_monitor"], Mapping):
        raise ValueError("Task 3 monitor-only checkpoint selection missing")


def save_epoch(
    run_root: str | Path, binding: HeadCheckpointBinding, epoch: int,
    checkpoint_state: Mapping[str, Any], *, generated_root: str | Path,
) -> Path:
    """Atomic directory publication; refuse overwrite or incomplete predecessor."""
    root = _private_run_root(run_root, generated_root=generated_root)
    _validate_checkpoint_state(checkpoint_state, epoch=epoch)
    lock = _lock(root)
    staging: Path | None = None
    try:
        if (root / "training.complete.json").exists():
            raise FileExistsError("Task 3 completed training run is immutable")
        epochs, previous = _verify_chain(root, binding)
        if epoch != len(epochs) + 1:
            raise ValueError("Task 3 checkpoint epoch must extend the verified chain")
        destination = _epoch_dir(root, epoch)
        if destination.exists():
            raise FileExistsError("Task 3 checkpoint epoch already exists")
        staging = root / (".staging_" + uuid.uuid4().hex)
        staging.mkdir(mode=0o700)
        with (staging / "state.pt").open("wb") as handle:
            torch.save(dict(checkpoint_state), handle)
            handle.flush()
            os.fsync(handle.fileno())
        record = _seal({
            "status": "complete", "version": ARTIFACT_VERSION,
            "epoch": epoch, "fold": binding.fold, "seed": binding.seed,
            "cell": binding.cell, "binding_fingerprint_sha256": binding.fingerprint,
            "binding": asdict(binding), "previous_marker_sha256": previous,
            "checkpoint_sha256": sha256_file(staging / "state.pt"),
            "contains_patient_identifiers": False, "publication_safe": False,
        })
        marker = staging / "epoch.complete.json"
        with marker.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(record, handle, sort_keys=True, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.rename(staging, destination)
        staging = None
        return destination / "epoch.complete.json"
    finally:
        if staging is not None and staging.exists():
            shutil.rmtree(staging)
        lock.unlink(missing_ok=True)


def load_latest(
    run_root: str | Path, binding: HeadCheckpointBinding, *,
    generated_root: str | Path,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Read latest fully verified epoch, using torch's restricted loader."""
    root = _private_run_root(run_root, generated_root=generated_root)
    if (root / ".writer.lock").exists():
        raise RuntimeError("Task 3 run has an active or stale writer lock; inspect before resume")
    epochs, _ = _verify_chain(root, binding)
    if not epochs:
        if (root / "training.complete.json").exists():
            raise ValueError("Task 3 completion exists without checkpoints")
        return None, None
    if (root / "training.complete.json").exists():
        _verify_completion(root, binding)
    epoch = epochs[-1]
    record = _verify_epoch(root, epoch, binding, sha256_file(_epoch_dir(root, epoch - 1) / "epoch.complete.json") if epoch > 1 else None)
    payload = torch.load(_epoch_dir(root, epoch) / "state.pt", map_location="cpu", weights_only=True)
    _validate_checkpoint_state(payload, epoch=epoch)
    return dict(payload), record


def _verify_completion(root: Path, binding: HeadCheckpointBinding) -> dict[str, Any]:
    marker = _json_read(root / "training.complete.json")
    if marker.get("version") != ARTIFACT_VERSION:
        raise ValueError("Task 3 completion version is incompatible")
    epochs, _ = _verify_chain(root, binding)
    if not epochs:
        raise ValueError("Task 3 completion exists without training epochs")
    final_state = torch.load(_epoch_dir(root, epochs[-1]) / "state.pt", map_location="cpu", weights_only=True)
    _validate_checkpoint_state(final_state, epoch=epochs[-1])
    reason = marker.get("stop_reason")
    if (reason not in ("early_stopping", "max_epochs")
            or (reason == "max_epochs" and epochs[-1] != 30)
            or (reason == "early_stopping" and int(final_state["bad_epochs"]) < 6)
            or marker.get("best_epoch") != int(final_state["best_epoch"])):
        raise ValueError("Task 3 completion stopping/selection evidence mismatch")
    if (marker.get("binding_fingerprint_sha256") != binding.fingerprint
            or marker.get("final_epoch") != epochs[-1]
            or marker.get("final_epoch_marker_sha256") != sha256_file(_epoch_dir(root, epochs[-1]) / "epoch.complete.json")
            or marker.get("status") != "complete"):
        raise ValueError("Task 3 final training completion mismatch")
    return marker


def seal_training_complete(
    run_root: str | Path, binding: HeadCheckpointBinding,
    *, generated_root: str | Path, best_epoch: int, stop_reason: str,
) -> Path:
    """Immutable completion; cannot mutate previous epoch records."""
    if stop_reason not in ("early_stopping", "max_epochs"):
        raise ValueError("Task 3 training completion requires a valid stop reason")
    root = _private_run_root(run_root, generated_root=generated_root)
    lock = _lock(root)
    temporary: Path | None = None
    try:
        if (root / "training.complete.json").exists():
            raise FileExistsError("Task 3 training already completed")
        epochs, _ = _verify_chain(root, binding)
        if not epochs:
            raise ValueError("Task 3 cannot complete an empty run")
        last = epochs[-1]
        if not 1 <= best_epoch <= last:
            raise ValueError("Task 3 best epoch outside completed epochs")
        final_state = torch.load(_epoch_dir(root, last) / "state.pt", map_location="cpu", weights_only=True)
        _validate_checkpoint_state(final_state, epoch=last)
        if int(final_state["best_epoch"]) != best_epoch:
            raise ValueError("Task 3 monitor-selected epoch differs from checkpoint evidence")
        if stop_reason == "max_epochs" and last != 30:
            raise ValueError("Task 3 locked max-epoch termination must be at epoch 30")
        if stop_reason == "early_stopping" and int(final_state["bad_epochs"]) < 6:
            raise ValueError("Task 3 early stopping requires six non-improving epochs")
        record = _seal({
            "status": "complete", "version": ARTIFACT_VERSION,
            "binding_fingerprint_sha256": binding.fingerprint,
            "final_epoch": last, "best_epoch": best_epoch,
            "final_epoch_marker_sha256": sha256_file(_epoch_dir(root, last) / "epoch.complete.json"),
            "stop_reason": stop_reason, "contains_patient_identifiers": False,
        })
        marker = root / "training.complete.json"
        temporary = root / (".training.complete." + uuid.uuid4().hex + ".tmp")
        with temporary.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(record, handle, sort_keys=True, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        if marker.exists():
            raise FileExistsError("Task 3 training already completed")
        os.replace(temporary, marker)
        temporary = None
        return marker
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        lock.unlink(missing_ok=True)
