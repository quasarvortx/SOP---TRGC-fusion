"""Runtime guards shared by repaired training and evaluation commands."""
from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from p1r.ehr import PIPELINE_VERSION


ARTIFACT_ROOT_ENV = "TRCG_ARTIFACT_ROOT"


def artifact_root_from_environment(
    project_root: str | Path,
    environment: Mapping[str, str] | None = None,
) -> Path:
    """Return legacy root by default or validate an explicitly repaired root."""
    env = os.environ if environment is None else environment
    project = Path(project_root).resolve()
    configured = env.get(ARTIFACT_ROOT_ENV)
    if not configured:
        return project
    root = Path(configured).expanduser().resolve()
    if root == project or root == (project / "cache").resolve():
        raise ValueError("TRCG_ARTIFACT_ROOT cannot be the historical project root or cache")
    marker_path = root / "p1r_run.json"
    if not marker_path.is_file():
        raise FileNotFoundError(f"corrected artifact marker is missing: {marker_path}")
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    if marker.get("pipeline_version") != PIPELINE_VERSION:
        raise ValueError(f"unsupported corrected pipeline marker: {marker_path}")
    if marker.get("historical_artifacts_reused") is not False:
        raise ValueError("corrected run marker permits historical artifact reuse")
    return root


def selected_splits(*, include_test: bool) -> tuple[str, ...]:
    """Make test access explicit for all corrected feature/data builders."""
    return ("train", "val", "test") if include_test else ("train", "val")


def expected_split_count(manifest_path: str | Path, split: str) -> int:
    """Read expected evaluation size from the active manifest, never constants."""
    if split not in {"train", "val", "test"}:
        raise ValueError(f"unknown split: {split}")
    manifest = pd.read_csv(manifest_path, usecols=["split"])
    count = int(manifest.split.eq(split).sum())
    if count <= 0:
        raise ValueError(f"active manifest contains no {split} rows")
    return count
