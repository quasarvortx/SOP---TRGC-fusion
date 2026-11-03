"""Read-only provenance and evaluation-scope guards for P2."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class EvaluationScope:
    split: str
    purpose: str
    allow_retrospective_test: bool = False


def assert_evaluation_scope(scope: EvaluationScope) -> None:
    """Reject accidental test access and all uses of test data for tuning."""
    if scope.split not in {"train", "val", "test"}:
        raise ValueError(f"unknown split: {scope.split}")
    allowed_purposes = {
        "development", "evaluation", "threshold_selection",
        "group_selection", "calibration",
    }
    if scope.purpose not in allowed_purposes:
        raise ValueError(f"unknown evaluation purpose: {scope.purpose}")
    if scope.split != "test":
        return
    if scope.purpose != "evaluation":
        raise PermissionError(
            "historical test data must not be used for development, threshold, "
            "group, or calibration selection"
        )
    if not scope.allow_retrospective_test:
        raise PermissionError(
            "historical test evaluation must be explicitly authorized and reported as retrospective"
        )


def _checkpoint_names(seed: int) -> dict[str, str]:
    if seed == 42:
        return {
            "ehr": "trcg_stage2_ehr_seed42_best.pt",
            "cxr": "trcg_stage2_cxr_seed42_best.pt",
            "alignment": "trcg_stage3_align_seed42_best.pt",
            "fusion": "trcg_stage11_safe_age_seed42_best.pt",
        }
    if seed in {43, 44}:
        return {
            "ehr": f"trcg_stage11_ehr_seed{seed}_best.pt",
            "cxr": f"trcg_stage11_cxr_seed{seed}_best.pt",
            "alignment": f"trcg_stage11_align_seed{seed}_best.pt",
            "fusion": f"trcg_stage11_safe_age_seed{seed}_best.pt",
        }
    if seed in {45, 46}:
        return {
            "ehr": f"trcg_stage12_ehr_seed{seed}_best.pt",
            "cxr": f"trcg_stage12_cxr_seed{seed}_best.pt",
            "alignment": f"trcg_stage12_align_seed{seed}_best.pt",
            "fusion": f"trcg_stage12_safe_age_seed{seed}_best.pt",
        }
    raise ValueError("corrected SafeTRCG seed must be one of 42, 43, 44, 45, 46")


def corrected_seed_paths(
    artifact_root: str | Path,
    seed: int,
    *,
    require_exists: bool = False,
) -> dict[str, Path]:
    """Validate a P1R root and return its exact seed-specific checkpoint paths.

    This function deliberately resolves paths only. It never imports Torch,
    opens a checkpoint, selects a device, or creates directories.
    """
    root = Path(artifact_root).expanduser().resolve()
    marker_path = root / "p1r_run.json"
    if not marker_path.is_file():
        raise FileNotFoundError(f"corrected P1R marker is missing: {marker_path}")
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    if marker.get("pipeline_version") != "p1r-v1":
        raise ValueError(f"unsupported corrected pipeline marker: {marker_path}")
    if marker.get("historical_artifacts_reused") is not False:
        raise ValueError("corrected marker permits historical artifact reuse")
    if marker.get("historical_test_for_development") is not False:
        raise ValueError("corrected marker permits historical test use for development")

    checkpoint_root = (root / "checkpoints").resolve()
    paths = {key: checkpoint_root / name for key, name in _checkpoint_names(seed).items()}
    if require_exists:
        missing = [str(path) for path in paths.values() if not path.is_file()]
        if missing:
            raise FileNotFoundError("missing corrected checkpoint(s): " + ", ".join(missing))
    return paths


def p2_output_path(path: str | Path) -> Path:
    """Resolve a new output directory and confine it below p2_preparation."""
    project = Path(__file__).resolve().parents[1]
    allowed_root = (project / "p2_preparation").resolve()
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = project / candidate
    candidate = candidate.resolve()
    if candidate == allowed_root or allowed_root not in candidate.parents:
        raise ValueError("evaluation outputs must be a child directory of p2_preparation")
    return candidate
