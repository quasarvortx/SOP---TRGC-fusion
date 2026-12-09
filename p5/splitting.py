"""Deterministic four-role subject splitting for p5-clean-v1."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from p5.hashing import canonical_hash, ordered_string_hash
from p5.ledger import FoldAuthorization


PROTOCOL_VERSION = "p5-clean-v1"
ROLES = ("fit", "monitor", "calibration", "outer_evaluation")
REQUIRED_COLUMNS = {
    "subject_id", "stay_id", "split", "label", "cxr_hour", "cxr_age",
}
GENERATED_ROOT = Path(__file__).resolve().parent / "generated"


def _ordered_unique(values: Iterable[Any]) -> list[str]:
    return sorted({str(value) for value in values})


@dataclass(frozen=True)
class FourRoleSplit:
    manifest: pd.DataFrame
    fingerprint: str
    settings: dict[str, Any]
    ledger_sha256: str

    def subjects(self, role: str) -> list[str]:
        if role not in ROLES:
            raise ValueError(f"unsupported P5 role: {role}")
        return _ordered_unique(
            self.manifest.loc[self.manifest.role.eq(role), "subject_id"]
        )


def _validate_source_manifest(manifest: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED_COLUMNS - set(manifest.columns)
    if missing:
        raise ValueError(f"P5 source manifest missing columns: {sorted(missing)}")
    frame = manifest.copy()
    frame["subject_id"] = frame.subject_id.astype(str)
    frame["stay_id"] = frame.stay_id.astype(str)
    if frame.empty or not frame.split.eq("train").all():
        raise ValueError("P5 may use only corrected P1R training rows")
    if frame.stay_id.duplicated().any():
        raise ValueError("P5 source manifest contains duplicate stay IDs")
    labels = frame.label.to_numpy(dtype=np.int64)
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("P5 labels must be binary")
    hours = frame.cxr_hour.to_numpy(dtype=float)
    ages = frame.cxr_age.to_numpy(dtype=float)
    if not np.isfinite(hours).all() or np.any((hours < 0.0) | (hours > 48.0)):
        raise ValueError("P5 CXR hour lies outside [0,48]")
    if not np.allclose(ages, 48.0 - hours, atol=1e-4):
        raise ValueError("P5 image age must equal 48-cxr_hour")
    return frame.sort_values(["subject_id", "stay_id"], kind="stable").reset_index(drop=True)


def _grouped_partition(
    frame: pd.DataFrame, *, n_splits: int, fold: int, seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if len(frame.subject_id.unique()) < n_splits:
        raise ValueError("P5 split has fewer subjects than requested folds")
    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=int(seed),
    )
    partitions = list(splitter.split(
        np.zeros(len(frame)), frame.label.to_numpy(dtype=np.int64),
        groups=frame.subject_id.to_numpy(),
    ))
    train, held = partitions[int(fold)]
    return np.asarray(train, dtype=np.int64), np.asarray(held, dtype=np.int64)


def _fingerprint(frame: pd.DataFrame, settings: dict[str, Any], ledger_sha256: str) -> str:
    rows = frame.sort_values(["role", "subject_id", "stay_id"])[
        ["subject_id", "stay_id", "label", "role", "cxr_hour", "cxr_age"]
    ]
    return canonical_hash({
        "protocol_version": PROTOCOL_VERSION,
        "settings": settings,
        "ledger_sha256": ledger_sha256,
        "rows": rows.to_dict("records"),
    })


def make_four_role_split(
    manifest: pd.DataFrame,
    *,
    outer_fold: int,
    outer_folds: int,
    split_seed: int,
    authorization: FoldAuthorization,
) -> FourRoleSplit:
    """Assign outer evaluation first, then inner fit/monitor/calibration by subject."""
    if int(outer_fold) != authorization.outer_fold:
        raise ValueError("fold authorization belongs to a different outer fold")
    if int(outer_folds) != 5 or int(outer_fold) not in range(5):
        raise ValueError("p5-clean-v1 requires one of five outer folds")
    frame = _validate_source_manifest(manifest)

    inner_indices, outer_indices = _grouped_partition(
        frame, n_splits=outer_folds, fold=outer_fold, seed=split_seed,
    )
    inner = frame.iloc[inner_indices].reset_index().rename(columns={"index": "source_index"})

    prefit_indices, calibration_indices = _grouped_partition(
        inner, n_splits=5, fold=0, seed=split_seed + 1000 + int(outer_fold),
    )
    prefit = inner.iloc[prefit_indices].reset_index().rename(columns={"index": "inner_index"})
    fit_indices, monitor_indices = _grouped_partition(
        prefit, n_splits=4, fold=0, seed=split_seed + 2000 + int(outer_fold),
    )

    roles = np.full(len(frame), "outer_evaluation", dtype=object)
    calibration_source = inner.iloc[calibration_indices].source_index.to_numpy(dtype=np.int64)
    prefit_source = prefit.source_index.to_numpy(dtype=np.int64)
    roles[calibration_source] = "calibration"
    roles[prefit_source[fit_indices]] = "fit"
    roles[prefit_source[monitor_indices]] = "monitor"
    frame["role"] = roles

    subject_sets = {
        role: set(frame.loc[frame.role.eq(role), "subject_id"]) for role in ROLES
    }
    for index, role in enumerate(ROLES):
        for other in ROLES[index + 1:]:
            if subject_sets[role] & subject_sets[other]:
                raise RuntimeError(f"subject leakage across P5 {role}/{other} roles")
    for role in ROLES:
        if frame.loc[frame.role.eq(role), "label"].nunique() != 2:
            raise ValueError(f"P5 role {role} does not contain both outcome classes")

    settings = {
        "outer_folds": 5,
        "outer_fold": int(outer_fold),
        "split_seed": int(split_seed),
        "calibration_folds": 5,
        "calibration_fold": 0,
        "monitor_folds_within_prefit": 4,
        "monitor_fold": 0,
        "target_inner_ratios": {"fit": 0.6, "monitor": 0.2, "calibration": 0.2},
    }
    return FourRoleSplit(
        manifest=frame,
        fingerprint=_fingerprint(frame, settings, authorization.ledger_sha256),
        settings=settings,
        ledger_sha256=authorization.ledger_sha256,
    )


def public_split_summary(split: FourRoleSplit) -> dict[str, Any]:
    return {
        "protocol_version": PROTOCOL_VERSION,
        "split_fingerprint": split.fingerprint,
        "ledger_sha256": split.ledger_sha256,
        "settings": dict(split.settings),
        "role_counts": {
            role: int(split.manifest.role.eq(role).sum()) for role in ROLES
        },
        "role_subject_counts": {
            role: len(split.subjects(role)) for role in ROLES
        },
        "role_subject_hashes": {
            role: ordered_string_hash(split.subjects(role)) for role in ROLES
        },
        "historical_validation_accessed": False,
        "historical_test_accessed": False,
        "patient_identifiers_published": False,
    }


def private_run_root(run_name: str) -> Path:
    name = str(run_name).strip()
    if not name or name in {".", ".."} or Path(name).name != name:
        raise ValueError("P5 private run name must be one safe path component")
    destination = (GENERATED_ROOT / name).resolve()
    if not destination.is_relative_to(GENERATED_ROOT.resolve()):
        raise ValueError("P5 private run path escaped p5/generated")
    return destination

