"""Four-role P5 splitting over the frozen historical outer partition."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from p5.hashing import canonical_hash, ordered_row_hash, ordered_string_hash
from p5.historical_outer import (
    ASSIGNMENT_COLUMNS,
    CANDIDATE_FOLDS,
    HISTORICAL_OUTER_SEED,
    HistoricalOuterBundle,
)
from p5.ledger import FoldAuthorization


PROTOCOL_VERSION = "p5-clean-v2-fold-identity"
INNER_ROLE_SEED = 42005
ROLES = ("fit", "monitor", "calibration", "outer_evaluation")


@dataclass(frozen=True)
class V2FourRoleSplit:
    manifest: pd.DataFrame
    fingerprint: str
    settings: dict[str, Any]
    ledger_sha256: str
    outer_assignment_sha256: str
    ordered_source_rows_sha256: str
    roles: ClassVar[tuple[str, ...]] = ROLES

    def subjects(self, role: str) -> list[str]:
        if role not in ROLES:
            raise ValueError(f"unsupported P5 v2 role: {role}")
        return sorted(set(self.manifest.loc[self.manifest.role.eq(role), "subject_id"].astype(str)))


def _assignment_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {
            "source_order": int(row.source_order), "subject_id": str(row.subject_id),
            "stay_id": str(row.stay_id), "label": int(row.label),
            "outer_fold": int(row.outer_fold),
        }
        for row in frame.itertuples(index=False)
    ]


def _source_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {"stay_id": str(row.stay_id), "subject_id": str(row.subject_id), "label": int(row.label)}
        for row in frame.itertuples(index=False)
    ]


def _validate_bundle(bundle: HistoricalOuterBundle) -> None:
    if tuple(bundle.assignment.columns) != ASSIGNMENT_COLUMNS:
        raise ValueError("P5 v2 outer assignment columns are incompatible")
    metadata = bundle.metadata
    if metadata.get("splitter", {}).get("random_state") != HISTORICAL_OUTER_SEED:
        raise ValueError("P5 v2 historical outer seed mismatch")
    if metadata.get("historical_equivalence") != {"p3_fold0": True, "p4_fold1": True}:
        raise ValueError("P5 v2 historical outer evidence is not verified")
    if metadata.get("pairwise_subject_disjoint") is not True or metadata.get(
        "all_subjects_assigned_once"
    ) is not True:
        raise ValueError("P5 v2 historical outer partition is incomplete")
    if any(int(value) for value in metadata.get("candidate_examined_intersections", {}).values()):
        raise ValueError("P5 v2 candidate outer fold overlaps examined subjects")
    if ordered_row_hash(_assignment_records(bundle.assignment)) != metadata.get(
        "full_outer_assignment_sha256"
    ):
        raise ValueError("P5 v2 outer assignment hash mismatch")
    if ordered_row_hash(_source_records(bundle.source_manifest)) != metadata.get(
        "ordered_source_rows_sha256"
    ):
        raise ValueError("P5 v2 ordered source rows hash mismatch")
    aligned = bundle.assignment.sort_values("source_order", kind="stable").reset_index(drop=True)
    source = bundle.source_manifest.reset_index(drop=True)
    if not np.array_equal(aligned.source_order.to_numpy(dtype=np.int64), np.arange(len(source))):
        raise ValueError("P5 v2 outer assignment source ordering is invalid")
    for name in ("subject_id", "stay_id"):
        if not np.array_equal(aligned[name].astype(str).to_numpy(), source[name].astype(str).to_numpy()):
            raise ValueError(f"P5 v2 outer assignment {name} mapping mismatch")
    if not np.array_equal(aligned.label.to_numpy(dtype=np.int64), source.label.to_numpy(dtype=np.int64)):
        raise ValueError("P5 v2 outer assignment label mapping mismatch")


def _grouped_partition(
    frame: pd.DataFrame, *, n_splits: int, fold: int, seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if frame.empty or frame.subject_id.nunique() < n_splits:
        raise ValueError("P5 v2 inner partition has insufficient subjects")
    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=int(seed),
    )
    partitions = list(splitter.split(
        np.zeros(len(frame)), frame.label.to_numpy(dtype=np.int64),
        groups=frame.subject_id.astype(str).to_numpy(),
    ))
    train, held = partitions[int(fold)]
    return np.asarray(train, dtype=np.int64), np.asarray(held, dtype=np.int64)


def make_v2_four_role_split(
    bundle: HistoricalOuterBundle,
    *,
    outer_fold: int,
    inner_seed: int,
    authorization: FoldAuthorization,
) -> V2FourRoleSplit:
    """Assign inner roles without ever recomputing historical outer membership."""

    _validate_bundle(bundle)
    fold = int(outer_fold)
    if fold not in CANDIDATE_FOLDS:
        raise ValueError("P5 v2 outer fold is not a candidate historical fold")
    if authorization.outer_fold != fold:
        raise ValueError("P5 v2 fold authorization belongs to a different outer fold")
    if not isinstance(inner_seed, (int, np.integer)):
        raise ValueError("P5 v2 inner-role seed must be an integer")

    source = bundle.source_manifest.copy().reset_index(drop=True)
    assignment = bundle.assignment.sort_values("source_order", kind="stable").reset_index(drop=True)
    outer_mask = assignment.outer_fold.to_numpy(dtype=np.int64) == fold
    outer_indices = np.flatnonzero(outer_mask)
    inner_indices = np.flatnonzero(~outer_mask)
    if len(outer_indices) == 0 or len(inner_indices) == 0:
        raise ValueError("P5 v2 frozen outer fold is empty or consumes the cohort")

    inner = source.iloc[inner_indices].copy().reset_index().rename(columns={"index": "source_index"})
    prefit_indices, calibration_indices = _grouped_partition(
        inner, n_splits=5, fold=0, seed=int(inner_seed) + 1000 + fold,
    )
    prefit = inner.iloc[prefit_indices].copy().reset_index().rename(columns={"index": "inner_index"})
    fit_indices, monitor_indices = _grouped_partition(
        prefit, n_splits=4, fold=0, seed=int(inner_seed) + 2000 + fold,
    )

    roles = np.full(len(source), "outer_evaluation", dtype=object)
    calibration_source = inner.iloc[calibration_indices].source_index.to_numpy(dtype=np.int64)
    prefit_source = prefit.source_index.to_numpy(dtype=np.int64)
    roles[calibration_source] = "calibration"
    roles[prefit_source[fit_indices]] = "fit"
    roles[prefit_source[monitor_indices]] = "monitor"
    source["role"] = roles

    subject_sets = {
        role: set(source.loc[source.role.eq(role), "subject_id"].astype(str)) for role in ROLES
    }
    if any(subject_sets[left] & subject_sets[right] for left, right in combinations(ROLES, 2)):
        raise RuntimeError("P5 v2 subject leakage across four roles")
    frozen_outer_subjects = set(assignment.loc[assignment.outer_fold.eq(fold), "subject_id"].astype(str))
    if subject_sets["outer_evaluation"] != frozen_outer_subjects:
        raise RuntimeError("P5 v2 inner splitting changed frozen outer membership")
    for role in ROLES:
        if source.loc[source.role.eq(role), "label"].nunique() != 2:
            raise ValueError(f"P5 v2 role {role} does not contain both outcome classes")

    settings = {
        "protocol_version": PROTOCOL_VERSION,
        "outer_folds": 5,
        "outer_fold": fold,
        "historical_outer_seed": HISTORICAL_OUTER_SEED,
        "inner_role_seed": int(inner_seed),
        "outer_assignment_sha256": bundle.metadata["full_outer_assignment_sha256"],
        "ordered_source_rows_sha256": bundle.metadata["ordered_source_rows_sha256"],
        "calibration_folds": 5,
        "calibration_fold": 0,
        "monitor_folds_within_prefit": 4,
        "monitor_fold": 0,
        "target_inner_ratios": {"fit": 0.6, "monitor": 0.2, "calibration": 0.2},
    }
    rows = [
        {
            "source_order": int(index), "stay_id": str(row.stay_id),
            "subject_id": str(row.subject_id), "label": int(row.label),
            "role": str(row.role),
        }
        for index, row in enumerate(source.itertuples(index=False))
    ]
    fingerprint = canonical_hash({
        "settings": settings,
        "ledger_sha256": authorization.ledger_sha256,
        "rows": rows,
    })
    return V2FourRoleSplit(
        manifest=source,
        fingerprint=fingerprint,
        settings=settings,
        ledger_sha256=authorization.ledger_sha256,
        outer_assignment_sha256=bundle.metadata["full_outer_assignment_sha256"],
        ordered_source_rows_sha256=bundle.metadata["ordered_source_rows_sha256"],
    )


def public_v2_split_summary(split: V2FourRoleSplit) -> dict[str, Any]:
    return {
        "protocol_version": PROTOCOL_VERSION,
        "split_fingerprint": split.fingerprint,
        "ledger_sha256": split.ledger_sha256,
        "settings": dict(split.settings),
        "role_counts": {role: int(split.manifest.role.eq(role).sum()) for role in ROLES},
        "role_subject_counts": {role: len(split.subjects(role)) for role in ROLES},
        "role_subject_hashes": {role: ordered_string_hash(split.subjects(role)) for role in ROLES},
        "historical_validation_accessed": False,
        "historical_test_accessed": False,
        "patient_identifiers_published": False,
    }

