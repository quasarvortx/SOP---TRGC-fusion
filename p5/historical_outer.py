"""Frozen reconstruction of the historical P3/P4 outer-fold partition."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold

from p5.hashing import (
    canonical_hash,
    file_sha256,
    ordered_row_hash,
    ordered_string_hash,
    seal_record,
    verify_record_seal,
)
from p5.splitting import GENERATED_ROOT


HISTORICAL_OUTER_VERSION = "p5-historical-outer-v1"
HISTORICAL_OUTER_SEED = 12046
OUTER_FOLDS = 5
EXAMINED_FOLDS = (0, 1)
CANDIDATE_FOLDS = (2, 3, 4)
ASSIGNMENT_FILE = "outer_assignment.csv"
MARKER_FILE = "outer_assignment.json"
SOURCE_COLUMNS = (
    "subject_id", "stay_id", "split", "label", "cxr_hour", "cxr_age",
    "prediction_hour",
)
ASSIGNMENT_COLUMNS = ("source_order", "subject_id", "stay_id", "label", "outer_fold")


@dataclass(frozen=True)
class HistoricalOuterBundle:
    source_manifest: pd.DataFrame
    assignment: pd.DataFrame
    metadata: dict[str, Any]


def _required_file(path: str | Path, label: str) -> Path:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"historical {label} is missing: {source}")
    return source


def _load_source(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, dtype={"subject_id": str, "stay_id": str})
    missing = set(SOURCE_COLUMNS) - set(raw.columns)
    if missing:
        raise ValueError(f"corrected P1R source manifest lacks columns: {sorted(missing)}")
    # Boolean selection preserves the exact source-file order used historically.
    frame = raw.loc[raw["split"].astype(str).eq("train"), list(SOURCE_COLUMNS)].copy()
    frame.reset_index(drop=True, inplace=True)
    if frame.empty or not frame["split"].eq("train").all():
        raise ValueError("historical outer reconstruction requires corrected train rows only")
    if frame["stay_id"].duplicated().any():
        raise ValueError("corrected training source has duplicate stay IDs")
    labels = pd.to_numeric(frame["label"], errors="raise").to_numpy(dtype=np.int64)
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("corrected training source labels are not binary")
    prediction = pd.to_numeric(frame["prediction_hour"], errors="coerce").to_numpy(float)
    if not np.isfinite(prediction).all() or not np.allclose(prediction, 48.0):
        raise ValueError("historical outer reconstruction requires the 48-hour cohort")
    hours = pd.to_numeric(frame["cxr_hour"], errors="coerce").to_numpy(float)
    ages = pd.to_numeric(frame["cxr_age"], errors="coerce").to_numpy(float)
    if not np.isfinite(hours).all() or np.any((hours < 0.0) | (hours > 48.0)):
        raise ValueError("corrected training source contains CXR time outside [0,48]")
    if not np.allclose(ages, 48.0 - hours, atol=1e-4):
        raise ValueError("corrected training source image age is inconsistent")
    frame["label"] = labels
    return frame


def _ordered_source_rows(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {"stay_id": str(row.stay_id), "subject_id": str(row.subject_id), "label": int(row.label)}
        for row in frame.itertuples(index=False)
    ]


def _reconstruct(frame: pd.DataFrame) -> pd.DataFrame:
    subjects = frame["subject_id"].astype(str).to_numpy()
    labels = frame["label"].to_numpy(dtype=np.int64)
    splitter = StratifiedGroupKFold(
        n_splits=OUTER_FOLDS, shuffle=True, random_state=HISTORICAL_OUTER_SEED,
    )
    outer_fold = np.full(len(frame), -1, dtype=np.int64)
    for fold, (_, held) in enumerate(splitter.split(np.zeros(len(frame)), labels, groups=subjects)):
        outer_fold[np.asarray(held, dtype=np.int64)] = fold
    if np.any(outer_fold < 0):
        raise RuntimeError("historical outer reconstruction left unassigned stays")
    return pd.DataFrame({
        "source_order": np.arange(len(frame), dtype=np.int64),
        "subject_id": frame["subject_id"].astype(str).to_numpy(),
        "stay_id": frame["stay_id"].astype(str).to_numpy(),
        "label": labels,
        "outer_fold": outer_fold,
    })


def _load_historical_split(path: Path, source: pd.DataFrame, fold: int) -> set[str]:
    historical = pd.read_csv(path, dtype={"subject_id": str, "stay_id": str})
    required = {"subject_id", "stay_id", "label", "role"}
    if required - set(historical.columns):
        raise ValueError(f"historical fold {fold} split manifest is incomplete")
    if historical["stay_id"].duplicated().any() or set(historical["stay_id"]) != set(source["stay_id"]):
        raise ValueError(f"historical fold {fold} stay population differs from corrected source")
    aligned = historical.set_index("stay_id").loc[source["stay_id"]]
    if not np.array_equal(aligned["subject_id"].astype(str).to_numpy(), source["subject_id"].to_numpy()):
        raise ValueError(f"historical fold {fold} subject/stay mapping mismatch")
    if not np.array_equal(aligned["label"].to_numpy(dtype=np.int64), source["label"].to_numpy(dtype=np.int64)):
        raise ValueError(f"historical fold {fold} label mapping mismatch")
    return set(historical.loc[historical["role"].eq("development"), "stay_id"].astype(str))


def _assignment_records(assignment: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {
            "source_order": int(row.source_order), "subject_id": str(row.subject_id),
            "stay_id": str(row.stay_id), "label": int(row.label),
            "outer_fold": int(row.outer_fold),
        }
        for row in assignment.itertuples(index=False)
    ]


def build_historical_outer_bundle(
    source_manifest_path: str | Path,
    p3_fold0_split_path: str | Path,
    p4_fold1_split_path: str | Path,
) -> HistoricalOuterBundle:
    """Reconstruct and validate the exact historical five-fold assignment."""

    source_path = _required_file(source_manifest_path, "corrected source manifest")
    p3_path = _required_file(p3_fold0_split_path, "P3 fold-0 split evidence")
    p4_path = _required_file(p4_fold1_split_path, "P4 fold-1 split evidence")
    source = _load_source(source_path)
    assignment = _reconstruct(source)
    p3_development = _load_historical_split(p3_path, source, 0)
    p4_development = _load_historical_split(p4_path, source, 1)
    reconstructed_fold0 = set(assignment.loc[assignment.outer_fold.eq(0), "stay_id"])
    reconstructed_fold1 = set(assignment.loc[assignment.outer_fold.eq(1), "stay_id"])
    equivalence = {
        "p3_fold0": reconstructed_fold0 == p3_development,
        "p4_fold1": reconstructed_fold1 == p4_development,
    }
    if not all(equivalence.values()):
        raise ValueError("historical P3/P4 outer-fold equivalence failed")

    subject_sets = {
        fold: set(assignment.loc[assignment.outer_fold.eq(fold), "subject_id"])
        for fold in range(OUTER_FOLDS)
    }
    pairwise = all(not (subject_sets[left] & subject_sets[right])
                   for left, right in combinations(range(OUTER_FOLDS), 2))
    all_subjects = set(source["subject_id"].astype(str))
    complete = pairwise and set().union(*subject_sets.values()) == all_subjects
    if not pairwise or not complete:
        raise ValueError("historical outer folds are not a complete subject partition")
    intersections = {
        f"fold{candidate}_vs_fold{examined}": len(subject_sets[candidate] & subject_sets[examined])
        for candidate in CANDIDATE_FOLDS for examined in EXAMINED_FOLDS
    }
    if any(intersections.values()):
        raise ValueError("candidate outer fold overlaps an examined historical fold")

    assignment_records = _assignment_records(assignment)
    metadata = {
        "assignment_version": HISTORICAL_OUTER_VERSION,
        "source_manifest_sha256": file_sha256(source_path),
        "ordered_source_rows_sha256": ordered_row_hash(_ordered_source_rows(source)),
        "source_row_count": int(len(source)),
        "subject_count": int(len(all_subjects)),
        "splitter": {
            "class": "sklearn.model_selection.StratifiedGroupKFold",
            "sklearn_version": str(sklearn.__version__),
            "n_splits": OUTER_FOLDS,
            "shuffle": True,
            "random_state": HISTORICAL_OUTER_SEED,
            "group_key": "subject_id",
            "stratification_label": "label",
            "input_order": "corrected_p1r_train_rows_in_exact_source_order",
        },
        "full_outer_assignment_sha256": ordered_row_hash(assignment_records),
        "per_fold_subject_hashes": {
            str(fold): ordered_string_hash(subject_sets[fold]) for fold in range(OUTER_FOLDS)
        },
        "per_fold_subject_counts": {
            str(fold): len(subject_sets[fold]) for fold in range(OUTER_FOLDS)
        },
        "per_fold_stay_counts": {
            str(fold): int(assignment.outer_fold.eq(fold).sum()) for fold in range(OUTER_FOLDS)
        },
        "historical_evidence": {
            "p3_fold0_split_sha256": file_sha256(p3_path),
            "p4_fold1_split_sha256": file_sha256(p4_path),
        },
        "historical_equivalence": equivalence,
        "pairwise_subject_disjoint": pairwise,
        "all_subjects_assigned_once": complete,
        "candidate_examined_intersections": intersections,
        "historical_validation_accessed": False,
        "historical_test_accessed": False,
        "patient_identifiers_published": False,
    }
    return HistoricalOuterBundle(source, assignment, metadata)


def _private_root(root: str | Path) -> Path:
    destination = Path(root).expanduser().resolve()
    generated = GENERATED_ROOT.resolve()
    if destination == generated or not destination.is_relative_to(generated):
        raise ValueError("historical outer assignment must be below p5/generated")
    return destination


def write_frozen_outer_assignment(bundle: HistoricalOuterBundle, root: str | Path) -> dict[str, Any]:
    destination = _private_root(root)
    destination.mkdir(parents=True, exist_ok=True)
    assignment_path = destination / ASSIGNMENT_FILE
    marker_path = destination / MARKER_FILE
    if assignment_path.exists() or marker_path.exists():
        raise FileExistsError("historical outer assignment artifact already exists")
    temporary = assignment_path.with_suffix(".csv.tmp")
    bundle.assignment.loc[:, ASSIGNMENT_COLUMNS].to_csv(temporary, index=False)
    os.replace(temporary, assignment_path)
    marker = seal_record({
        "status": "complete",
        "metadata": bundle.metadata,
        "assignment_file": ASSIGNMENT_FILE,
        "assignment_file_sha256": file_sha256(assignment_path),
    })
    temporary_marker = marker_path.with_suffix(".json.tmp")
    temporary_marker.write_text(json.dumps(marker, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary_marker, marker_path)
    return marker


def load_frozen_outer_assignment(
    root: str | Path,
    source_manifest_path: str | Path,
    p3_fold0_split_path: str | Path,
    p4_fold1_split_path: str | Path,
) -> HistoricalOuterBundle:
    destination = _private_root(root)
    marker_path = destination / MARKER_FILE
    assignment_path = destination / ASSIGNMENT_FILE
    if not marker_path.is_file() or not assignment_path.is_file():
        raise FileNotFoundError("historical outer assignment artifact is incomplete")
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    verify_record_seal(marker, label="historical outer assignment marker")
    if marker.get("status") != "complete" or marker.get("assignment_file") != ASSIGNMENT_FILE:
        raise ValueError("historical outer assignment completion marker is incompatible")
    if marker.get("assignment_file_sha256") != file_sha256(assignment_path):
        raise ValueError("historical outer assignment file hash mismatch")

    expected = build_historical_outer_bundle(
        source_manifest_path, p3_fold0_split_path, p4_fold1_split_path,
    )
    if marker.get("metadata") != expected.metadata:
        if marker.get("metadata", {}).get("source_manifest_sha256") != expected.metadata["source_manifest_sha256"]:
            raise ValueError("historical outer source manifest hash mismatch")
        if marker.get("metadata", {}).get("ordered_source_rows_sha256") != expected.metadata["ordered_source_rows_sha256"]:
            raise ValueError("historical outer source row order hash mismatch")
        raise ValueError("historical outer assignment metadata mismatch")
    observed = pd.read_csv(
        assignment_path, dtype={"subject_id": str, "stay_id": str},
    )
    if tuple(observed.columns) != ASSIGNMENT_COLUMNS:
        raise ValueError("historical outer assignment columns are incompatible")
    observed["source_order"] = observed["source_order"].astype(np.int64)
    observed["label"] = observed["label"].astype(np.int64)
    observed["outer_fold"] = observed["outer_fold"].astype(np.int64)
    if _assignment_records(observed) != _assignment_records(expected.assignment):
        raise ValueError("historical outer assignment subject/stay/label mapping mismatch")
    return HistoricalOuterBundle(expected.source_manifest, observed, expected.metadata)

