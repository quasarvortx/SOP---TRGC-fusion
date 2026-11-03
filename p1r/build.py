"""CLI for versioned P1 repair artifacts; never writes historical caches."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import torch

from p1r.cohort import repair_manifest
from p1r.ehr import PIPELINE_VERSION, build_stay, fit_preprocessor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACT_ROOT = PROJECT_ROOT / "p1r" / "artifacts"
DEFAULT_HISTORICAL_MANIFEST = PROJECT_ROOT / "cache" / "trcg_manifest.csv"
DEFAULT_ALL_STAYS = PROJECT_ROOT / "data" / "all_stays.csv"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temp, index=False)
    os.replace(temp, path)


def resolve_artifact_root(value: str | Path | None = None) -> Path:
    root = Path(value) if value is not None else DEFAULT_ARTIFACT_ROOT
    root = root.expanduser().resolve()
    project = PROJECT_ROOT.resolve()
    if root == project or root == (project / "cache").resolve():
        raise ValueError("P1R output cannot be the historical project root or cache")
    return root


def _write_marker(root: Path, **updates: Any) -> dict[str, Any]:
    marker_path = root / "p1r_run.json"
    marker = {
        "pipeline_version": PIPELINE_VERSION,
        "artifact_root": str(root),
        "historical_artifacts_reused": False,
        "historical_test_for_development": False,
    }
    if marker_path.exists():
        previous = json.loads(marker_path.read_text(encoding="utf-8"))
        if previous.get("pipeline_version") != PIPELINE_VERSION:
            raise ValueError(f"incompatible repair marker: {marker_path}")
        marker.update(previous)
    marker.update(updates)
    _atomic_text(marker_path, json.dumps(marker, indent=2, sort_keys=True) + "\n")
    return marker


def build_cohort_artifacts(
    artifact_root: str | Path,
    historical_manifest_path: str | Path = DEFAULT_HISTORICAL_MANIFEST,
    all_stays_path: str | Path = DEFAULT_ALL_STAYS,
) -> dict[str, Any]:
    root = resolve_artifact_root(artifact_root)
    historical_path = Path(historical_manifest_path).resolve()
    stays_path = Path(all_stays_path).resolve()
    historical = pd.read_csv(
        historical_path, dtype={"stay_id": str, "subject_id": str, "dicom_id": str}
    )
    stays = pd.read_csv(stays_path, dtype={"stay_id": str, "subject_id": str})
    repaired, review_rows, audit = repair_manifest(historical, stays)
    manifest_path = root / "cache" / "trcg_manifest.csv"
    _atomic_csv(repaired, manifest_path)
    _atomic_csv(review_rows, root / "audits" / "cohort_review_rows.csv")
    audit.update({
        "pipeline_version": PIPELINE_VERSION,
        "historical_manifest": str(historical_path),
        "historical_manifest_sha256": _sha256(historical_path),
        "all_stays": str(stays_path),
        "all_stays_sha256": _sha256(stays_path),
        "corrected_manifest": str(manifest_path),
        "corrected_manifest_sha256": _sha256(manifest_path),
        "eligibility_rule": "outtime, dischtime, and precise deathtime must be strictly after ICU intime + 48h",
    })
    _atomic_text(root / "audits" / "cohort_audit.json", json.dumps(audit, indent=2) + "\n")
    _write_marker(root, corrected_manifest_sha256=audit["corrected_manifest_sha256"])
    return audit


def build_preprocessor_artifacts(artifact_root: str | Path) -> dict[str, Any]:
    root = resolve_artifact_root(artifact_root)
    marker = _write_marker(root)
    manifest_path = root / "cache" / "trcg_manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"build the corrected cohort first: {manifest_path}")
    current_hash = _sha256(manifest_path)
    if marker.get("corrected_manifest_sha256") != current_hash:
        raise ValueError("corrected manifest differs from the P1R run marker")
    manifest = pd.read_csv(manifest_path, dtype={"stay_id": str, "subject_id": str})
    fitted = fit_preprocessor(manifest)
    fitted["manifest_sha256"] = current_hash
    fitted["source_range_rules"] = (
        "MedMod mimic3benchmark/resources/variable_ranges.csv; "
        "constants are vendored in p1r.ehr"
    )
    output = root / "cache" / "ehr_preprocessor.json"
    _atomic_text(output, json.dumps(fitted, indent=2, sort_keys=True) + "\n")
    audit = {
        "pipeline_version": PIPELINE_VERSION,
        "fit_split": "train",
        "fit_stays": fitted["fit_stays"],
        "fit_rows_within_48h": fitted["fit_rows_within_48h"],
        "manifest_sha256": current_hash,
        "cleaning_counts": fitted["cleaning_counts"],
        "numeric_stats": fitted["numeric_stats"],
    }
    _atomic_text(root / "audits" / "ehr_preprocessing_audit.json", json.dumps(audit, indent=2) + "\n")
    _write_marker(root, ehr_preprocessor_sha256=_sha256(output))
    return audit


def build_event_cache_artifacts(
    artifact_root: str | Path,
    splits: Iterable[str] = ("train", "val"),
) -> dict[str, int]:
    root = resolve_artifact_root(artifact_root)
    marker = _write_marker(root)
    manifest_path = root / "cache" / "trcg_manifest.csv"
    prep_path = root / "cache" / "ehr_preprocessor.json"
    if not manifest_path.is_file() or not prep_path.is_file():
        raise FileNotFoundError("build corrected cohort and preprocessor before event caches")
    manifest_hash = _sha256(manifest_path)
    if marker.get("corrected_manifest_sha256") != manifest_hash:
        raise ValueError("event-cache manifest provenance mismatch")
    fitted = json.loads(prep_path.read_text(encoding="utf-8"))
    if fitted.get("pipeline_version") != PIPELINE_VERSION or fitted.get("manifest_sha256") != manifest_hash:
        raise ValueError("event-cache preprocessor provenance mismatch")
    manifest = pd.read_csv(manifest_path)
    counts: dict[str, int] = {}
    allowed = {"train", "val", "test"}
    for split in splits:
        if split not in allowed:
            raise ValueError(f"unknown split: {split}")
        rows = manifest.loc[manifest.split.eq(split)].reset_index(drop=True)
        if rows.empty:
            raise ValueError(f"corrected manifest has no {split} stays")
        samples = []
        for index, (_, row) in enumerate(rows.iterrows(), start=1):
            samples.append(build_stay(row, fitted))
            if index % 500 == 0:
                print(f"P1R event cache {split}: {index}/{len(rows)}", flush=True)
        output = root / "cache" / f"{split}_event_cache.pt"
        output.parent.mkdir(parents=True, exist_ok=True)
        temp = output.with_suffix(output.suffix + ".tmp")
        torch.save(samples, temp)
        os.replace(temp, output)
        counts[split] = len(samples)
    _atomic_text(root / "audits" / "event_cache_audit.json", json.dumps({
        "pipeline_version": PIPELINE_VERSION,
        "manifest_sha256": manifest_hash,
        "splits": counts,
        "test_built_only_when_explicitly_requested": "test" in counts,
    }, indent=2) + "\n")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("cohort", "preprocessor", "events", "all"))
    parser.add_argument("--artifact-root", default=str(DEFAULT_ARTIFACT_ROOT))
    parser.add_argument("--historical-manifest", default=str(DEFAULT_HISTORICAL_MANIFEST))
    parser.add_argument("--all-stays", default=str(DEFAULT_ALL_STAYS))
    parser.add_argument("--splits", nargs="+", choices=("train", "val", "test"), default=("train", "val"))
    args = parser.parse_args()
    if args.command in ("cohort", "all"):
        print(json.dumps(build_cohort_artifacts(
            args.artifact_root, args.historical_manifest, args.all_stays
        ), indent=2), flush=True)
    if args.command in ("preprocessor", "all"):
        print(json.dumps(build_preprocessor_artifacts(args.artifact_root), indent=2), flush=True)
    if args.command in ("events", "all"):
        print(json.dumps(build_event_cache_artifacts(args.artifact_root, args.splits), indent=2), flush=True)


if __name__ == "__main__":
    main()
