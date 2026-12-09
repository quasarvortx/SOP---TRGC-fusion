"""Build reviewed aggregate-only Phase 2 result projections."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from pathlib import PurePosixPath, PureWindowsPath
import re
import zipfile


EXPECTED_P10_SHA256 = (
    "75969a9188a53dfe5d72fc9ee672c4f2ece48601fb95d041aa0094fc67ea6294"
)
_EVIDENCE_PREFIX = "TRCG_P10_MASTER_MANUSCRIPT_EVIDENCE_V1"


_TABLE_SPECS = {
    "15_CORRECTED_DEVELOPMENT_RESULTS.csv": {
        "output_name": "corrected_development_results.csv",
        "input": [
            "result_id",
            "model",
            "population",
            "scale",
            "metric",
            "value",
            "aggregation",
            "source",
            "pointer",
        ],
        "output": [
            "result_id",
            "model",
            "population",
            "scale",
            "metric",
            "value",
            "aggregation",
        ],
        "rename": {},
    },
    "22_AVAILABILITY_SENSITIVITY.csv": {
        "output_name": "availability_sensitivity.csv",
        "input": ["result_id", "path", "value", "source"],
        "output": ["result_id", "metric_path", "value"],
        "rename": {"metric_path": "path"},
    },
    "06_COHORT_FLOW.csv": {
        "output_name": "cohort_flow.csv",
        "input": ["cohort", "stays", "subjects", "deaths", "status"],
        "output": ["cohort", "stays", "subjects", "deaths", "status"],
        "rename": {},
    },
    "16_HISTORICAL_TEST_RESULTS.csv": {
        "output_name": "historical_test_results.csv",
        "input": [
            "result_id",
            "population",
            "model",
            "scale",
            "metric",
            "value",
            "aggregation",
            "source",
            "pointer",
        ],
        "output": [
            "result_id",
            "population",
            "model",
            "scale",
            "metric",
            "value",
            "aggregation",
        ],
        "rename": {},
    },
    "17_PAIRED_STATISTICAL_COMPARISONS.csv": {
        "output_name": "paired_statistical_comparisons.csv",
        "input": [
            "comparison_id",
            "phase",
            "family",
            "model_a",
            "model_b",
            "population",
            "scale",
            "metric",
            "difference",
            "ci_lower",
            "ci_upper",
            "raw_p",
            "holm_p",
            "significant",
            "source",
            "pointer",
        ],
        "output": [
            "comparison_id",
            "phase",
            "family",
            "model_a",
            "model_b",
            "population",
            "scale",
            "metric",
            "difference",
            "ci_lower",
            "ci_upper",
            "raw_p",
            "holm_p",
            "significant",
        ],
        "rename": {},
    },
    "18_CALIBRATION_DIAGNOSTICS.csv": {
        "output_name": "calibration_diagnostics.csv",
        "input": [
            "phase",
            "population",
            "model",
            "scale",
            "diagnostic",
            "value",
            "source",
            "pointer",
        ],
        "output": [
            "phase",
            "population",
            "model",
            "scale",
            "diagnostic",
            "value",
        ],
        "rename": {},
    },
    "20_FOLD_SEED_VARIABILITY.csv": {
        "output_name": "fold_seed_variability.csv",
        "input": [
            "phase",
            "fold",
            "seed",
            "model",
            "scale",
            "metric",
            "value",
            "source",
            "pointer",
        ],
        "output": [
            "phase",
            "fold",
            "seed",
            "model",
            "scale",
            "metric",
            "value",
        ],
        "rename": {},
    },
    "21_MISSING_CXR_RESULTS.csv": {
        "output_name": "missing_cxr_results.csv",
        "input": [
            "result_id",
            "experiment",
            "population",
            "level",
            "scale",
            "model",
            "metric",
            "statistic",
            "value",
            "source",
            "pointer",
        ],
        "output": [
            "result_id",
            "experiment",
            "population",
            "level",
            "scale",
            "model",
            "metric",
            "statistic",
            "value",
        ],
        "rename": {},
    },
    "23_COMPUTATIONAL_COMPLEXITY.csv": {
        "output_name": "computational_complexity.csv",
        "input": ["result_id", "section", "path", "value", "source", "pointer"],
        "output": ["result_id", "section", "metric_path", "value"],
        "rename": {"metric_path": "path"},
    },
}

_EXCLUDED_TABLES = {"19_RELIABILITY_BINS.csv"}


class UnsafeProjectionError(ValueError):
    """Raised when evidence does not match the reviewed public schema."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_projection(
    zip_path: Path, output_dir: Path, *, expected_sha256: str
) -> list[Path]:
    """Build projections only from the explicitly authenticated evidence ZIP."""

    actual_sha256 = _sha256(zip_path)
    if actual_sha256.lower() != expected_sha256.lower():
        raise UnsafeProjectionError(
            f"evidence SHA-256 mismatch: expected {expected_sha256}, got {actual_sha256}"
        )
    projections: list[tuple[Path, list[str], list[dict[str, str]]]] = []
    source_entries: dict[str, str] = {}
    with zipfile.ZipFile(zip_path) as archive:
        for entry_name, spec in _TABLE_SPECS.items():
            archive_name = f"{_EVIDENCE_PREFIX}/{entry_name}"
            try:
                raw = archive.read(archive_name)
            except KeyError as error:
                raise UnsafeProjectionError(
                    f"required evidence table is missing: {entry_name}"
                ) from error
            source_entries[entry_name] = hashlib.sha256(raw).hexdigest()
            reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
            if reader.fieldnames != spec["input"]:
                raise UnsafeProjectionError(
                    f"unexpected columns in evidence table: {entry_name}"
                )
            fields, rows = sanitize_table(entry_name, list(reader))
            projections.append((output_dir / spec["output_name"], fields, rows))

    provenance_path = output_dir / "provenance.json"
    targets = [path for path, _, _ in projections] + [provenance_path]
    existing = [path for path in targets if path.exists()]
    if existing:
        raise UnsafeProjectionError(
            "refusing to overwrite projected result: "
            + ", ".join(str(path) for path in existing)
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    for path, fields, rows in projections:
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

    provenance = {
        "artifact_type": "TRCG_PHASE2_PUBLIC_AGGREGATE_PROJECTION_V1",
        "source_archive": zip_path.name,
        "source_sha256": actual_sha256,
        "source_entries": source_entries,
        "dropped_columns": ["source", "pointer"],
        "excluded_tables": sorted(_EXCLUDED_TABLES),
        "notes": [
            "Numeric values are copied as strings without rounding.",
            "Internal source paths and JSON pointers are omitted.",
            "Reliability bins are excluded pending explicit small-cell clearance.",
        ],
    }
    provenance_path.write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return targets


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build reviewed aggregate-only TRCG-Fusion Phase 2 results."
    )
    parser.add_argument("evidence_zip", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--expected-sha256", default=EXPECTED_P10_SHA256)
    args = parser.parse_args()
    for path in build_projection(
        args.evidence_zip,
        args.output_dir,
        expected_sha256=args.expected_sha256,
    ):
        print(path)


def sanitize_table(
    entry_name: str, rows: list[dict[str, str]]
) -> tuple[list[str], list[dict[str, str]]]:
    """Return the reviewed public columns and rows for one evidence table."""

    if entry_name in _EXCLUDED_TABLES:
        raise UnsafeProjectionError(
            "reliability bins require unresolved small-cell review"
        )
    if entry_name not in _TABLE_SPECS:
        raise UnsafeProjectionError(f"unsupported evidence table: {entry_name}")
    spec = _TABLE_SPECS[entry_name]
    input_fields = spec["input"]
    if any(list(row) != input_fields for row in rows):
        raise UnsafeProjectionError("unexpected columns in evidence table")
    output_fields = spec["output"]
    rename = spec["rename"]
    sanitized = [
        {field: row[rename.get(field, field)] for field in output_fields}
        for row in rows
    ]
    for row in sanitized:
        metric_path = row.get("metric_path")
        safe_json_pointer = bool(
            entry_name == "22_AVAILABILITY_SENSITIVITY.csv"
            and metric_path
            and re.fullmatch(r"/[A-Za-z0-9_.:-]+(?:/[A-Za-z0-9_.:-]+)*", metric_path)
        )
        if metric_path and (
            PureWindowsPath(metric_path).is_absolute()
            or (PurePosixPath(metric_path).is_absolute() and not safe_json_pointer)
        ):
            raise UnsafeProjectionError("absolute path in public metric path")
    return output_fields, sanitized


if __name__ == "__main__":
    main()
