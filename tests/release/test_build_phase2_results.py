import csv
import hashlib
import io
import json
from importlib.util import find_spec
from pathlib import Path
import subprocess
import sys
import zipfile

import pytest

from tools.release import build_phase2_results as projection


def test_projection_module_exists() -> None:
    assert find_spec("tools.release.build_phase2_results") is not None


def test_sanitize_preserves_precision_and_drops_internal_provenance() -> None:
    rows = [
        {
            "result_id": "D1",
            "model": "safe_trcg",
            "population": "corrected_development",
            "scale": "calibrated",
            "metric": "auroc",
            "value": "0.81010200000000001",
            "aggregation": "pooled",
            "source": r"C:\private\aggregate.json",
            "pointer": "$.summary.safe_trcg.auroc",
        }
    ]

    fields, sanitized = projection.sanitize_table(
        "15_CORRECTED_DEVELOPMENT_RESULTS.csv", rows
    )

    assert fields == [
        "result_id",
        "model",
        "population",
        "scale",
        "metric",
        "value",
        "aggregation",
    ]
    assert sanitized[0]["value"] == "0.81010200000000001"
    assert "source" not in sanitized[0]
    assert "pointer" not in sanitized[0]


def test_sanitize_rejects_an_unreviewed_column() -> None:
    rows = [
        {
            "result_id": "D1",
            "model": "safe_trcg",
            "population": "corrected_development",
            "scale": "calibrated",
            "metric": "auroc",
            "value": "0.81",
            "aggregation": "pooled",
            "source": "aggregate.json",
            "pointer": "$.summary",
            "subject_id": "123",
        }
    ]

    with pytest.raises(projection.UnsafeProjectionError, match="unexpected columns"):
        projection.sanitize_table("15_CORRECTED_DEVELOPMENT_RESULTS.csv", rows)


def test_metric_path_is_renamed_in_public_output() -> None:
    rows = [
        {
            "result_id": "A1",
            "path": "paired.primary.stays",
            "value": "6622",
            "source": r"C:\private\availability.json",
        }
    ]

    fields, sanitized = projection.sanitize_table(
        "22_AVAILABILITY_SENSITIVITY.csv", rows
    )

    assert fields == ["result_id", "metric_path", "value"]
    assert sanitized == [
        {"result_id": "A1", "metric_path": "paired.primary.stays", "value": "6622"}
    ]


def test_metric_path_rejects_a_local_absolute_path() -> None:
    rows = [
        {
            "result_id": "A1",
            "path": r"C:\private\availability.json",
            "value": "6622",
            "source": "aggregate.json",
        }
    ]

    with pytest.raises(projection.UnsafeProjectionError, match="absolute path"):
        projection.sanitize_table("22_AVAILABILITY_SENSITIVITY.csv", rows)


def test_availability_metric_path_allows_a_safe_json_pointer() -> None:
    rows = [
        {
            "result_id": "A1",
            "path": "/pooled/calibrated/safe_trcg/corrected/auroc",
            "value": "0.81",
            "source": "aggregate.json",
        }
    ]

    _, sanitized = projection.sanitize_table(
        "22_AVAILABILITY_SENSITIVITY.csv", rows
    )

    assert sanitized[0]["metric_path"] == rows[0]["path"]


def test_reliability_bins_are_explicitly_excluded_for_small_cells() -> None:
    with pytest.raises(projection.UnsafeProjectionError, match="small-cell review"):
        projection.sanitize_table("19_RELIABILITY_BINS.csv", [])


def test_build_projection_rejects_an_unexpected_archive_hash(tmp_path: Path) -> None:
    evidence = tmp_path / "evidence.zip"
    evidence.write_bytes(b"not the authenticated evidence")

    with pytest.raises(projection.UnsafeProjectionError, match="SHA-256 mismatch"):
        projection.build_projection(
            evidence, tmp_path / "results", expected_sha256="0" * 64
        )


def test_build_projection_writes_only_reviewed_tables(tmp_path: Path) -> None:
    tables = {
        "06_COHORT_FLOW.csv": (
            ["cohort", "stays", "subjects", "deaths", "status"],
            ["historical_primary", "1226", "1113", "175", "corrected"],
        ),
        "15_CORRECTED_DEVELOPMENT_RESULTS.csv": (
            [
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
            ["D1", "safe_trcg", "development", "calibrated", "auroc", "0.81", "pooled", r"C:\private\a.json", "$.x"],
        ),
        "16_HISTORICAL_TEST_RESULTS.csv": (
            ["result_id", "population", "model", "scale", "metric", "value", "aggregation", "source", "pointer"],
            ["H1", "primary", "safe_trcg", "calibrated", "auroc", "0.810102", "pooled", r"C:\private\b.json", "$.x"],
        ),
        "17_PAIRED_STATISTICAL_COMPARISONS.csv": (
            ["comparison_id", "phase", "family", "model_a", "model_b", "population", "scale", "metric", "difference", "ci_lower", "ci_upper", "raw_p", "holm_p", "significant", "source", "pointer"],
            ["C1", "historical", "primary", "safe_trcg", "ehr", "primary", "calibrated", "auroc", "0.01", "-0.01", "0.02", "0.1", "0.4", "False", r"C:\private\c.json", "$.x"],
        ),
        "18_CALIBRATION_DIAGNOSTICS.csv": (
            ["phase", "population", "model", "scale", "diagnostic", "value", "source", "pointer"],
            ["historical", "primary", "safe_trcg", "calibrated", "slope", "1.01", r"C:\private\d.json", "$.x"],
        ),
        "20_FOLD_SEED_VARIABILITY.csv": (
            ["phase", "fold", "seed", "model", "scale", "metric", "value", "source", "pointer"],
            ["development", "2", "42", "safe_trcg", "calibrated", "auroc", "0.80", r"C:\private\e.json", "$.x"],
        ),
        "21_MISSING_CXR_RESULTS.csv": (
            ["result_id", "experiment", "population", "level", "scale", "model", "metric", "statistic", "value", "source", "pointer"],
            ["M1", "simulated", "development", "0.5", "calibrated", "safe_trcg", "auroc", "mean", "0.79", r"C:\private\f.json", "$.x"],
        ),
        "22_AVAILABILITY_SENSITIVITY.csv": (
            ["result_id", "path", "value", "source"],
            ["A1", "paired.primary.stays", "6622", r"C:\private\g.json"],
        ),
        "23_COMPUTATIONAL_COMPLEXITY.csv": (
            ["result_id", "section", "path", "value", "source", "pointer"],
            ["P1", "parameters", "safe_trcg.total", "123", r"C:\private\h.json", "$.x"],
        ),
    }
    evidence = tmp_path / "evidence.zip"
    with zipfile.ZipFile(evidence, "w") as archive:
        for name, (fields, row) in tables.items():
            stream = io.StringIO(newline="")
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(fields)
            writer.writerow(row)
            archive.writestr(
                f"TRCG_P10_MASTER_MANUSCRIPT_EVIDENCE_V1/{name}",
                stream.getvalue(),
            )
    expected_hash = hashlib.sha256(evidence.read_bytes()).hexdigest()

    created = projection.build_projection(
        evidence, tmp_path / "results", expected_sha256=expected_hash
    )

    assert {path.name for path in created} == {
        "cohort_flow.csv",
        "corrected_development_results.csv",
        "historical_test_results.csv",
        "paired_statistical_comparisons.csv",
        "calibration_diagnostics.csv",
        "fold_seed_variability.csv",
        "missing_cxr_results.csv",
        "availability_sensitivity.csv",
        "computational_complexity.csv",
        "provenance.json",
    }
    development = list(
        csv.DictReader(
            (tmp_path / "results" / "corrected_development_results.csv").open(
                encoding="utf-8", newline=""
            )
        )
    )
    assert development[0]["value"] == "0.81"
    assert "source" not in development[0]
    provenance = json.loads(
        (tmp_path / "results" / "provenance.json").read_text(encoding="utf-8")
    )
    assert provenance["source_sha256"] == expected_hash
    assert provenance["excluded_tables"] == ["19_RELIABILITY_BINS.csv"]


def test_cli_defines_projection_functions_before_execution(tmp_path: Path) -> None:
    evidence = tmp_path / "evidence.zip"
    with zipfile.ZipFile(evidence, "w") as archive:
        for name, spec in projection._TABLE_SPECS.items():
            stream = io.StringIO(newline="")
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(spec["input"])
            writer.writerow(["safe.metric" if field == "path" else "x" for field in spec["input"]])
            archive.writestr(
                f"TRCG_P10_MASTER_MANUSCRIPT_EVIDENCE_V1/{name}",
                stream.getvalue(),
            )
    expected_hash = hashlib.sha256(evidence.read_bytes()).hexdigest()

    completed = subprocess.run(
        [
            sys.executable,
            str(Path(projection.__file__)),
            str(evidence),
            str(tmp_path / "cli-results"),
            "--expected-sha256",
            expected_hash,
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
