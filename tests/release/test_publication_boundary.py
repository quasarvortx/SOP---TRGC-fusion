from __future__ import annotations

import importlib
from pathlib import Path

import pytest


def _checker():
    try:
        return importlib.import_module("tools.release.check_publication_boundary")
    except ModuleNotFoundError:
        pytest.fail("publication boundary checker is missing")


@pytest.mark.parametrize("name", ["weights.ckpt", "cache.sqlite3", "evidence.zip"])
def test_rejects_forbidden_artifact_types(tmp_path: Path, name: str) -> None:
    (tmp_path / name).write_bytes(b"synthetic fixture")

    violations = _checker().scan_public_tree(tmp_path)

    assert [(item.code, item.path) for item in violations] == [
        ("forbidden-extension", name)
    ]


def test_rejects_private_absolute_path_in_text(tmp_path: Path) -> None:
    (tmp_path / "runner.py").write_text(
        "DATA_ROOT = r'" + "C:" + "\\MedModWork\\paired" + "'\n",
        encoding="utf-8",
    )

    violations = _checker().scan_public_tree(tmp_path)

    assert [(item.code, item.path) for item in violations] == [
        ("private-absolute-path", "runner.py")
    ]


def test_rejects_patient_level_csv_columns(tmp_path: Path) -> None:
    (tmp_path / "predictions.csv").write_text(
        "subject_id,prediction\n123,0.7\n", encoding="utf-8"
    )

    violations = _checker().scan_public_tree(tmp_path)

    assert {(item.code, item.path) for item in violations} == {
        ("patient-level-column", "predictions.csv"),
        ("restricted-name", "predictions.csv"),
    }


def test_rejects_secret_material(tmp_path: Path) -> None:
    (tmp_path / "service.env").write_text(
        "OPENAI_API_KEY=" + "sk-proj-" + "synthetic-not-a-real-secret\n",
        encoding="utf-8",
    )

    violations = _checker().scan_public_tree(tmp_path)

    assert [(item.code, item.path) for item in violations] == [
        ("secret-material", "service.env")
    ]


def test_accepts_aggregate_metric_table(tmp_path: Path) -> None:
    (tmp_path / "aggregate.csv").write_text(
        "metric,value\nbrier,0.123456789\n", encoding="utf-8"
    )

    _checker().assert_public_tree_safe(tmp_path)
