from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest


def _builder():
    from tools.release import build_phase3_results
    return build_phase3_results


def _p12(value: str = "0.12345678901234567890") -> dict:
    metric = {
        "estimable": 200,
        "mean": value,
        "sd": "0.01",
        "q025_median_q975": ["0.1", value, "0.2"],
    }
    return {
        "status": "PASS",
        "conditional_recipient_cluster_inference": [{
            "condition": "random", "contrast": "safe_own_minus_ehr",
            "brier_difference": value, "ci95": ["0.1", "0.2"],
            "p": "0.03", "p_holm": "0.04",
        }],
        "descriptive_assignment_results": [{
            "support": "primary", "condition": "random", "model": "safe_trcg",
            "own": {"auroc": value, "average_precision": value, "brier": value,
                    "log_loss": value, "calibration_intercept": value,
                    "calibration_slope": value},
            "shuffled": {name: metric for name in (
                "auroc", "average_precision", "brier", "log_loss",
                "calibration_intercept", "calibration_slope")},
            "own_advantage": {name: metric for name in (
                "auroc", "average_precision", "brier", "log_loss")},
        }],
        "stage": "p12",
        "implementation": "a" * 64,
        "input_reports": {"score": "b" * 64},
    }


def _write(path: Path, value: dict) -> str:
    path.write_text(json.dumps(value, separators=(",", ":")), encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_projection_preserves_numeric_lexemes_and_writes_provenance(tmp_path):
    source = tmp_path / "p12.json"
    expected = _write(source, _p12())
    outputs = _builder().build_projection({"p12": source}, tmp_path / "out", {"p12": expected})
    assert {path.name for path in outputs} == {
        "cxr_substitution_brier.csv", "substitution_statistical_contrasts.csv",
        "version_registry.json", "provenance.json",
    }
    assert "0.12345678901234567890" in (tmp_path / "out" / "cxr_substitution_brier.csv").read_text()


def test_hash_mismatch_is_rejected(tmp_path):
    source = tmp_path / "p12.json"
    _write(source, _p12())
    with pytest.raises(ValueError, match="HASH_MISMATCH"):
        _builder().build_projection({"p12": source}, tmp_path / "out", {"p12": "0" * 64})


def test_unknown_schema_field_is_rejected(tmp_path):
    source = tmp_path / "p12.json"
    value = _p12()
    value["unexpected"] = True
    expected = _write(source, value)
    with pytest.raises(ValueError, match="SCHEMA"):
        _builder().build_projection({"p12": source}, tmp_path / "out", {"p12": expected})


@pytest.mark.parametrize("field,value,reason", [
    ("subject_id", "123", "IDENTIFIER_FIELD"),
    ("note", "C:" + r"\\Users\\private\\artifact", "PRIVATE_PATH"),
])
def test_identifiers_and_private_paths_are_rejected(tmp_path, field, value, reason):
    source = tmp_path / "p12.json"
    evidence = _p12()
    evidence["descriptive_assignment_results"][0][field] = value
    expected = _write(source, evidence)
    with pytest.raises(ValueError, match=reason):
        _builder().build_projection({"p12": source}, tmp_path / "out", {"p12": expected})


def test_overwrite_is_rejected(tmp_path):
    source = tmp_path / "p12.json"
    expected = _write(source, _p12())
    _builder().build_projection({"p12": source}, tmp_path / "out", {"p12": expected})
    with pytest.raises(FileExistsError):
        _builder().build_projection({"p12": source}, tmp_path / "out", {"p12": expected})


def test_arm_c_performance_input_is_not_supported(tmp_path):
    source = tmp_path / "arm_c.json"
    expected = _write(source, {"effect": "0.1"})
    with pytest.raises(ValueError, match="UNSUPPORTED_EVIDENCE"):
        _builder().build_projection({"arm_c": source}, tmp_path / "out", {"arm_c": expected})


def test_sparse_unsuppressed_subgroup_is_rejected(tmp_path):
    source = tmp_path / "p15.json"
    row = {
        "comparator": "ehr", "stratum": "small", "other_metric_gain_bootstrap": {},
        "stays": 8, "subjects": 8, "deaths": 2, "metrics": {},
        "brier_gain": "0.1", "ci95": ["0", "0.2"],
        "improved": 4, "worsened": 4, "tied": 0,
    }
    evidence = {
        "status": "PASS", "subgroups": [row], "interactions": [], "unavailable": [],
        "stage": "p15", "implementation": "a" * 64,
        "input_reports": {"score": "b" * 64},
    }
    expected = _write(source, evidence)
    with pytest.raises(ValueError, match="SPARSE_CELL"):
        _builder().build_projection({"p15": source}, tmp_path / "out", {"p15": expected})
