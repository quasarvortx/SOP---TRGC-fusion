from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3
import tempfile

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "scripts" / "phase3" / "targeted_combined"


def load(name: str, relative: str):
    path = BASE / relative
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def registry() -> dict:
    path = ROOT / "configs" / "phase3" / "targeted_combined_v1.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_all_reviewed_sources_are_byte_identical_to_executed_sources() -> None:
    for record in registry()["public_source_candidates"]:
        path = ROOT / record["public_path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record["executed_sha256"]


def test_targeted_statistics_holm_and_donor_map() -> None:
    stats = load("targeted_stats_test", "targeted_statistics.py")
    np.testing.assert_allclose(stats.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    subjects = np.array(["a", "b", "c", "d"])
    ages = np.array([1.0, 1.5, 2.0, 2.5])
    valid = np.ones(4, dtype=bool)
    result = stats.donor_maps(subjects, ages, valid, 2, "age_matched")
    assert result["donors"].shape == (200, 4)
    replay = stats.donor_maps(subjects, ages, valid, 2, "age_matched", result)
    np.testing.assert_array_equal(result["donors"], replay["donors"])


def test_refit_identity_and_anchor_guards() -> None:
    refit = load("targeted_refit_test", "refit/REFIT.py")
    frame = pd.DataFrame([
        {"stay_id": str(i), "subject_id": str(i // 2), "role": "fit" if i < 2454 else "monitor", "label": i % 2}
        for i in range(4908)
    ])
    rows = [(i, row.stay_id, row.subject_id, row.role, row.label, 0 if i == 0 else 1)
            for i, row in enumerate(frame.itertuples(index=False))]
    counts = {}
    for row in rows:
        key = row[3] + "|" + str(row[-1])
        counts[key] = counts.get(key, 0) + 1
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE tensors(ordinal,stay_id,subject_id,role,label,anchor_valid)")
    conn.executemany("INSERT INTO tensors VALUES(?,?,?,?,?,?)", rows)
    refit.bind_fold(conn, frame, {"anchor_counts": counts})
    conn.execute("UPDATE tensors SET anchor_valid=0 WHERE ordinal=1")
    with pytest.raises(RuntimeError, match="CORRECTED_ANCHORS"):
        refit.bind_fold(conn, frame, {"anchor_counts": counts})
    conn.close()


def _refit_report(calibrate, keys: set[tuple[int, int]], preflight: str) -> dict:
    models = (*calibrate.MODELS, "ehr", "alignment")
    return {
        "status": "PASS", "aggregate_only": True, "completed_contexts": len(keys),
        "runner_sha256": calibrate.REFIT_SHA, "preflight_sha256": preflight,
        "frozen_cxr_reused": True, "calibration_or_outer_evaluation": False,
        "historical_holdout_evaluation": False,
        "runs": [{"fold": fold, "seed": seed, "models": {
            name: {"best_epoch": 2, "epochs_completed": 8, "best_sha256": "b" * 64,
                   "contract_sha256": "c" * 64, "history_sha256": "d" * 64}
            for name in models}} for fold, seed in sorted(keys)],
    }


def test_calibration_requires_complete_refit_grid() -> None:
    calibrate = load("targeted_calibrate_test", "calibration/CALIBRATE.py")
    digest = "a" * 64
    pilot = _refit_report(calibrate, {(2, 42)}, digest)
    remaining = _refit_report(calibrate, calibrate.GRID - {(2, 42)}, digest)
    assert set(calibrate.review_runs(pilot, remaining, digest)) == calibrate.GRID
    remaining["runs"].pop()
    with pytest.raises(RuntimeError, match="REFIT_REPORT_GRID"):
        calibrate.review_runs(pilot, remaining, digest)


def _outer_items(evaluate) -> dict:
    items = {}
    for fold, seed in sorted(evaluate.GRID):
        item = {
            "stay_id": np.array([f"{fold}-a", f"{fold}-b"]),
            "subject_id": np.array([f"{fold}-p", f"{fold}-q"]),
            "label": np.array([0, 1]), "anchor_valid": np.array([1, 0]),
        }
        for scale in evaluate.SCALES:
            for model in evaluate.SCORE_MODELS:
                item[f"{scale}__{model}"] = np.array([0.1, 0.7]) + ((seed - 42) * 0.01)
        items[fold, seed] = item
    return items


def test_outer_pooling_preserves_seed_and_patient_isolation() -> None:
    evaluate = load("targeted_evaluate_test", "outer/EVALUATE.py")
    metric = lambda y, p: {"brier": float(np.mean((y - p) ** 2))}
    pooled, population, _, _ = evaluate.pool_scores(_outer_items(evaluate), metric)
    assert pooled["p"].shape == (3, 5, 6)
    assert population == {"stays": 6, "subjects": 6, "deaths": 3, "invalid_anchors": 3}
    bad = _outer_items(evaluate)
    for seed in (42, 43, 44):
        bad[3, seed]["subject_id"] = bad[2, seed]["subject_id"].copy()
    with pytest.raises(RuntimeError, match="POOL_PATIENT_OVERLAP"):
        evaluate.pool_scores(bad, metric)


def test_paired_review_rejects_contrast_mismatch() -> None:
    paired = load("targeted_paired_test", "statistics/PAIRED.py")
    rows = []
    report = {"before_metrics": {}, "after_metrics": {}}
    for model in paired.MODELS:
        report["before_metrics"][model] = {"calibrated": {value: 0.2 for value in paired.KEYS.values()}}
        report["after_metrics"][model] = {"calibrated": {value: 0.2001 for value in paired.KEYS.values()}}
        for metric in paired.KEYS:
            rows.append({"model": model, "metric": metric, "before": 0.2, "after": 0.2001,
                         "difference": 0.0001, "ci95": [-0.02, 0.02], "p": 0.8, "p_holm": 1.0})
    stats = {"support_stays": 2944, "patient_clusters": 2648,
             "bootstrap_replicates": 1999, "rows": rows}
    assert paired.review_rows(stats, report) == []
    stats["rows"][0]["after"] = 0.5
    with pytest.raises(RuntimeError, match="CONTRAST_PARITY"):
        paired.review_rows(stats, report)


def test_substitution_changes_only_image_fields() -> None:
    substitute = load("targeted_substitute_test", "substitution/SUBSTITUTE.py")
    subjects = np.array(["a", "a", "b", "c", "d"])
    ages = np.array([1.0, 1.5, 2.0, 2.5, 9.0])
    valid = np.array([1, 1, 1, 1, 0], dtype=bool)
    recipients = np.arange(4)
    donors = np.array([[2, 3, 0, 1], [3, 2, 1, 0]], dtype=np.int32)
    substitute.check_map({"recipients": recipients, "donors": donors}, subjects, ages, valid,
                         "age_matched", draws=2)
    arrays = {"cxr": np.arange(10).reshape(5, 2), "cxr_prediction_entropy": np.arange(5) / 10,
              "cxr_age": ages, "ehr_at_48": np.arange(5), "ehr_at_cxr": np.arange(5) + 6,
              "ehr_quality": np.ones((5, 3)), "anchor_valid": valid}
    base = {key: value[recipients] for key, value in arrays.items()}
    changed = substitute.replace_image(base, arrays, donors[0])
    for key in base:
        expected = arrays[key][donors[0]] if key in {"cxr", "cxr_prediction_entropy"} else base[key]
        np.testing.assert_array_equal(changed[key], expected)


def test_complexity_source_pins_equal_registry_pins() -> None:
    audit = load("targeted_complexity_test", "complexity/AUDIT.py")
    assert audit.PINS == registry()["architecture_source_pins"]
