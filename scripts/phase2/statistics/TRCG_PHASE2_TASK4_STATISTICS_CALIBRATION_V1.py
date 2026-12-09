#!/usr/bin/env python3
"""TRCG Phase 2 Task 4: NEW retrospective statistics; never reruns sealed P5 release.

Inputs: authenticated P5 frozen outer predictions, 3 folds x 3 training seeds x 6 models.
Outputs: new aggregate-only v1 JSON. Requires operator permission for secondary analysis.

Statistical design (fixed in THIS source before data examination):
  * Family: 6 historical pairwise comparisons x 4 calibrated metrics = 24 tests.
  * Two-sided fold-stratified paired subject-cluster centered-bootstrap
    metric-difference tests, 1999 resamples. Approximate tests of equality
    of each metric (not exact finite-sample null tests). Exploratory post-hoc.
  * Holm step-down adjustment, all 24 tests treated as one family.
  * Calibration-in-the-large (intercept with slope fixed at 1) and weak
    calibration intercept/slope (joint unpenalized logistic regression of
    outcome on logit(frozen probability)) are diagnostics ONLY.
    Predictive probabilities are NEVER refitted/modified. Clip logit at 1e-6.
  * Pooled calibration 95% percentile intervals from 499 independent
    within-fold patient-cluster bootstrap draws; exploratory unadjusted intervals.
  * Calibrated primary display, raw diagnostic secondary display.
  * Per-fold/seed and pooled summaries descriptive, not independent replications.

No output arrays, patient identifiers, training, inference, model selection, or
calibration refitting for prediction. No protected artifact writes.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np

FROZEN = {
    "p5/protocol/p5-clean-v6-training-path-fixed.APPROVED.json": "ed93c7ae86208f8781da3019e44037b2c5a751f30dafba6dfd17b2eb489d90cc",
    "p5/protocol/examined_folds.v2.REVIEWED.json": "74bec9eedf2ac1b6acf255cfd784be782bf8592436454348212248c19be7fc62",
    "p5/generated/p5-clean-v4-pretraining-verified/sealed_evaluation/evaluation.complete.json": "1e8d08d6305557d507e82508e4c9b5472c5e85aa59dc2b9a481cd1293397c045",
    "professor_tasks/generated/task3_evaluation_release/evaluation.claim.json": "610d3c6f5b7e485a47a248fe9974ba27d7135f2dc180e9dd36ff5f801d0bcc5d",
    "professor_tasks/generated/task3_recovery_release/recovery.claim.json": "46aa26969ba3ac1a2342b56217d2a5ef03cd49844bf779e22576fb5011550660",
    "professor_tasks/generated/task3_recovery_release/release.complete/aggregate.json": "0ac8ef1335fda51bce7907711b89cfaf46e08db459581f1e6c09813805ef0e3a",
    "professor_tasks/remaining_tasks_2026/task4_case_strata.py": "8d88b79ae338522dc3ea0a3d0d0e4c2a053436b2cb448e39608eae7eb0528796",
}
PROTOCOL_SEAL = "be9ce9199f13e79e75de5f38059ffd482f8205c41eb499b8c8b14d5646657e69"
FOLDS = (2, 3, 4)
SEEDS = (42, 43, 44)
MODELS = ("ehr", "frozen_mlp", "safe_trcg", "p4_null_w", "p4_a_w", "p5_null_u")
COMPARISONS = (
    ("safe_trcg", "ehr"),
    ("safe_trcg", "frozen_mlp"),
    ("safe_trcg", "p4_a_w"),
    ("safe_trcg", "p4_null_w"),
    ("p4_a_w", "p4_null_w"),
    ("p5_null_u", "p4_null_w"),
)
METRICS = ("auroc", "auprc", "brier", "log_loss")
SCALES = ("calibrated", "raw")
TEST_BOOTSTRAP_REPS = 1999
TEST_BOOTSTRAP_SEED = 20261204
CAL_BOOTSTRAP = 499
CAL_BOOTSTRAP_SEED = 20261205
OUTDIR = Path("professor_tasks/new_research_phase_2026/generated/task4_paired_statistics_calibration_v1")
OUTFILE = "task4_statistics_calibration_aggregate_v1.json"


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verify_protected(repo: Path) -> None:
    for rel, expected in FROZEN.items():
        p = repo / rel
        if not p.is_file() or p.is_symlink() or sha_file(p) != expected:
            raise PermissionError(f"Protected source or seal mismatched: {rel}")


def protocol_config() -> dict[str, Any]:
    return {
        "version": "TRCG_PHASE2_TASK4_FROZEN_STATISTICS_V1",
        "classification": "exploratory_posthoc_previously_examined_P5_outer_cohort",
        "folds": list(FOLDS), "seeds": list(SEEDS), "models": list(MODELS),
        "calibrated_family_pairs": [list(x) for x in COMPARISONS],
        "calibrated_family_metrics": list(METRICS), "family_size": 24,
        "null": "population_metric_difference_zero_for_each_model_pair",
        "test": "two_sided_fold_stratified_paired_subject_cluster_centered_bootstrap_approximation",
        "bootstrap_replicates": TEST_BOOTSTRAP_REPS, "bootstrap_seed": TEST_BOOTSTRAP_SEED,
        "p_value": "(1 + count(abs(bootstrap_difference - observed_difference) >= abs(observed_difference))) / (B+1)",
        "multiplicity": "Holm_stepdown_one_family_of_24_calibrated_hypotheses",
        "primary_scale": "calibrated", "raw_scale": "descriptive_only_no_null_tests",
        "calibration": "evaluation_diagnostic_unpenalized_logistic_y_on_logit_frozen_p_with_intercept_and_separate_CITL_slope_fixed_1",
        "calibration_clip": 1e-6,
        "calibration_bootstrap": "fold_stratified_subject_cluster_percentile_unadjusted_95pct",
        "calibration_bootstrap_replicates": CAL_BOOTSTRAP,
        "calibration_bootstrap_seed": CAL_BOOTSTRAP_SEED,
        "no_new_model_fit": True,
        "no_prediction_calibration_fit": True,
        "outer_test_previously_inspected": True,
        "output": "aggregate_only_no_identifiers_or_patient_predictions",
    }


def configuration_sha() -> str:
    return hashlib.sha256(json.dumps(protocol_config(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def official_preflight(repo: Path, p1r: Path):
    from p5.phase2b_protocol import load_phase2b_protocol, require_phase2b_authorization
    from p5.ledger import load_examined_fold_ledger
    from p5.production_context import preflight_corrected_source
    from p5.hashing import verify_record_seal

    manifest = load_phase2b_protocol(repo / "p5/protocol/p5-clean-v6-training-path-fixed.APPROVED.json")
    ledger, ledger_sha = load_examined_fold_ledger(repo / "p5/protocol/examined_folds.v2.REVIEWED.json")
    if ledger_sha != FROZEN["p5/protocol/examined_folds.v2.REVIEWED.json"]:
        raise PermissionError("P5 examined-fold ledger hash mismatch")
    if tuple(manifest["models"]) != MODELS or manifest["seal_sha256"] != PROTOCOL_SEAL:
        raise ValueError("Unexpected P5 configuration or model schedule")
    marker, csv = p1r / "p1r_run.json", p1r / "cache/trcg_manifest.csv"
    for path in (marker, csv):
        if not path.is_file() or path.is_symlink():
            raise FileNotFoundError("Authenticated P1R manifest or marker missing")
    if sha_file(marker) != manifest["source_binding"]["corrected_p1r_run_marker_sha256"]:
        raise PermissionError("P1R run marker hash mismatch")
    if sha_file(csv) != manifest["source_binding"]["corrected_training_manifest_sha256"]:
        raise PermissionError("P1R corrected manifest hash mismatch")
    preflight = preflight_corrected_source(p1r)
    if (preflight.source_manifest_sha256 != manifest["source_binding"]["corrected_training_manifest_sha256"] or
            preflight.p1r_marker_sha256 != manifest["source_binding"]["corrected_p1r_run_marker_sha256"]):
        raise PermissionError("P5 preflight source binding mismatch")
    require_phase2b_authorization(manifest, ledger, ledger_sha,
        source_binding=preflight.protocol_source_binding())
    sealed = json.loads((repo / "p5/generated/p5-clean-v4-pretraining-verified/sealed_evaluation/evaluation.complete.json").read_text(encoding="utf-8"))
    verify_record_seal(sealed, label="completed P5 evaluation")
    if sealed.get("status") != "complete" or any(
        sealed.get("population", {}).get(k) != v
        for k, v in (("stays", 2944), ("subjects", 2648), ("events", 442))
    ):
        raise ValueError("P5 sealed cohort population unexpected")
    return manifest, ledger, ledger_sha, preflight, sealed


def load_all_frozen_runs(manifest, ledger, ledger_sha, preflight):
    from p5.production_runtime import build_authorized_runtime, require_context
    from p5.production_artifacts import CompletionContract, load_prediction_artifact
    from p5.evaluation import validate_prediction_run

    plan = SimpleNamespace(folds=FOLDS, seeds=SEEDS, models=MODELS,
        configuration_sha256=manifest["hashes"]["configuration_sha256"],
        protocol_seal_sha256=manifest["seal_sha256"], split_hashes={})
    split_hashes = {}
    runs = []
    for fold in FOLDS:
        for seed in SEEDS:
            rt = build_authorized_runtime(manifest, ledger, ledger_sha,
                preflight=preflight, outer_fold=fold, seed=seed)
            ctx = require_context(rt)
            if fold in split_hashes and split_hashes[fold] != str(ctx.split_fingerprint):
                raise ValueError("Outer-fold fingerprint differs across training seeds")
            split_hashes[fold] = str(ctx.split_fingerprint)
            plan.split_hashes[fold] = str(ctx.split_fingerprint)
            for model in MODELS:
                folder = rt.run_root / "models" / model / "predictions"
                contract = CompletionContract(
                    protocol_seal_sha256=manifest["seal_sha256"], ledger_sha256=ledger_sha,
                    split_fingerprint=ctx.split_fingerprint,
                    configuration_sha256=manifest["hashes"]["configuration_sha256"],
                    source_manifest_sha256=preflight.source_manifest_sha256,
                    ordered_source_rows_sha256=preflight.ordered_source_rows_sha256,
                    outer_assignment_sha256=preflight.outer_assignment_sha256,
                    outer_fold=fold, seed=seed, stage="outer_predictions",
                    role="outer_evaluation", model=model,
                )
                run = load_prediction_artifact(folder / "outer_evaluation.npz",
                    folder / "outer_evaluation.complete.json", expected_contract=contract)
                validate_prediction_run(run, plan)
                runs.append(run)
    if len(runs) != 54:
        raise ValueError("Incomplete expected 54 P5 frozen prediction runs")
    return runs


def aligned_runs(runs):
    """Return private patient-aligned arrays, key=(fold,stay); seed-averaged probabilities."""
    grouped = defaultdict(dict)
    for run in runs:
        seed, fold, model = int(run.seed), int(run.fold), str(run.model)
        if seed not in SEEDS or fold not in FOLDS or model not in MODELS:
            raise ValueError("Unexpected P5 prediction run identity")
        stays = np.asarray(run.stays).astype(str)
        subjects = np.asarray(run.subjects).astype(str)
        y = np.asarray(run.labels, dtype=int)
        raw = np.asarray(run.raw_probabilities, dtype=float)
        cal = np.asarray(run.calibrated_probabilities, dtype=float)
        if not len(stays) or any(len(v) != len(stays) for v in (subjects, y, raw, cal)):
            raise ValueError("Prediction arrays misaligned")
        for stay, subject, label, r, c in zip(stays, subjects, y, raw, cal, strict=True):
            if label not in (0, 1) or not np.isfinite([r, c]).all() or min(r, c) < 0 or max(r, c) > 1:
                raise ValueError("Invalid label or probability")
            key = (fold, str(stay))
            location = (model, seed)
            if location in grouped[key]:
                raise ValueError("Duplicate model-seed for same outer stay")
            grouped[key][location] = (str(subject), int(label), float(r), float(c))
    if len(grouped) != 2944:
        raise ValueError("Outer stay total differs from original P5 released population")
    subject_fold = {}
    items = []
    probabilities = {scale: {model: [] for model in MODELS} for scale in SCALES}
    for key, seed_map in sorted(grouped.items()):
        if set(seed_map) != {(model, seed) for model in MODELS for seed in SEEDS}:
            raise ValueError("Incomplete P5 per-stay 6-model/3-seed schedule")
        identity = {(subject, label) for subject, label, _, _ in seed_map.values()}
        if len(identity) != 1:
            raise ValueError("Different patient/labels across models or seeds")
        subject, label = next(iter(identity))
        fold, stay = key
        if subject in subject_fold and subject_fold[subject] != fold:
            raise ValueError("Patient occurs in two outer folds")
        subject_fold[subject] = fold
        items.append((fold, stay, subject, label))
        for model in MODELS:
            probabilities["raw"][model].append(float(np.mean([seed_map[(model, s)][2] for s in SEEDS])))
            probabilities["calibrated"][model].append(float(np.mean([seed_map[(model, s)][3] for s in SEEDS])))
    folds = np.array([r[0] for r in items], dtype=int)
    stays = np.array([r[1] for r in items], dtype=str)
    subjects = np.array([r[2] for r in items], dtype=str)
    labels = np.array([r[3] for r in items], dtype=int)
    if len(set(stays.tolist())) != len(stays):
        raise ValueError("Same ICU stay in two outer folds")
    if len(set(subjects.tolist())) != 2648 or int(labels.sum()) != 442:
        raise ValueError("P5 subject/event totals unexpected")
    pred = {scale: {model: np.array(v, dtype=float) for model, v in data.items()}
            for scale, data in probabilities.items()}
    return {"folds": folds, "stays": stays, "subjects": subjects,
            "labels": labels, "pred": pred}


def metric_values(y, p):
    from p4.evaluation_statistics import metric_values as old_metric_values
    m = old_metric_values(np.asarray(y, dtype=np.int64), np.asarray(p, dtype=np.float64))
    return {key: float(m[key]) for key in METRICS}


def validate_sealed(sealed, aligned):
    y = aligned["labels"]
    for scale in SCALES:
        for model in MODELS:
            got = metric_values(y, aligned["pred"][scale][model])
            expected = sealed["pooled"][model][scale]
            for metric in METRICS:
                if not np.isclose(got[metric], float(expected[metric]), rtol=1e-7, atol=3e-8):
                    raise ValueError(f"P5 original metric mismatch: {model}/{scale}/{metric}")
    return True


def calibration_diagnostic(y, p):
    """Intercept and slope from unpenalized logistic fit, NOT probability calibration."""
    from scipy.optimize import minimize, brentq
    from scipy.special import expit

    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    if len(y) != len(p) or np.unique(y).size != 2 or not np.isfinite(p).all():
        raise ValueError("Calibration diagnostic inputs invalid")
    if np.any((p < 0) | (p > 1)):
        raise ValueError("Predicted probability outside [0,1]")
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    x = np.log(pc) - np.log1p(-pc)
    # Optimize logistic loss as a mean, with explicit analytic gradient.
    def obj(beta):
        z = beta[0] + beta[1] * x
        difference = expit(z) - y
        loss = float(np.mean(np.logaddexp(0, z) - y * z))
        gradient = np.array([np.mean(difference), np.mean(difference * x)], dtype=float)
        return loss, gradient
    # Calibration-in-the-large: slope constrained to 1, separate from the
    # jointly estimated weak-calibration intercept.
    base_rate = float(np.mean(y))
    citl = float(brentq(lambda a: float(np.mean(expit(a + x))) - base_rate,
                       -40.0, 40.0, xtol=1e-11))
    init = np.array([0.0, 1.0], dtype=float)
    result = minimize(obj, init, jac=True, method="BFGS",
        options={"gtol": 1e-7, "maxiter": 400})
    loss, grad = obj(result.x)
    # Convergence judged from analytic gradient; BFGS may emit a precision-loss warning
    # after reaching a valid stationary point.
    if (not np.all(np.isfinite(result.x)) or not np.isfinite(loss) or
            float(np.max(np.abs(grad))) > 2e-5):
        raise ArithmeticError("Unpenalized calibration diagnostic did not converge")
    return {"intercept": float(result.x[0]), "slope": float(result.x[1]),
            "intercept_in_the_large_slope_fixed_1": citl,
            "logit_clip_eps": 1e-6}


def grouped_subjects(folds, subjects):
    folds = np.asarray(folds)
    subjects = np.asarray(subjects).astype(str)
    if len(subjects) == 0 or len(subjects) != len(folds):
        raise ValueError("Invalid fold/subject population")
    fold_of_subject = {}
    by_group = defaultdict(list)
    for i, (fold, subj) in enumerate(zip(folds, subjects, strict=True)):
        if not subj.strip():
            raise ValueError("Empty patient identifier")
        fold_s = int(fold)
        if subj in fold_of_subject and fold_of_subject[subj] != fold_s:
            raise ValueError("Subject crosses outer folds")
        fold_of_subject[subj] = fold_s
        by_group[(fold_s, subj)].append(i)
    return by_group


def calibration_bootstrap(aligned, model, scale="calibrated", replicates=CAL_BOOTSTRAP,
                          seed=CAL_BOOTSTRAP_SEED):
    grouped = grouped_subjects(aligned["folds"], aligned["subjects"])
    per_fold = {}
    for (fold, _subject), rows in sorted(grouped.items()):
        per_fold.setdefault(fold, []).append(np.array(rows, dtype=int))
    rng = np.random.default_rng(seed)
    y = aligned["labels"]
    p = aligned["pred"][scale][model]
    intercepts, slopes, citls, skipped = [], [], [], 0
    for _ in range(replicates):
        sample = []
        for fold, clusters in sorted(per_fold.items()):
            choices = rng.integers(0, len(clusters), len(clusters))
            sample.extend(clusters[int(k)] for k in choices)
        idx = np.concatenate(sample)
        if len(np.unique(y[idx])) < 2:
            skipped += 1
            continue
        try:
            res = calibration_diagnostic(y[idx], p[idx])
        except (ValueError, ArithmeticError):
            skipped += 1
            continue
        intercepts.append(res["intercept"])
        slopes.append(res["slope"])
        citls.append(res["intercept_in_the_large_slope_fixed_1"])
    valid = len(slopes)
    if valid < int(replicates * .95):
        raise ArithmeticError("Too many failed calibration cluster-bootstrap replicates")
    return {"intercept_ci_95pct": [float(x) for x in np.quantile(intercepts, [.025, .975])],
            "slope_ci_95pct": [float(x) for x in np.quantile(slopes, [.025, .975])],
            "citl_intercept_ci_95pct": [float(x) for x in np.quantile(citls, [.025, .975])],
            "valid_replicates": valid, "skipped_replicates": skipped,
            "interval_type": "exploratory_unadjusted_percentile_subject_cluster"}


def holm_adjust(pvalues):
    """Holm step-down adjusted p-values (valid under arbitrary dependence)."""
    p = np.asarray(pvalues, dtype=float)
    if p.ndim != 1 or not len(p) or not np.all(np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid p-value family")
    order = np.argsort(p, kind="stable")
    m = len(p)
    adjusted = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, float(p[idx]) * (m-rank)))
        adjusted[idx] = running
    return adjusted


def centered_bootstrap_family(aligned, n=TEST_BOOTSTRAP_REPS, seed=TEST_BOOTSTRAP_SEED):
    """Cluster-resampled approximate tests for H0: each population metric delta = 0.

    For each replicate, use exactly the same resampled patient clusters for
    every model; subtract the observed difference to approximate the null
    sampling distribution. This is first-order bootstrap inference, not an
    exact randomization or an exchangeability test. Fold shares are preserved.
    """
    y = np.asarray(aligned["labels"], dtype=int)
    preds = aligned["pred"]["calibrated"]
    if n < 1 or np.unique(y).size != 2:
        raise ValueError("Invalid bootstrap count or outcome classes")
    if set(preds) != set(MODELS):
        raise ValueError("Missing a calibrated P5 model")
    for model, values in preds.items():
        if (len(values) != len(y) or not np.isfinite(values).all() or
                np.any((values < 0) | (values > 1))):
            raise ValueError("Invalid P5 model probability series: " + model)
    groups = grouped_subjects(aligned["folds"], aligned["subjects"])
    by_fold = defaultdict(list)
    for (fold, subj), idx in sorted(groups.items()):
        by_fold[fold].append(np.asarray(idx, dtype=int))
    rng = np.random.default_rng(int(seed))
    original_metrics = {m: metric_values(y, preds[m]) for m in MODELS}
    keys = [(a,b,k) for a,b in COMPARISONS for k in METRICS]
    observed = {key: original_metrics[key[0]][key[2]] - original_metrics[key[1]][key[2]]
                for key in keys}
    draws = {key: [] for key in keys}
    invalid = 0
    for _ in range(n):
        chosen = []
        for fold, clusters in sorted(by_fold.items()):
            sel = rng.integers(0,len(clusters),size=len(clusters))
            chosen.extend(clusters[int(j)] for j in sel)
        idx = np.concatenate(chosen)
        yb = y[idx]
        if len(np.unique(yb)) != 2:
            invalid += 1
            continue
        scores = {model: metric_values(yb, preds[model][idx]) for model in MODELS}
        for key in keys:
            a,b,k = key
            draws[key].append(float(scores[a][k] - scores[b][k]))
    valid = n-invalid
    if valid < int(n*.95) or not valid:
        raise ArithmeticError("Too many single-class patient-cluster bootstrap replicates")
    out = []
    for a,b,k in keys:
        key = (a,b,k)
        values = np.asarray(draws[key], dtype=float)
        delta = float(observed[key])
        centered = values - delta
        exceed = int(np.count_nonzero(np.abs(centered) >= abs(delta)-1e-12))
        # The add-one estimate is a conservative floor at finite Monte Carlo B.
        pval = float((exceed + 1)/(valid + 1))
        q = np.quantile(values,[.025,.975])
        out.append({"model_a": a, "model_b": b, "metric": k,
                    "observed_model_a_minus_b": delta,
                    "paired_cluster_bootstrap_ci_lower": float(q[0]),
                    "paired_cluster_bootstrap_ci_upper": float(q[1]),
                    "centered_bootstrap_p_two_sided_approximate": pval,
                    "centered_exceedance_draws": exceed,
                    "valid_replicates": int(valid),
                    "invalid_single_class_replicates": int(invalid)})
    return out


def _summary(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return None
    return {"count": int(len(values)), "mean": float(np.mean(values)),
            "sd_sample": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "min": float(np.min(values)), "max": float(np.max(values))}


def summaries(runs, aligned):
    by_run = {(int(r.fold), int(r.seed), str(r.model)): r for r in runs}
    per_fold_seed, per_fold_averaged, per_seed_pooled, pooled = [], [], [], []
    fold_vals = defaultdict(list)
    seed_vals = defaultdict(list)
    def record(fold, seed, model, scale, labels, probs, subjects):
        y = np.asarray(labels, dtype=int)
        p = np.asarray(probs, dtype=float)
        return {"fold": fold, "seed": seed, "model": model, "scale": scale,
                "stays": int(len(y)), "subjects": int(len(set(np.asarray(subjects).astype(str)))),
                "events": int(y.sum()), "metrics": metric_values(y, p)}
    for fold in FOLDS:
        for seed in SEEDS:
            for model in MODELS:
                r = by_run[(fold, seed, model)]
                for scale in SCALES:
                    per_fold_seed.append(record(fold, seed, model, scale, r.labels,
                        getattr(r, f"{scale}_probabilities"), r.subjects))
        indices = aligned["folds"] == fold
        for model in MODELS:
            for scale in SCALES:
                rec = record(fold, None, model, scale, aligned["labels"][indices],
                             aligned["pred"][scale][model][indices], aligned["subjects"][indices])
                per_fold_averaged.append(rec)
                for metric in METRICS:
                    fold_vals[(model, scale, metric)].append(rec["metrics"][metric])
    # Per-seed pooled outer stay metrics, sorted by (fold,stay), model alignment guaranteed.
    for seed in SEEDS:
        for model in MODELS:
            for scale in SCALES:
                stay_map = {}
                for fold in FOLDS:
                    r = by_run[(fold, seed, model)]
                    for stay, sub, y, p in zip(
                        np.asarray(r.stays).astype(str), np.asarray(r.subjects).astype(str),
                        np.asarray(r.labels, dtype=int),
                        np.asarray(getattr(r, f"{scale}_probabilities"), dtype=float), strict=True):
                        key = (fold, str(stay))
                        if key in stay_map:
                            raise ValueError("Duplicate per-seed pooled stay")
                        stay_map[key] = (str(sub), int(y), float(p))
                keys = sorted(stay_map)
                expected_keys = list(zip(aligned["folds"].tolist(), aligned["stays"].tolist(), strict=True))
                if keys != expected_keys:
                    raise ValueError("Seed-wise pooled stay/outer alignment differs")
                records = [stay_map[k] for k in keys]
                if any((records[j][0], records[j][1]) != (aligned["subjects"][j], aligned["labels"][j])
                       for j in range(len(keys))):
                    raise ValueError("Per-seed patient/label alignment invalid")
                rec = record(None, seed, model, scale, aligned["labels"],
                             np.array([r[2] for r in records], dtype=float), aligned["subjects"])
                per_seed_pooled.append(rec)
                for metric in METRICS:
                    seed_vals[(model, scale, metric)].append(rec["metrics"][metric])
    for scale in SCALES:
        for model in MODELS:
            pooled.append(record(None, None, model, scale, aligned["labels"],
                aligned["pred"][scale][model], aligned["subjects"]))
    return {"per_fold_seed": per_fold_seed, "per_fold_seed_averaged": per_fold_averaged,
            "per_seed_pooled": per_seed_pooled, "pooled_seed_averaged": pooled,
            "fold_variability": [{"model":m,"scale":s,"metric":k,**_summary(fold_vals[(m,s,k)])}
                for m in MODELS for s in SCALES for k in METRICS],
            "seed_variability": [{"model":m,"scale":s,"metric":k,**_summary(seed_vals[(m,s,k)])}
                for m in MODELS for s in SCALES for k in METRICS]}


def calculate(aligned, runs, sealed):
    validate_sealed(sealed, aligned)
    print("TASK4_SEALED_P5_SIX_MODEL_METRICS: MATCH", flush=True)
    all_summaries = summaries(runs, aligned)
    print("TASK4_DESCRIPTIVE_FOLD_SEED_METRICS: COMPLETE", flush=True)
    cal = {}
    y = aligned["labels"]
    for scale in SCALES:
        cal[scale] = {}
        for model in MODELS:
            p = aligned["pred"][scale][model]
            diagnostic = calibration_diagnostic(y, p)
            if scale == "calibrated":
                diagnostic.update(calibration_bootstrap(aligned, model))
            cal[scale][model] = diagnostic
    print("TASK4_CALIBRATION_SLOPES_AND_INTERCEPTS: COMPLETE", flush=True)
    family = centered_bootstrap_family(aligned)
    print("TASK4_PAIRED_PATIENT_CLUSTER_CENTERED_BOOTSTRAP: COMPLETE", flush=True)
    if len(family) != 24:
        raise ValueError("Unexpected multiple-comparisons family")
    adjusted = holm_adjust([f["centered_bootstrap_p_two_sided_approximate"] for f in family])
    for f, val in zip(family, adjusted, strict=True):
        f["holm_adjusted_p"] = float(val)
        f["holm_significant_at_0_05"] = bool(val <= .05)
    print("TASK4_HOLM_CORRECTION_24_EXPLORATORY_TESTS: COMPLETE", flush=True)
    return all_summaries, cal, family


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--artifact-root", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--execute", action="store_true")
    parser.add_argument("--approve", action="store_true",
                        help="Researcher authorizes this separate secondary analysis under applicable permissions")
    args = parser.parse_args()
    repo = Path(args.repo).expanduser().resolve(strict=True)
    p1r = Path(args.artifact_root).expanduser().resolve(strict=True)
    if not repo.is_dir() or not p1r.is_dir() or not p1r.is_relative_to(repo):
        raise ValueError("Expected existing P1R artifact root inside repository")
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    outfile = repo / OUTDIR / OUTFILE
    if outfile.exists() or outfile.is_symlink():
        raise FileExistsError("Task 4 v1 aggregate already exists; no rerun or overwrite")
    verify_protected(repo)
    manifest, ledger, ledger_sha, preflight, sealed = official_preflight(repo, p1r)
    print("TASK4_SOURCE_AND_P5_PROVENANCE: PASS", flush=True)
    print("TASK4_FROZEN_ANALYSIS_PROTOCOL_SHA256: " + configuration_sha(), flush=True)
    print("TASK4_FROZEN_ANALYSIS_SCRIPT_SHA256: " + sha_file(Path(__file__).resolve()), flush=True)
    if args.preflight:
        print("TASK4_METADATA_PREFLIGHT_ONLY: PASS", flush=True)
        print("NO_PATIENT_PREDICTIONS_LOADED_OR_NEW_OUTPUTS", flush=True)
        return
    if not args.approve:
        raise PermissionError("Separate secondary Task 4 analysis requires explicit researcher confirmation")
    runs = load_all_frozen_runs(manifest, ledger, ledger_sha, preflight)
    private = aligned_runs(runs)
    all_summaries, cal, family = calculate(private, runs, sealed)
    report = {
        "artifact_type": "TRCG_PHASE2_TASK4_STATISTICS_CALIBRATION_AGGREGATE_V1",
        "status": "complete", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "classification": "retrospective_exploratory_on_previously_examined_internal_P5_outer_predictions",
        "protocol": protocol_config(), "protocol_sha256": configuration_sha(),
        "source_sha256": sha_file(Path(__file__).resolve()),
        "frozen_p5_sealed_evaluation_sha256": FROZEN[
            "p5/generated/p5-clean-v4-pretraining-verified/sealed_evaluation/evaluation.complete.json"],
        "population": {"stays": int(len(private["labels"])),
                       "subjects": int(len(set(private["subjects"].tolist()))),
                       "events": int(private["labels"].sum())},
        "metrics": all_summaries,
        "calibration_diagnostics": cal,
        "exploratory_holm_family_calibrated": family,
        "hypothesis_interpretation": (
            "Fold-stratified paired patient-cluster centered-bootstrap inference tests the "
            "approximate null of zero population metric difference. Results rely on "
            "asymptotic bootstrap approximation and may be less reliable for nonsmooth AUPRC. "
            "Holm adjusts the 24 exploratory tests, not prior posthoc model selection."),
        "statistical_cautions": [
            "P5 outer folds have been previously inspected; all Task4 significance claims remain exploratory.",
            "Folds and training seeds are dependent replications, not independent cohorts.",
            "Bootstrap calibration CIs are unadjusted descriptive uncertainty, not multiplicity-corrected.",
            "Calibration intercept, slope and fixed-slope CITL are diagnostic fits on existing evaluation outcomes, not new deployed calibrators.",
            "No significant difference does not establish equivalence.",
            "The raw probability scale is descriptive and has no additional hypothesis testing.",
            "Centered-bootstrap p-values are approximate, not exact finite-sample tests; AUPRC may need independent robustness review.",
            "Existing historical pairwise bootstrap percentile intervals are separate preserved analyses.",
            "Historical validation and test partitions are not part of the present P5 outer evaluation."
        ],
        "privacy": {"patient_identifiers_published": False,
                    "row_level_probabilities_or_labels_published": False,
                    "all_outputs_aggregate_only": True},
        "training_or_model_inference": False,
        "sealed_original_evaluation_rerun": False,
        "protected_artifacts_modified": False,
    }
    blob = (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    if len(blob) > 1_200_000:
        raise ValueError("Aggregate unexpectedly large; publication safety inspection needed")
    verify_protected(repo)
    if outfile.exists() or outfile.is_symlink():
        raise FileExistsError("Task 4 aggregate appeared during calculation; no overwrite")
    if outfile.parent.exists() and outfile.parent.is_symlink():
        raise PermissionError("Refusing symlink output directory")
    outfile.parent.mkdir(parents=True, exist_ok=True)
    with outfile.open("xb") as fh:
        fh.write(blob)
        fh.flush()
        os.fsync(fh.fileno())
    verify_protected(repo)
    print("TASK4_STATISTICS_CALIBRATION: COMPLETE", flush=True)
    print("AGGREGATE_FILE: " + str(outfile), flush=True)
    print("AGGREGATE_SHA256: " + sha_file(outfile), flush=True)
    print("NO_PATIENT_IDENTIFIERS_OR_PREDICTIONS_EXPORTED", flush=True)
    print("NO_TRAINING_OR_INFERENCE_OR_SEALED_EVALUATION_RERUN", flush=True)
    print("DO_NOT_RERUN_IF_OUTPUT_EXISTS", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("TASK4_STOPPED: " + type(exc).__name__ + ": " + str(exc), file=sys.stderr, flush=True)
        sys.exit(1)
