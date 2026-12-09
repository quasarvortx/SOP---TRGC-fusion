"""Completeness-first one-time P5 Phase 2B sealed evaluation."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from p4.evaluation_statistics import align_predictions, metric_values
from p5.evaluation import EvaluationPlan, PredictionRun, _paired_subject_bootstrap, validate_prediction_run
from p5.hashing import canonical_hash, seal_record
from p5.production_artifacts import CompletionContract, load_prediction_artifact
from p5.production_context import ProductionPreflight, production_run_root
from p5.production_execution import _completion_contract
from p5.production_runtime import build_authorized_runtime, require_context
from p5.splitting import GENERATED_ROOT


PRIMARY_MODELS = ("ehr", "frozen_mlp", "safe_trcg", "p4_null_w", "p4_a_w", "p5_null_u")


def declared_schedule(manifest: Mapping[str, Any]) -> tuple[tuple[int, int, str], ...]:
    folds = tuple(int(value) for value in manifest["experiment"]["candidate_outer_folds"])
    seeds = tuple(int(value) for value in manifest["experiment"]["seeds"])
    models = tuple(str(value) for value in manifest["models"])
    if models != PRIMARY_MODELS:
        raise ValueError("P5 Phase 2B primary-model schedule changed")
    return tuple((fold, seed, model) for fold in folds for seed in seeds for model in models)


def _atomic_json(payload: Mapping[str, Any], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(json.dumps(dict(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, destination)


def _evaluation_plan(manifest: Mapping[str, Any], split_hashes: Mapping[int, str], output: Path) -> EvaluationPlan:
    plain = {
        "evaluation_version": "p5-sealed-evaluation-v1",
        "folds": [int(value) for value in manifest["experiment"]["candidate_outer_folds"]],
        "seeds": [int(value) for value in manifest["experiment"]["seeds"]],
        "models": list(manifest["models"]),
        "split_hashes": {str(int(key)): str(value) for key, value in sorted(split_hashes.items())},
        "configuration_sha256": manifest["hashes"]["configuration_sha256"],
        "protocol_seal_sha256": manifest["seal_sha256"],
        "bootstrap_replicates": int(manifest["evaluation"]["bootstrap"]["replicates"]),
        "bootstrap_seed": int(manifest["evaluation"]["bootstrap"]["seed"]),
        "approval_status": "APPROVED", "synthetic_test_only": False,
    }
    plan = EvaluationPlan(
        tuple(plain["folds"]), tuple(plain["seeds"]), tuple(plain["models"]),
        {int(k): v for k, v in plain["split_hashes"].items()},
        plain["configuration_sha256"], plain["protocol_seal_sha256"],
        plain["bootstrap_replicates"], plain["bootstrap_seed"], output,
        "APPROVED", False, canonical_hash(plain),
    )
    plan.validate()
    return plan


def load_complete_schedule(
    manifest: Mapping[str, Any], ledger: Mapping[str, Any], ledger_sha256: str,
    *, preflight: ProductionPreflight,
) -> tuple[EvaluationPlan, list[PredictionRun]]:
    """Check every path before loading any patient-bearing prediction values."""
    locations: list[tuple[Path, Path, CompletionContract]] = []
    split_hashes: dict[int, str] = {}
    for fold, seed, model in declared_schedule(manifest):
        runtime = build_authorized_runtime(
            manifest, ledger, ledger_sha256, preflight=preflight, outer_fold=fold, seed=seed,
        )
        context = require_context(runtime)
        if fold in split_hashes and split_hashes[fold] != context.split_fingerprint:
            raise ValueError("P5 split fingerprint differs across predeclared seeds")
        split_hashes[fold] = context.split_fingerprint
        root = production_run_root(outer_fold=fold, seed=seed) / "models" / model / "predictions"
        prediction, marker = root / "outer_evaluation.npz", root / "outer_evaluation.complete.json"
        if not prediction.is_file() or not marker.is_file():
            raise FileNotFoundError("P5 evaluation schedule is incomplete; outcomes remain embargoed")
        locations.append((prediction, marker, _completion_contract(
            runtime, context, stage="outer_predictions", role="outer_evaluation", model=model,
        )))
    output = GENERATED_ROOT / "p5-clean-v4-pretraining-verified" / "sealed_evaluation"
    plan = _evaluation_plan(manifest, split_hashes, output)
    runs = [load_prediction_artifact(path, marker, expected_contract=contract)
            for path, marker, contract in locations]
    for run in runs:
        validate_prediction_run(run, plan)
    return plan, runs


def evaluate_once(
    manifest: Mapping[str, Any], ledger: Mapping[str, Any], ledger_sha256: str,
    *, preflight: ProductionPreflight,
) -> dict[str, Any]:
    """Release aggregate outcomes only after complete-schedule verification."""
    plan, runs = load_complete_schedule(manifest, ledger, ledger_sha256, preflight=preflight)
    if plan.output_root.exists():
        raise FileExistsError("P5 one-time evaluation already started or completed")
    expected = {(fold, seed, model) for fold in plan.folds for seed in plan.seeds for model in plan.models}
    indexed = {(run.fold, run.seed, run.model): run for run in runs}
    if set(indexed) != expected or len(indexed) != len(runs):
        raise ValueError("P5 one-time evaluation schedule is incomplete or duplicated")
    plan.output_root.mkdir(parents=True, exist_ok=False)
    _atomic_json(seal_record({
        "status": "started", "plan_seal_sha256": plan.seal_sha256, "outcomes_released": False,
    }), plan.output_root / "evaluation.started.json")

    pooled_subjects, pooled_labels = [], []
    pooled_raw = {model: [] for model in plan.models}
    pooled_cal = {model: [] for model in plan.models}
    seen_subjects: set[str] = set()
    per_fold: dict[str, Any] = {}
    for fold in plan.folds:
        reference = indexed[(fold, plan.seeds[0], plan.models[0])]
        order = np.argsort(reference.stays.astype(str), kind="stable")
        stays, subjects, labels = reference.stays[order], reference.subjects[order], reference.labels[order]
        current = set(subjects.astype(str))
        if seen_subjects & current:
            raise ValueError("P5 pooled outer-fold subjects overlap")
        seen_subjects.update(current)
        fold_raw, fold_cal = {}, {}
        for model in plan.models:
            raw_parts, cal_parts = [], []
            for seed in plan.seeds:
                run = indexed[(fold, seed, model)]
                raw_parts.append(align_predictions(
                    stays, subjects, labels, run.stays, run.subjects, run.labels, run.raw_probabilities,
                ))
                cal_parts.append(align_predictions(
                    stays, subjects, labels, run.stays, run.subjects, run.labels,
                    run.calibrated_probabilities,
                ))
            fold_raw[model] = np.mean(np.stack(raw_parts), axis=0)
            fold_cal[model] = np.mean(np.stack(cal_parts), axis=0)
            pooled_raw[model].append(fold_raw[model]); pooled_cal[model].append(fold_cal[model])
        pooled_subjects.append(subjects); pooled_labels.append(labels)
        per_fold[str(fold)] = {model: {
            "raw": metric_values(labels, fold_raw[model]),
            "calibrated": metric_values(labels, fold_cal[model]),
        } for model in plan.models}
    subjects, labels = np.concatenate(pooled_subjects), np.concatenate(pooled_labels)
    raw = {model: np.concatenate(parts) for model, parts in pooled_raw.items()}
    calibrated = {model: np.concatenate(parts) for model, parts in pooled_cal.items()}
    result = seal_record({
        "status": "complete",
        "classification": "internal_outer_fold_replication_not_independent_final_test",
        "plan_seal_sha256": plan.seal_sha256,
        "population": {"stays": int(len(labels)), "subjects": int(len(set(subjects.astype(str)))),
                       "events": int(labels.sum())},
        "per_fold": per_fold,
        "pooled": {model: {
            "raw": metric_values(labels, raw[model]),
            "calibrated": metric_values(labels, calibrated[model]),
        } for model in plan.models},
        "paired_subject_bootstrap": {
            "raw": _paired_subject_bootstrap(
                labels, subjects, raw, repeats=plan.bootstrap_replicates, seed=plan.bootstrap_seed,
            ),
            "calibrated": _paired_subject_bootstrap(
                labels, subjects, calibrated, repeats=plan.bootstrap_replicates,
                seed=plan.bootstrap_seed,
            ),
        },
        "patient_identifiers_published": False,
        "outer_evaluation_used_for_model_selection": False,
    })
    _atomic_json(result, plan.output_root / "evaluation.complete.json")
    return result

