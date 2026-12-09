"""Sealed P5 multi-fold evaluation primitives with an all-runs outcome embargo."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from p4.evaluation_statistics import align_predictions, metric_values, validate_population
from p5.hashing import canonical_hash, seal_record


EVALUATION_VERSION = "p5-sealed-evaluation-v1"


def _is_sha256(value: Any) -> bool:
    text = str(value).lower()
    return len(text) == 64 and all(c in "0123456789abcdef" for c in text)


@dataclass(frozen=True)
class EvaluationPlan:
    folds: tuple[int, ...]
    seeds: tuple[int, ...]
    models: tuple[str, ...]
    split_hashes: dict[int, str]
    configuration_sha256: str
    protocol_seal_sha256: str
    bootstrap_replicates: int
    bootstrap_seed: int
    output_root: Path
    approval_status: str
    synthetic_test_only: bool
    seal_sha256: str

    def payload(self) -> dict[str, Any]:
        return {
            "evaluation_version": EVALUATION_VERSION,
            "folds": list(self.folds), "seeds": list(self.seeds),
            "models": list(self.models),
            "split_hashes": {str(k): v for k, v in sorted(self.split_hashes.items())},
            "configuration_sha256": self.configuration_sha256,
            "protocol_seal_sha256": self.protocol_seal_sha256,
            "bootstrap_replicates": self.bootstrap_replicates,
            "bootstrap_seed": self.bootstrap_seed,
            "approval_status": self.approval_status,
            "synthetic_test_only": self.synthetic_test_only,
        }

    @classmethod
    def create_for_test(
        cls, *, folds: Sequence[int], seeds: Sequence[int], models: Sequence[str],
        split_hashes: Mapping[int, str], configuration_sha256: str,
        protocol_seal_sha256: str, bootstrap_replicates: int,
        bootstrap_seed: int, output_root: str | Path,
    ) -> "EvaluationPlan":
        plain = {
            "evaluation_version": EVALUATION_VERSION,
            "folds": [int(v) for v in folds], "seeds": [int(v) for v in seeds],
            "models": [str(v) for v in models],
            "split_hashes": {str(int(k)): str(v) for k, v in sorted(split_hashes.items())},
            "configuration_sha256": str(configuration_sha256),
            "protocol_seal_sha256": str(protocol_seal_sha256),
            "bootstrap_replicates": int(bootstrap_replicates),
            "bootstrap_seed": int(bootstrap_seed),
            "approval_status": "SYNTHETIC_TEST_ONLY",
            "synthetic_test_only": True,
        }
        return cls(
            tuple(plain["folds"]), tuple(plain["seeds"]), tuple(plain["models"]),
            {int(k): v for k, v in plain["split_hashes"].items()},
            plain["configuration_sha256"], plain["protocol_seal_sha256"],
            plain["bootstrap_replicates"], plain["bootstrap_seed"], Path(output_root),
            plain["approval_status"], True, canonical_hash(plain),
        )

    def validate(self) -> None:
        if canonical_hash(self.payload()) != self.seal_sha256:
            raise ValueError("P5 evaluation plan seal mismatch")
        if not self.folds or not self.seeds or not self.models:
            raise ValueError("P5 evaluation plan declares an empty schedule")
        if len(set(self.folds)) != len(self.folds) or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("P5 evaluation plan has duplicate folds or seeds")
        if set(self.split_hashes) != set(self.folds):
            raise ValueError("P5 evaluation plan split hashes are incomplete")
        hashes = [self.configuration_sha256, self.protocol_seal_sha256, *self.split_hashes.values()]
        if any(not _is_sha256(value) for value in hashes):
            raise ValueError("P5 evaluation plan has an invalid SHA-256")
        if self.bootstrap_replicates < 1:
            raise ValueError("P5 evaluation bootstrap replicate count is invalid")
        # Phase 2A exposes only an unmistakable synthetic harness. A production
        # plan builder is intentionally deferred until the protocol is approved.
        accepted = (
            (self.approval_status == "SYNTHETIC_TEST_ONLY" and self.synthetic_test_only)
            or (self.approval_status == "APPROVED" and not self.synthetic_test_only)
        )
        if not accepted:
            raise PermissionError("P5 production evaluation is not authorized")


def build_approved_evaluation_plan(
    manifest: Mapping[str, Any],
    ledger: Mapping[str, Any],
    ledger_sha256: str,
    *,
    split_hashes: Mapping[int, str],
    output_run_name: str,
) -> EvaluationPlan:
    """Build a production plan only through the full protocol/ledger gate."""
    from p5.phase2_protocol import validate_phase2_protocol
    from p5.splitting import private_run_root

    protocol_seal = validate_phase2_protocol(
        manifest, ledger, ledger_sha256, require_approved=True,
    )
    experiment = manifest["experiment"]
    evaluation = manifest["evaluation"]
    folds = tuple(int(value) for value in experiment["candidate_outer_folds"])
    seeds = tuple(int(value) for value in experiment["seeds"])
    models = tuple(str(value) for value in manifest["models"])
    plain = {
        "evaluation_version": EVALUATION_VERSION,
        "folds": list(folds), "seeds": list(seeds), "models": list(models),
        "split_hashes": {str(int(k)): str(v) for k, v in sorted(split_hashes.items())},
        "configuration_sha256": manifest["hashes"]["configuration_sha256"],
        "protocol_seal_sha256": protocol_seal,
        "bootstrap_replicates": int(evaluation["bootstrap"]["replicates"]),
        "bootstrap_seed": int(evaluation["bootstrap"]["seed"]),
        "approval_status": "APPROVED", "synthetic_test_only": False,
    }
    plan = EvaluationPlan(
        folds, seeds, models, {int(k): v for k, v in plain["split_hashes"].items()},
        plain["configuration_sha256"], plain["protocol_seal_sha256"],
        plain["bootstrap_replicates"], plain["bootstrap_seed"],
        private_run_root(output_run_name) / "sealed_evaluation",
        "APPROVED", False, canonical_hash(plain),
    )
    plan.validate()
    return plan


def _prediction_payload(run: "PredictionRun") -> dict[str, Any]:
    return {
        "status": "complete", "fold": int(run.fold), "seed": int(run.seed),
        "model": run.model,
        "population_sha256": canonical_hash({
            "stays": run.stays.astype(str).tolist(),
            "subjects": run.subjects.astype(str).tolist(),
            "labels": run.labels.astype(int).tolist(),
        }),
        "raw_predictions_sha256": canonical_hash(run.raw_probabilities.astype(float).tolist()),
        "calibrated_predictions_sha256": canonical_hash(
            run.calibrated_probabilities.astype(float).tolist()
        ),
        "split_fingerprint": run.split_fingerprint,
        "configuration_sha256": run.configuration_sha256,
        "protocol_seal_sha256": run.protocol_seal_sha256,
        "raw_checkpoint_sha256": run.raw_checkpoint_sha256,
        "calibrator_sha256": run.calibrator_sha256,
        "outer_evaluation_used_for_selection": False,
    }


@dataclass(frozen=True)
class PredictionRun:
    fold: int
    seed: int
    model: str
    stays: np.ndarray
    subjects: np.ndarray
    labels: np.ndarray
    raw_probabilities: np.ndarray
    calibrated_probabilities: np.ndarray
    split_fingerprint: str
    configuration_sha256: str
    protocol_seal_sha256: str
    raw_checkpoint_sha256: str
    calibrator_sha256: str
    seal_sha256: str

    @classmethod
    def create(cls, **kwargs: Any) -> "PredictionRun":
        fields = dict(kwargs)
        fields["stays"] = np.asarray(fields["stays"]).astype(str).reshape(-1)
        fields["subjects"] = np.asarray(fields["subjects"]).astype(str).reshape(-1)
        fields["labels"] = np.asarray(fields["labels"], dtype=np.int64).reshape(-1)
        fields["raw_probabilities"] = np.asarray(
            fields["raw_probabilities"], dtype=np.float64,
        ).reshape(-1)
        fields["calibrated_probabilities"] = np.asarray(
            fields["calibrated_probabilities"], dtype=np.float64,
        ).reshape(-1)
        provisional = cls(**fields, seal_sha256="")
        return cls(**fields, seal_sha256=canonical_hash(_prediction_payload(provisional)))


def validate_prediction_run(run: PredictionRun, plan: EvaluationPlan) -> None:
    if run.fold not in plan.folds or run.seed not in plan.seeds or run.model not in plan.models:
        raise ValueError("P5 prediction run is outside the declared schedule")
    if run.configuration_sha256 != plan.configuration_sha256:
        raise ValueError("P5 prediction configuration hash mismatch")
    if run.protocol_seal_sha256 != plan.protocol_seal_sha256:
        raise ValueError("P5 prediction protocol seal mismatch")
    if run.split_fingerprint != plan.split_hashes[run.fold]:
        raise ValueError("P5 prediction split fingerprint mismatch")
    if any(not _is_sha256(value) for value in (
        run.raw_checkpoint_sha256, run.calibrator_sha256,
    )):
        raise ValueError("P5 prediction artifact hash is invalid")
    stays, subjects, labels = validate_population(run.stays, run.subjects, run.labels)
    for name, probabilities in (
        ("raw", run.raw_probabilities), ("calibrated", run.calibrated_probabilities),
    ):
        values = np.asarray(probabilities, dtype=np.float64).reshape(-1)
        if len(values) != len(stays) or not np.isfinite(values).all() or np.any(
            (values < 0) | (values > 1)
        ):
            raise ValueError(f"P5 {name} predictions are invalid")
    if canonical_hash(_prediction_payload(run)) != run.seal_sha256:
        raise ValueError("P5 prediction run seal mismatch")


def _paired_subject_bootstrap(
    labels: np.ndarray,
    subjects: np.ndarray,
    predictions: Mapping[str, np.ndarray],
    *,
    repeats: int,
    seed: int,
) -> dict[str, Any]:
    groups: dict[str, list[int]] = {}
    for index, subject in enumerate(subjects.astype(str)):
        groups.setdefault(subject, []).append(index)
    indices = [np.asarray(value, dtype=np.int64) for value in groups.values()]
    rng = np.random.default_rng(seed)
    metrics = ("auroc", "auprc", "brier", "log_loss")
    stores = {
        f"{model}_minus_ehr": {metric: [] for metric in metrics}
        for model in predictions if model != "ehr" and "ehr" in predictions
    }
    excluded = 0
    for _ in range(repeats):
        chosen = rng.integers(0, len(indices), size=len(indices))
        sampled = np.concatenate([indices[int(i)] for i in chosen])
        y = labels[sampled]
        if np.unique(y).size != 2:
            excluded += 1
            continue
        points = {name: metric_values(y, values[sampled]) for name, values in predictions.items()}
        for key, target in stores.items():
            model = key.removesuffix("_minus_ehr")
            for metric in metrics:
                target[metric].append(float(points[model][metric]) - float(points["ehr"][metric]))
    return {
        "method": "paired_subject_clustered_percentile",
        "replicates": int(repeats), "seed": int(seed),
        "valid_replicates": int(repeats - excluded), "excluded_replicates": int(excluded),
        "differences": {
            key: {
                metric: ([float(v) for v in np.percentile(values, [2.5, 97.5])]
                         if values else None)
                for metric, values in target.items()
            }
            for key, target in stores.items()
        },
    }


def _atomic_json(payload: Mapping[str, Any], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, destination)


def sealed_evaluate_once(
    plan: EvaluationPlan,
    runs: Sequence[PredictionRun],
    *,
    production_manifest: Mapping[str, Any] | None = None,
    production_ledger: Mapping[str, Any] | None = None,
    production_ledger_sha256: str | None = None,
) -> dict[str, Any]:
    """Validate the entire schedule before computing or writing any outcome."""
    plan.validate()
    if not plan.synthetic_test_only:
        from p5.phase2_protocol import validate_phase2_protocol
        if production_manifest is None or production_ledger is None or production_ledger_sha256 is None:
            raise PermissionError("P5 production evaluation requires live protocol authorization")
        seal = validate_phase2_protocol(
            production_manifest, production_ledger, str(production_ledger_sha256),
            require_approved=True,
        )
        if seal != plan.protocol_seal_sha256:
            raise ValueError("P5 evaluation plan differs from live protocol authorization")
    if plan.output_root.exists():
        raise FileExistsError("P5 sealed evaluation was already started or completed")
    expected = {(fold, seed, model) for fold in plan.folds for seed in plan.seeds for model in plan.models}
    received = {(run.fold, run.seed, run.model) for run in runs}
    if len(received) != len(runs) or received != expected:
        raise ValueError("P5 evaluation requires every declared runs exactly once")
    for run in runs:
        validate_prediction_run(run, plan)

    indexed = {(run.fold, run.seed, run.model): run for run in runs}
    pooled_stays: list[np.ndarray] = []
    pooled_subjects: list[np.ndarray] = []
    pooled_labels: list[np.ndarray] = []
    pooled_raw = {model: [] for model in plan.models}
    pooled_cal = {model: [] for model in plan.models}
    seen_subjects: set[str] = set()
    per_fold: dict[str, Any] = {}
    for fold in plan.folds:
        reference = indexed[(fold, plan.seeds[0], plan.models[0])]
        order = np.argsort(reference.stays.astype(str), kind="stable")
        stays = reference.stays[order]
        subjects = reference.subjects[order]
        labels = reference.labels[order]
        current_subjects = set(subjects.astype(str))
        if seen_subjects & current_subjects:
            raise ValueError("P5 outer-fold subjects overlap in pooled evaluation")
        seen_subjects.update(current_subjects)
        fold_raw: dict[str, np.ndarray] = {}
        fold_cal: dict[str, np.ndarray] = {}
        for model in plan.models:
            aligned_raw, aligned_cal = [], []
            for seed in plan.seeds:
                run = indexed[(fold, seed, model)]
                aligned_raw.append(align_predictions(
                    stays, subjects, labels, run.stays, run.subjects, run.labels,
                    run.raw_probabilities,
                ))
                aligned_cal.append(align_predictions(
                    stays, subjects, labels, run.stays, run.subjects, run.labels,
                    run.calibrated_probabilities,
                ))
            fold_raw[model] = np.mean(np.stack(aligned_raw), axis=0)
            fold_cal[model] = np.mean(np.stack(aligned_cal), axis=0)
            pooled_raw[model].append(fold_raw[model])
            pooled_cal[model].append(fold_cal[model])
        pooled_stays.append(stays); pooled_subjects.append(subjects); pooled_labels.append(labels)
        per_fold[str(fold)] = {
            model: {
                "raw": metric_values(labels, fold_raw[model]),
                "calibrated": metric_values(labels, fold_cal[model]),
            }
            for model in plan.models
        }

    stays = np.concatenate(pooled_stays)
    subjects = np.concatenate(pooled_subjects)
    labels = np.concatenate(pooled_labels)
    raw = {model: np.concatenate(parts) for model, parts in pooled_raw.items()}
    calibrated = {model: np.concatenate(parts) for model, parts in pooled_cal.items()}
    pooled_metrics = {
        model: {
            "raw": metric_values(labels, raw[model]),
            "calibrated": metric_values(labels, calibrated[model]),
        }
        for model in plan.models
    }
    bootstrap = {
        "raw": _paired_subject_bootstrap(
            labels, subjects, raw, repeats=plan.bootstrap_replicates, seed=plan.bootstrap_seed,
        ),
        "calibrated": _paired_subject_bootstrap(
            labels, subjects, calibrated,
            repeats=plan.bootstrap_replicates, seed=plan.bootstrap_seed,
        ),
    }
    report = {
        "status": "complete", "evaluation_version": EVALUATION_VERSION,
        "classification": "synthetic_cpu_verification_only",
        "plan_seal_sha256": plan.seal_sha256,
        "population": {
            "stays": int(len(stays)), "subjects": int(len(set(subjects.astype(str)))),
            "events": int(labels.sum()),
        },
        "seed_averaging": {
            "method": "mean_probability_within_fold_model_across_prespecified_seeds",
            "seeds": list(plan.seeds), "counts_each_patient_once": True,
        },
        "per_fold_seed_averaged": per_fold,
        "pooled_oof": pooled_metrics,
        "paired_subject_bootstrap": bootstrap,
        "outer_evaluation_used_for_model_selection": False,
    }
    sealed = seal_record(report)
    # No directory or readable partial output exists before all preflight checks,
    # metric calculations, and bootstrap calculations have succeeded.
    plan.output_root.mkdir(parents=True, exist_ok=False)
    _atomic_json(sealed, plan.output_root / "aggregate_report.json")
    _atomic_json(seal_record({
        "status": "complete", "plan_seal_sha256": plan.seal_sha256,
        "aggregate_report_sha256": canonical_hash(sealed),
    }), plan.output_root / "complete.json")
    return report

