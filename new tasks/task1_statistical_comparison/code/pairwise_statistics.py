"""Stage 2A aggregate-only pairwise statistics for authenticated P5 artifacts."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

from p4.evaluation_statistics import METRICS, metric_values
from p5.hashing import canonical_hash, file_sha256, seal_record

from professor_tasks.src.artifact_loader import AuthenticatedP5Artifacts


ANALYSIS_VERSION = "trcg-stage2a-pairwise-v1"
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
METRIC_BETTER_DIRECTION = {
    "auroc": "positive", "auprc": "positive", "brier": "negative", "log_loss": "negative",
}


@dataclass(frozen=True)
class AnalysisConfig:
    bootstrap_replicates: int = 2000
    bootstrap_seed: int = 4242
    confidence_level: float = 0.95
    synthetic_test_only: bool = False

    @classmethod
    def for_synthetic_test(cls, *, bootstrap_replicates: int = 40) -> "AnalysisConfig":
        return cls(bootstrap_replicates=bootstrap_replicates, synthetic_test_only=True)

    def validate(self) -> None:
        if self.bootstrap_replicates < 1:
            raise ValueError("bootstrap replicate count must be positive")
        if not 0 < self.confidence_level < 1:
            raise ValueError("confidence level must be between zero and one")
        if not self.synthetic_test_only and (
            self.bootstrap_replicates != 2000 or self.bootstrap_seed != 4242
            or self.confidence_level != 0.95
        ):
            raise ValueError("production Stage 2A bootstrap configuration is immutable")

    def payload(self) -> dict[str, Any]:
        return {
            "analysis_version": ANALYSIS_VERSION,
            "folds": list(FOLDS),
            "seeds": list(SEEDS),
            "models": list(MODELS),
            "comparisons": [list(pair) for pair in COMPARISONS],
            "metrics": list(METRICS),
            "primary_scale": "calibrated",
            "secondary_scale": "raw",
            "bootstrap_replicates": int(self.bootstrap_replicates),
            "bootstrap_seed": int(self.bootstrap_seed),
            "confidence_level": float(self.confidence_level),
            "synthetic_test_only": bool(self.synthetic_test_only),
        }


def _validated_metric_inputs(
    labels: Sequence[Any], model_a: Sequence[Any], model_b: Sequence[Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    a = np.asarray(model_a, dtype=np.float64).reshape(-1)
    b = np.asarray(model_b, dtype=np.float64).reshape(-1)
    if not len(y) or len(a) != len(y) or len(b) != len(y):
        raise ValueError("paired metric arrays are not aligned")
    if not np.isin(y, [0, 1]).all() or np.unique(y).size != 2:
        raise ValueError("paired metrics require two classes")
    if any(not np.isfinite(values).all() or np.any((values < 0) | (values > 1)) for values in (a, b)):
        raise ValueError("paired probabilities must be finite and inside [0,1]")
    return y, a, b


def metric_differences(
    labels: Sequence[Any], model_a: Sequence[Any], model_b: Sequence[Any],
) -> dict[str, float]:
    """Return complete-sample model-A minus model-B metric differences."""
    y, a, b = _validated_metric_inputs(labels, model_a, model_b)
    a_metrics, b_metrics = metric_values(y, a), metric_values(y, b)
    return {metric: float(a_metrics[metric]) - float(b_metrics[metric]) for metric in METRICS}


def fold_stratified_subject_samples(
    folds: Sequence[Any], subjects: Sequence[Any], *, stays: Sequence[Any] | None = None,
    repeats: int, seed: int,
) -> Iterator[np.ndarray]:
    """Yield deterministic subject-cluster samples, independently within each fold."""
    fold_values = np.asarray(folds).reshape(-1)
    subject_values = np.asarray(subjects).astype(str).reshape(-1)
    stay_values = (
        np.asarray(stays).astype(str).reshape(-1)
        if stays is not None else np.asarray([str(index) for index in range(len(fold_values))])
    )
    if (
        not len(fold_values) or len(subject_values) != len(fold_values)
        or len(stay_values) != len(fold_values) or repeats < 1
    ):
        raise ValueError("fold/subject bootstrap inputs are empty or misaligned")
    if len(set(stay_values)) != len(stay_values):
        raise ValueError("bootstrap stay identifiers are duplicated")
    if any(not value.strip() for value in subject_values):
        raise ValueError("bootstrap subject identifiers are blank")

    subject_fold: dict[str, str] = {}
    strata: list[list[np.ndarray]] = []
    for fold in sorted(np.unique(fold_values), key=lambda value: str(value)):
        in_fold = np.flatnonzero(fold_values == fold)
        fold_subjects = sorted(set(subject_values[in_fold]))
        groups: list[np.ndarray] = []
        for subject in fold_subjects:
            previous = subject_fold.setdefault(subject, str(fold))
            if previous != str(fold):
                raise ValueError("a bootstrap subject occurs in multiple folds")
            group = in_fold[subject_values[in_fold] == subject]
            groups.append(group[np.argsort(stay_values[group], kind="stable")])
        if not groups:
            raise ValueError("bootstrap fold has no subjects")
        strata.append(groups)

    rng = np.random.default_rng(int(seed))
    for _ in range(int(repeats)):
        sampled_parts: list[np.ndarray] = []
        for groups in strata:
            chosen = rng.integers(0, len(groups), size=len(groups))
            sampled_parts.extend(groups[int(index)] for index in chosen)
        yield np.concatenate(sampled_parts)


def fold_stratified_paired_bootstrap(
    labels: Sequence[Any],
    folds: Sequence[Any],
    subjects: Sequence[Any],
    predictions: Mapping[str, Sequence[Any]],
    comparisons: Sequence[tuple[str, str]],
    *,
    stays: Sequence[Any] | None = None,
    repeats: int,
    seed: int,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    """Paired percentile CIs using one fold-stratified cluster draw per replicate."""
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    fold_values = np.asarray(folds).reshape(-1)
    subject_values = np.asarray(subjects).astype(str).reshape(-1)
    if len(fold_values) != len(y) or len(subject_values) != len(y):
        raise ValueError("bootstrap labels, folds and subjects are not aligned")
    if not 0 < confidence_level < 1:
        raise ValueError("bootstrap confidence level is invalid")
    prediction_values = {
        str(model): np.asarray(values, dtype=np.float64).reshape(-1)
        for model, values in predictions.items()
    }
    required_models = {model for pair in comparisons for model in pair}
    if not required_models <= set(prediction_values):
        raise ValueError("bootstrap comparison model is missing")
    for values in prediction_values.values():
        if len(values) != len(y) or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
            raise ValueError("bootstrap prediction arrays are invalid or misaligned")
    stay_values: np.ndarray | None = None
    if stays is not None:
        stay_values = np.asarray(stays).astype(str).reshape(-1)
        if len(stay_values) != len(y) or len(set(stay_values)) != len(stay_values):
            raise ValueError("bootstrap stay identifiers are invalid or misaligned")
        order = np.argsort(stay_values, kind="stable")
        stay_values = stay_values[order]
        y, fold_values, subject_values = y[order], fold_values[order], subject_values[order]
        prediction_values = {model: values[order] for model, values in prediction_values.items()}

    observed = {
        f"{model_a}_minus_{model_b}": metric_differences(
            y, prediction_values[model_a], prediction_values[model_b],
        )
        for model_a, model_b in comparisons
    }
    stores = {
        key: {metric: [] for metric in METRICS}
        for key in observed
    }
    invalid = 0
    for sampled in fold_stratified_subject_samples(
        fold_values, subject_values, stays=stay_values, repeats=repeats, seed=seed,
    ):
        sampled_y = y[sampled]
        if np.unique(sampled_y).size != 2:
            invalid += 1
            continue
        sampled_metrics = {
            model: metric_values(sampled_y, values[sampled])
            for model, values in prediction_values.items()
        }
        for model_a, model_b in comparisons:
            key = f"{model_a}_minus_{model_b}"
            for metric in METRICS:
                stores[key][metric].append(
                    float(sampled_metrics[model_a][metric]) - float(sampled_metrics[model_b][metric])
                )

    alpha = (1.0 - confidence_level) / 2.0
    valid = int(repeats - invalid)
    output: dict[str, Any] = {}
    for key, point in observed.items():
        output[key] = {}
        for metric in METRICS:
            values = stores[key][metric]
            interval = np.quantile(values, [alpha, 1.0 - alpha]) if values else None
            output[key][metric] = {
                "point_difference": float(point[metric]),
                "ci_lower": float(interval[0]) if interval is not None else None,
                "ci_upper": float(interval[1]) if interval is not None else None,
                "valid_replicates": valid,
                "invalid_replicates": int(invalid),
            }
    return {
        "method": "fold_stratified_paired_subject_cluster_percentile",
        "replicates": int(repeats),
        "seed": int(seed),
        "confidence_level": float(confidence_level),
        "single_class_replicates": "excluded_and_counted",
        "comparisons": output,
    }


def summarize_values(values: Sequence[float]) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if not len(array) or not np.isfinite(array).all():
        raise ValueError("summary values must be nonempty and finite")
    return {
        "count": int(len(array)),
        "mean": float(np.mean(array)),
        "standard_deviation": float(np.std(array, ddof=1)) if len(array) > 1 else 0.0,
        "minimum": float(np.min(array)),
        "maximum": float(np.max(array)),
        "range": float(np.max(array) - np.min(array)),
    }


def multiplicity_plan() -> dict[str, Any]:
    hypotheses = [
        f"calibrated:{model_a}_minus_{model_b}:{metric}"
        for model_a, model_b in COMPARISONS for metric in METRICS
    ]
    return {
        "primary_family": "six_prespecified_calibrated_pairs_by_four_metrics",
        "primary_family_size": len(hypotheses),
        "primary_hypotheses": hypotheses,
        "planned_adjustment": "Holm",
        "p_values_reported": False,
        "adjustment_applied": False,
        "status": "unresolved_no_predeclared_valid_null_test",
        "reason": (
            "Percentile confidence intervals are descriptive and are not converted to nominal "
            "p-values. Holm adjustment is reserved until a separately justified null-testing "
            "procedure is approved."
        ),
    }


def _record_metrics(
    *, fold: int | None, seed: int | None, model: str, scale: str,
    labels: np.ndarray, probabilities: np.ndarray, subjects: np.ndarray,
) -> dict[str, Any]:
    return {
        **({"fold": int(fold)} if fold is not None else {}),
        **({"seed": int(seed)} if seed is not None else {}),
        "model": model,
        "scale": scale,
        "stays": int(len(labels)),
        "subjects": int(len(set(subjects.astype(str)))),
        "events": int(np.sum(labels)),
        "metrics": metric_values(labels, probabilities),
    }


def _same_population(reference: Any, candidate: Any) -> None:
    for field in ("folds", "stays", "subjects", "labels"):
        if hasattr(reference, field) and not np.array_equal(getattr(reference, field), getattr(candidate, field)):
            raise ValueError(f"authenticated pooled {field} arrays are misaligned")


def _favors_model_a(metric: str, difference: float) -> bool:
    return difference > 0 if METRIC_BETTER_DIRECTION[metric] == "positive" else difference < 0


def analyze_authenticated_artifacts(
    artifacts: AuthenticatedP5Artifacts,
    *,
    config: AnalysisConfig | None = None,
) -> dict[str, Any]:
    """Calculate the fixed Stage 2A analysis and return an aggregate-only sealed report."""
    config = config or AnalysisConfig()
    config.validate()
    if tuple(artifacts.plan.folds) != FOLDS:
        raise ValueError("authenticated Stage 2A folds do not match the fixed schedule")
    if tuple(artifacts.plan.seeds) != SEEDS or tuple(artifacts.plan.models) != MODELS:
        raise ValueError("authenticated Stage 2A seed/model schedule does not match the fixed schedule")

    per_fold_seed: list[dict[str, Any]] = []
    per_fold_average: list[dict[str, Any]] = []
    per_seed_pooled: list[dict[str, Any]] = []
    pooled_average: list[dict[str, Any]] = []
    fold_values: dict[tuple[str, str, str], list[float]] = {}
    seed_values: dict[tuple[str, str, str], list[float]] = {}

    for fold in FOLDS:
        for seed in SEEDS:
            for model in MODELS:
                view = artifacts.aligned(fold, seed, model)
                for scale, probabilities in (
                    ("raw", view.raw_probabilities),
                    ("calibrated", view.calibrated_probabilities),
                ):
                    per_fold_seed.append(_record_metrics(
                        fold=fold, seed=seed, model=model, scale=scale,
                        labels=view.labels, probabilities=probabilities, subjects=view.subjects,
                    ))
        for model in MODELS:
            view = artifacts.seed_average(fold, model)
            for scale, probabilities in (
                ("raw", view.raw_probabilities),
                ("calibrated", view.calibrated_probabilities),
            ):
                record = _record_metrics(
                    fold=fold, seed=None, model=model, scale=scale,
                    labels=view.labels, probabilities=probabilities, subjects=view.subjects,
                )
                per_fold_average.append(record)
                for metric in METRICS:
                    fold_values.setdefault((model, scale, metric), []).append(
                        float(record["metrics"][metric])
                    )

    for seed in SEEDS:
        for model in MODELS:
            views = [artifacts.aligned(fold, seed, model) for fold in FOLDS]
            subjects = np.concatenate([view.subjects for view in views])
            if len(set(subjects.astype(str))) != sum(len(set(view.subjects.astype(str))) for view in views):
                raise ValueError("seed-pooled outer-fold subjects overlap")
            labels = np.concatenate([view.labels for view in views])
            for scale in ("raw", "calibrated"):
                probabilities = np.concatenate([getattr(view, f"{scale}_probabilities") for view in views])
                record = _record_metrics(
                    fold=None, seed=seed, model=model, scale=scale,
                    labels=labels, probabilities=probabilities, subjects=subjects,
                )
                per_seed_pooled.append(record)
                for metric in METRICS:
                    seed_values.setdefault((model, scale, metric), []).append(
                        float(record["metrics"][metric])
                    )

    pooled_views = {model: artifacts.pooled(model) for model in MODELS}
    reference = pooled_views[MODELS[0]]
    for view in pooled_views.values():
        _same_population(reference, view)
    for model in MODELS:
        view = pooled_views[model]
        for scale in ("raw", "calibrated"):
            pooled_average.append(_record_metrics(
                fold=None, seed=None, model=model, scale=scale,
                labels=view.labels, probabilities=getattr(view, f"{scale}_probabilities"),
                subjects=view.subjects,
            ))

    fold_variability = [
        {"model": model, "scale": scale, "metric": metric, **summarize_values(fold_values[(model, scale, metric)])}
        for model in MODELS for scale in ("raw", "calibrated") for metric in METRICS
    ]
    seed_variability = [
        {"model": model, "scale": scale, "metric": metric, **summarize_values(seed_values[(model, scale, metric)])}
        for model in MODELS for scale in ("raw", "calibrated") for metric in METRICS
    ]

    pairwise: dict[str, list[dict[str, Any]]] = {"calibrated": [], "raw": []}
    for scale in ("calibrated", "raw"):
        predictions = {
            model: getattr(pooled_views[model], f"{scale}_probabilities") for model in MODELS
        }
        bootstrap = fold_stratified_paired_bootstrap(
            reference.labels, reference.folds, reference.subjects, predictions, COMPARISONS,
            stays=reference.stays, repeats=config.bootstrap_replicates, seed=config.bootstrap_seed,
            confidence_level=config.confidence_level,
        )
        for model_a, model_b in COMPARISONS:
            key = f"{model_a}_minus_{model_b}"
            per_fold: dict[str, dict[str, float]] = {}
            for fold in FOLDS:
                a = artifacts.seed_average(fold, model_a)
                b = artifacts.seed_average(fold, model_b)
                if not all(np.array_equal(getattr(a, field), getattr(b, field)) for field in ("stays", "subjects", "labels")):
                    raise ValueError("pairwise fold populations are misaligned")
                per_fold[str(fold)] = metric_differences(
                    a.labels, getattr(a, f"{scale}_probabilities"), getattr(b, f"{scale}_probabilities"),
                )
            metrics = {
                metric: {
                    **bootstrap["comparisons"][key][metric],
                    "better_when_difference": METRIC_BETTER_DIRECTION[metric],
                }
                for metric in METRICS
            }
            pairwise[scale].append({
                "model_a": model_a,
                "model_b": model_b,
                "orientation": "model_a_minus_model_b",
                "metrics": metrics,
                "per_fold_differences": per_fold,
                "folds_favoring_model_a": {
                    metric: int(sum(_favors_model_a(metric, per_fold[str(fold)][metric]) for fold in FOLDS))
                    for metric in METRICS
                },
                "fold_count": len(FOLDS),
            })

    module_path = Path(__file__).resolve()
    protocol_path = module_path.parents[1] / "protocol" / "secondary-analysis-v1.PENDING.md"
    report = {
        "status": "complete",
        "analysis_version": ANALYSIS_VERSION,
        "classification": "secondary_post_hoc_internal_outer_fold_analysis_not_independent_validation",
        "configuration": config.payload(),
        "configuration_sha256": canonical_hash(config.payload()),
        "provenance": {
            "authenticated_loader_summary": artifacts.public_summary(),
            "analysis_source_sha256": file_sha256(module_path),
            "pending_secondary_protocol_sha256": file_sha256(protocol_path),
        },
        "population": {
            "stays": int(len(reference.labels)),
            "subjects": int(len(set(reference.subjects.astype(str)))),
            "events": int(reference.labels.sum()),
            "folds": list(FOLDS),
            "seeds_averaged_within_fold": list(SEEDS),
        },
        "definitions": {
            "difference": "model_a_metric_minus_model_b_metric",
            "higher_is_better": ["auroc", "auprc"],
            "lower_is_better": ["brier", "log_loss"],
            "fold_standard_deviation": "sample_standard_deviation_ddof_1_descriptive_only",
            "seed_standard_deviation": "sample_standard_deviation_ddof_1_descriptive_only",
            "pooled_ensemble_is_not_average_fold_metric": True,
            "seeds_are_not_independent_patient_cohorts": True,
        },
        "metrics": {
            "per_fold_seed": per_fold_seed,
            "per_fold_seed_averaged": per_fold_average,
            "per_seed_pooled": per_seed_pooled,
            "pooled_seed_averaged": pooled_average,
            "fold_variability": fold_variability,
            "seed_variability": seed_variability,
        },
        "pairwise": pairwise,
        "bootstrap": {
            "method": "fold_stratified_paired_subject_cluster_percentile",
            "replicates": config.bootstrap_replicates,
            "seed": config.bootstrap_seed,
            "confidence_level": config.confidence_level,
            "observed_difference_source": "complete_aligned_sample_not_bootstrap_mean",
            "same_sampled_rows_for_all_models": True,
        },
        "multiplicity": multiplicity_plan(),
        "limitations": [
            "Only three folds and three seeds are available; variability summaries are descriptive.",
            "Released P5 outer-fold outcomes make this a secondary post-hoc analysis.",
            "Percentile intervals are not multiplicity-adjusted hypothesis tests.",
        ],
        "privacy": {
            "patient_identifiers_published": False,
            "row_level_predictions_published": False,
            "aggregate_only": True,
        },
        "outer_evaluation_used_for_new_model_selection": False,
    }
    return seal_record(report)
