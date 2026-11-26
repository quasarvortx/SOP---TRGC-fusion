"""Private computation and aggregate-only release helpers for Task 4."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .analysis_core.safe_posthoc import grouped_brier_summary, paired_cluster_bootstrap
from .authorization import VerifiedAuthorization, require_secondary_analysis_scope


def align_and_average_seed_predictions(
    records: Sequence[Mapping[str, Any]], *, expected_seeds: Sequence[int] = (42, 43, 44)
) -> list[dict[str, Any]]:
    """Align by fold/stay/subject/label, then average seeds per stay privately."""
    expected = tuple(int(x) for x in expected_seeds)
    if len(expected) != len(set(expected)) or not expected:
        raise ValueError("invalid expected seeds")
    grouped: dict[tuple[Any, Any], list[Mapping[str, Any]]] = defaultdict(list)
    for row in records:
        required = {"seed", "fold", "stay", "subject", "label", "p"}
        if not required.issubset(row):
            raise ValueError("prediction record fields missing")
        p = float(row["p"])
        if not np.isfinite(p) or not 0 <= p <= 1:
            raise ValueError("invalid probability")
        grouped[(row["fold"], row["stay"])].append(row)
    output = []
    seen_subject_fold: dict[str, Any] = {}
    for key in sorted(grouped, key=lambda z: (str(z[0]), str(z[1]))):
        rows = grouped[key]
        if tuple(sorted(int(r["seed"]) for r in rows)) != tuple(sorted(expected)):
            raise ValueError("incomplete or duplicate seed schedule")
        identities = {(r["fold"], r["stay"], r["subject"], int(r["label"])) for r in rows}
        if len(identities) != 1:
            raise ValueError("prediction identity mismatch across seeds")
        fold, stay, subject, label = next(iter(identities))
        subject_text = str(subject)
        if subject_text in seen_subject_fold and seen_subject_fold[subject_text] != fold:
            raise ValueError("subject appears in multiple folds")
        seen_subject_fold[subject_text] = fold
        output.append({"fold": fold, "stay": stay, "subject": subject,
                       "label": label, "p": float(np.mean([float(r["p"]) for r in rows]))})
    return output


def age_group(hours: float) -> str:
    value = float(hours)
    if not np.isfinite(value) or not 0 <= value <= 48:
        raise ValueError("CXR age must lie in [0,48]")
    if value < 12:
        return "0-12h"
    if value < 24:
        return "12-24h"
    return "24-48h"


def fixed_risk_group(probability: float) -> str:
    p = float(probability)
    if not np.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("risk must lie in [0,1]")
    if p < .1:
        return "0-.1"
    if p < .2:
        return ".1-.2"
    if p < .4:
        return ".2-.4"
    return ".4-1"


def summarize_case_strata(
    labels: Any, fusion: Any, ehr: Any, subjects: Sequence[Any],
    groups: Sequence[str], *, allowed_groups: Sequence[str],
) -> dict[str, Any]:
    return grouped_brier_summary(
        labels, fusion, ehr, subjects, groups,
        allowed_groups=allowed_groups, min_stays=30, min_subjects=20,
        min_events=10, min_nonevents=10,
    )


def _authorization_bindings(
    authorization: VerifiedAuthorization, *, prediction_type: str,
    protocol_seal: str, evaluation_sha256: str,
) -> None:
    require_secondary_analysis_scope(
        authorization, operation="p5_case_strata", role="outer_evaluation",
        prediction_type=prediction_type,
    )
    if prediction_type not in {"raw", "calibrated"}:
        raise ValueError("prediction type must be raw or calibrated")
    if authorization.binding("p5_case_strata", "p5_protocol_seal_sha256") != protocol_seal:
        raise PermissionError("P5 protocol binding mismatch")
    if authorization.binding("p5_case_strata", "p5_evaluation_sha256") != evaluation_sha256:
        raise PermissionError("P5 evaluation binding mismatch")


def prepare_p5_case_inputs(
    plan: Any, runs: Sequence[Any], *, prediction_type: str,
    authorization: VerifiedAuthorization, expected_p5_evaluation_sha256: str,
) -> dict[str, Any]:
    """Authenticate and seed-average official P5 PredictionRun objects privately."""
    protocol_seal = str(getattr(plan, "protocol_seal_sha256", ""))
    _authorization_bindings(
        authorization, prediction_type=prediction_type,
        protocol_seal=protocol_seal,
        evaluation_sha256=expected_p5_evaluation_sha256,
    )
    folds = tuple(int(x) for x in plan.folds)
    seeds = tuple(int(x) for x in plan.seeds)
    models = tuple(str(x) for x in plan.models)
    scope = authorization.operation_scopes["p5_case_strata"]
    selected_models = tuple(scope["models"])
    if folds != tuple(scope["folds"]) or seeds != tuple(scope["seeds"]):
        raise PermissionError("P5 fold/seed schedule is outside approved scope")
    if selected_models != ("ehr", "safe_trcg") or any(x not in models for x in selected_models):
        raise PermissionError("P5 case models are outside approved scope")
    for fold in folds:
        for seed in seeds:
            for model in selected_models:
                require_secondary_analysis_scope(
                    authorization, operation="p5_case_strata",
                    role="outer_evaluation", fold=fold, seed=seed, model=model,
                    prediction_type=prediction_type,
                )
    expected = {(f, s, m) for f in folds for s in seeds for m in models}
    indexed = {(int(r.fold), int(r.seed), str(r.model)): r for r in runs}
    if len(indexed) != len(runs) or set(indexed) != expected:
        raise ValueError("P5 prediction schedule is missing, extra, or duplicated")
    records: dict[str, list[dict[str, Any]]] = {name: [] for name in selected_models}
    attr = "raw_probabilities" if prediction_type == "raw" else "calibrated_probabilities"
    for (fold, seed, model), run in indexed.items():
        if str(run.protocol_seal_sha256) != protocol_seal:
            raise ValueError("P5 run protocol provenance mismatch")
        if str(run.configuration_sha256) != str(plan.configuration_sha256):
            raise ValueError("P5 run configuration provenance mismatch")
        if str(run.split_fingerprint) != str(plan.split_hashes[fold]):
            raise ValueError("P5 run split provenance mismatch")
        if model not in records:
            continue
        arrays = (np.asarray(run.stays), np.asarray(run.subjects),
                  np.asarray(run.labels), np.asarray(getattr(run, attr), dtype=float))
        n = len(arrays[0])
        if n < 1 or any(len(x) != n or x.ndim != 1 for x in arrays):
            raise ValueError("P5 prediction array shape mismatch")
        for stay, subject, label, probability in zip(*arrays, strict=True):
            records[model].append({
                "seed": seed, "fold": fold, "stay": str(stay),
                "subject": str(subject), "label": int(label), "p": float(probability),
            })
    averaged = {
        model: align_and_average_seed_predictions(values, expected_seeds=seeds)
        for model, values in records.items()
    }
    ehr, fusion = averaged["ehr"], averaged["safe_trcg"]
    ehr_identity = [(x["fold"], x["stay"], x["subject"], x["label"]) for x in ehr]
    fusion_identity = [(x["fold"], x["stay"], x["subject"], x["label"]) for x in fusion]
    if ehr_identity != fusion_identity:
        raise ValueError("EHR/SafeTRCG identity mismatch")
    return {
        "fold": np.asarray([x[0] for x in ehr_identity], dtype=int),
        "stay": np.asarray([x[1] for x in ehr_identity], dtype=str),
        "subject": np.asarray([x[2] for x in ehr_identity], dtype=str),
        "label": np.asarray([x[3] for x in ehr_identity], dtype=int),
        "ehr_probability": np.asarray([x["p"] for x in ehr], dtype=float),
        "safe_trcg_probability": np.asarray([x["p"] for x in fusion], dtype=float),
        "prediction_type": prediction_type,
        "contains_patient_identifiers": True,
        "publication_safe": False,
        "seed_averaging": list(seeds),
    }


def load_authorized_p5_case_inputs(
    manifest: Mapping[str, Any], ledger: Mapping[str, Any], ledger_sha256: str,
    *, preflight: Any, authorization: VerifiedAuthorization, prediction_type: str,
    expected_p5_evaluation_sha256: str, schedule_loader: Any = None,
) -> dict[str, Any]:
    """Production bridge; authorization is checked before any patient loader runs."""
    protocol_seal = str(manifest.get("seal_sha256", ""))
    _authorization_bindings(
        authorization, prediction_type=prediction_type,
        protocol_seal=protocol_seal,
        evaluation_sha256=expected_p5_evaluation_sha256,
    )
    if schedule_loader is None:
        from p5.production_evaluation import load_complete_schedule
        schedule_loader = load_complete_schedule
    plan, runs = schedule_loader(
        manifest, ledger, ledger_sha256, preflight=preflight
    )
    return prepare_p5_case_inputs(
        plan, runs, prediction_type=prediction_type,
        authorization=authorization,
        expected_p5_evaluation_sha256=expected_p5_evaluation_sha256,
    )


def attach_group_metadata(
    private_inputs: Mapping[str, Any], *, authorization: VerifiedAuthorization,
    include_clinical_coverage: bool = False,
) -> dict[str, Any]:
    """Load and attach only disk-authenticated age/coverage metadata."""
    require_secondary_analysis_scope(
        authorization, operation="p5_case_strata", role="outer_evaluation"
    )
    required = ("fold", "stay", "subject", "label")
    if not isinstance(private_inputs, Mapping) or any(name not in private_inputs for name in required):
        raise ValueError("private case inputs lack exact identity fields")
    arrays = {name: np.asarray(private_inputs[name]) for name in required}
    n = len(arrays["stay"])
    if n < 1 or any(value.ndim != 1 or len(value) != n for value in arrays.values()):
        raise ValueError("private case identity alignment is invalid")
    expected = [
        (int(f), str(st), str(su), int(y))
        for f, st, su, y in zip(*(arrays[name] for name in required), strict=True)
    ]
    if len(expected) != len(set(expected)):
        raise ValueError("private case identities contain duplicates")

    scope = authorization.operation_scopes["p5_case_strata"]
    age_inventory = authorization.authenticate_inventory(
        "p5_case_strata", "cxr_age_inventory"
    )
    age_lookup: dict[tuple[int, str, str, int], float] = {}
    for fold in scope["folds"]:
        reference: dict[tuple[int, str, str, int], float] | None = None
        for seed in scope["seeds"]:
            entry = age_inventory.require_entry(
                fold=fold, role="outer_evaluation", seed=seed
            )
            loaded = age_inventory.load_npz(
                entry, fields=("stay_id", "subject_id", "label", "cxr_age")
            )
            count = len(loaded["stay_id"])
            if any(len(loaded[name]) != count for name in loaded):
                raise ValueError("authenticated CXR-age source is misaligned")
            current = {
                (fold, str(stay), str(subject), int(label)): float(age)
                for stay, subject, label, age in zip(
                    loaded["stay_id"], loaded["subject_id"], loaded["label"],
                    loaded["cxr_age"], strict=True,
                )
            }
            if len(current) != count:
                raise ValueError("authenticated CXR-age source has duplicate identities")
            if reference is None:
                reference = current
            elif current != reference:
                raise ValueError("CXR-age identity/value differs across training seeds")
        assert reference is not None
        age_lookup.update(reference)
    if set(expected) != set(age_lookup):
        raise ValueError("authenticated CXR-age identity set mismatch")
    age = np.asarray([age_lookup[key] for key in expected], dtype=float)
    if not np.isfinite(age).all() or ((age < 0) | (age > 48)).any():
        raise ValueError("group metadata CXR age is invalid")
    result = dict(private_inputs)
    result["cxr_age"] = age
    if include_clinical_coverage:
        coverage_inventory = authorization.authenticate_inventory(
            "p5_case_strata", "clinical_change_inventory"
        )
        coverage_lookup: dict[tuple[int, str, str, int], float] = {}
        for fold in scope["folds"]:
            entry = coverage_inventory.require_entry(
                fold=fold, role="outer_evaluation", seed=None
            )
            loaded = coverage_inventory.load_npz(
                entry,
                fields=("stay_id", "subject_id", "label", "clinical_change_coverage"),
            )
            count = len(loaded["stay_id"])
            current = {
                (fold, str(stay), str(subject), int(label)): float(coverage)
                for stay, subject, label, coverage in zip(
                    loaded["stay_id"], loaded["subject_id"], loaded["label"],
                    loaded["clinical_change_coverage"], strict=True,
                )
            }
            if len(current) != count:
                raise ValueError("authenticated clinical metadata has duplicate identities")
            coverage_lookup.update(current)
        if set(expected) != set(coverage_lookup):
            raise ValueError("authenticated clinical metadata identity set mismatch")
        coverage = np.asarray([coverage_lookup[key] for key in expected], dtype=float)
        if not np.isfinite(coverage).all() or ((coverage < 0) | (coverage > 1)).any():
            raise ValueError("clinical coverage metadata is invalid")
        result["clinical_change_coverage"] = coverage
    return result


def summarize_case_strata_with_uncertainty(
    labels: Any, fusion: Any, ehr: Any, subjects: Sequence[Any], folds: Sequence[Any],
    groups: Sequence[str], *, allowed_groups: Sequence[str],
    replicates: int = 2000, seed: int = 4242,
) -> dict[str, Any]:
    """Privacy-suppressed groups with paired subject-clustered Brier intervals."""
    result = summarize_case_strata(
        labels, fusion, ehr, subjects, groups, allowed_groups=allowed_groups
    )
    y = np.asarray(labels); pf = np.asarray(fusion); pe = np.asarray(ehr)
    sub = np.asarray(subjects).astype(str); fold = np.asarray(folds).astype(str)
    grp = np.asarray(groups).astype(str)
    if any(len(x) != len(y) or x.ndim != 1 for x in (pf, pe, sub, fold, grp)):
        raise ValueError("case-strata uncertainty alignment invalid")
    for name in allowed_groups:
        row = result["groups"][name]
        if row["suppressed"]:
            continue
        keep = grp == name
        boot = paired_cluster_bootstrap(
            y[keep], pf[keep], pe[keep], sub[keep], fold[keep],
            replicates=replicates, seed=seed,
        )
        row["brier_benefit_95_ci"] = boot["paired_percentile_95_intervals"]["brier"]
        row["bootstrap_valid"] = boot["bootstrap"]["replicates_valid"]
        row["bootstrap_invalid_single_class"] = boot["bootstrap"][
            "replicates_invalid_single_class"
        ]
    result["uncertainty"] = {
        "method": "paired_subject_cluster_bootstrap_stratified_by_fold",
        "replicates": replicates, "seed": seed,
        "descriptive_not_significance_test": True,
    }
    return result


def validate_case_export(
    payload: Mapping[str, Any], *, allowed_groups: Sequence[str],
    expected_replicates: int = 2000, expected_seed: int = 4242,
) -> bool:
    """Validate the complete aggregate schema; unknown nested fields fail closed."""
    top = {"metric", "positive_favors", "privacy_thresholds", "groups", "uncertainty"}
    if not isinstance(payload, Mapping) or set(payload) != top:
        raise ValueError("case export schema mismatch")
    if payload["metric"] != "individual_brier_benefit" or payload["positive_favors"] != "fusion":
        raise ValueError("case export metric schema mismatch")
    thresholds = payload["privacy_thresholds"]
    expected_thresholds = {
        "min_stays": 30, "min_subjects": 20, "min_events": 10, "min_nonevents": 10,
    }
    if not isinstance(thresholds, Mapping) or dict(thresholds) != expected_thresholds:
        raise ValueError("case export privacy thresholds mismatch")
    groups = payload["groups"]
    names = tuple(allowed_groups)
    if not isinstance(groups, Mapping) or set(groups) != set(names) or len(names) != len(set(names)):
        raise ValueError("case export group schema mismatch")
    full_fields = {
        "suppressed", "n_stays", "n_subjects", "n_events",
        "mean_individual_brier_benefit", "fraction_fusion_improved",
        "fraction_fusion_worsened", "fraction_tied", "brier_benefit_95_ci",
        "bootstrap_valid", "bootstrap_invalid_single_class",
    }
    for name in names:
        row = groups[name]
        if not isinstance(row, Mapping) or row.get("suppressed") not in {True, False}:
            raise ValueError("case export group schema mismatch")
        if row["suppressed"]:
            if dict(row) != {"suppressed": True}:
                raise ValueError("suppressed case group exposes statistics")
            continue
        if set(row) != full_fields:
            raise ValueError("case export group schema mismatch")
        counts = (row["n_stays"], row["n_subjects"], row["n_events"])
        if any(type(x) is not int for x in counts):
            raise ValueError("case export counts are invalid")
        stays, subjects, events = counts
        if stays < 30 or subjects < 20 or events < 10 or stays - events < 10 or subjects > stays:
            raise ValueError("case export privacy thresholds violated")
        benefit = row["mean_individual_brier_benefit"]
        fractions = (
            row["fraction_fusion_improved"], row["fraction_fusion_worsened"],
            row["fraction_tied"],
        )
        if not isinstance(benefit, (int, float)) or not np.isfinite(benefit) or not -1 <= benefit <= 1:
            raise ValueError("case export benefit range is invalid")
        if any(not isinstance(x, (int, float)) or not np.isfinite(x) or not 0 <= x <= 1 for x in fractions):
            raise ValueError("case export fraction range is invalid")
        if not np.isclose(sum(fractions), 1.0, atol=1e-8):
            raise ValueError("case export fractions do not sum to one")
        interval = row["brier_benefit_95_ci"]
        if not isinstance(interval, Mapping) or set(interval) != {"lower", "upper"}:
            raise ValueError("case export interval schema mismatch")
        lower, upper = interval["lower"], interval["upper"]
        if any(not isinstance(x, (int, float)) or not np.isfinite(x) or not -1 <= x <= 1 for x in (lower, upper)) or lower > upper:
            raise ValueError("case export interval range is invalid")
        valid, invalid = row["bootstrap_valid"], row["bootstrap_invalid_single_class"]
        if type(valid) is not int or type(invalid) is not int or min(valid, invalid) < 0 or valid + invalid != expected_replicates:
            raise ValueError("case export bootstrap counts are invalid")
    uncertainty = payload["uncertainty"]
    expected_uncertainty = {
        "method": "paired_subject_cluster_bootstrap_stratified_by_fold",
        "replicates": expected_replicates, "seed": expected_seed,
        "descriptive_not_significance_test": True,
    }
    if not isinstance(uncertainty, Mapping) or dict(uncertainty) != expected_uncertainty:
        raise ValueError("case export uncertainty schema mismatch")
    return True
