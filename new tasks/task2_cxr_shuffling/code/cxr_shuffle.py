"""P5-native, aggregate-only CXR shuffling primitives for Stage 3A."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, ContextManager, Mapping, Sequence

import numpy as np
from scipy.special import expit

from p2_preparation.shuffling import make_cxr_permutation
from p4.evaluation_statistics import METRICS, metric_values
from p5.hashing import canonical_hash, verify_record_seal, seal_record


ANALYSIS_VERSION = "trcg-stage3a-cxr-shuffle-v1"
DEFAULT_FOLDS = (2, 3, 4)
DEFAULT_SEEDS = (42, 43, 44)
DEFAULT_MODELS = ("safe_trcg", "frozen_mlp", "p4_null_w", "p4_a_w")
DEFAULT_MODES = ("random", "image_age_matched")
IMAGE_DERIVED_FIELDS = ("cxr", "cxr_prediction_entropy")
REQUIRED_REPRESENTATION_FIELDS = (
    "stay_id", "subject_id", "label", "ehr_at_48", "ehr_at_cxr", "cxr",
    "cxr_age", "cxr_hour", "anchor_valid", "ehr_quality", "cxr_prediction_entropy",
)


def _is_sha256(value: Any) -> bool:
    text = str(value).lower()
    return len(text) == 64 and all(character in "0123456789abcdef" for character in text)


def _readonly(value: Any, *, dtype: Any | None = None) -> np.ndarray:
    result = np.asarray(value, dtype=dtype).copy()
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class RepresentationBundle:
    fold: int
    seed: int
    arrays: Mapping[str, np.ndarray]
    protocol_seal_sha256: str
    configuration_sha256: str
    split_fingerprint: str
    cache_sha256: str
    completion_marker_sha256: str
    fingerprint: str

    @classmethod
    def create(
        cls, *, fold: int, seed: int, arrays: Mapping[str, Any],
        protocol_seal_sha256: str, configuration_sha256: str,
        split_fingerprint: str, cache_sha256: str, completion_marker_sha256: str,
    ) -> "RepresentationBundle":
        missing = set(REQUIRED_REPRESENTATION_FIELDS) - set(arrays)
        if missing:
            raise ValueError(f"P5 shuffle representation fields are missing: {sorted(missing)}")
        forbidden = {
            name for name in arrays
            if name.lower() in {
                "raw_probability", "calibrated_probability", "probability",
                "logits", "ehr_logits", "fusion_logits",
            }
        }
        if forbidden:
            raise ValueError("final patient predictions cannot enter the shuffle representation bundle")
        values = {name: _readonly(value) for name, value in arrays.items()}
        stays = values["stay_id"].astype(str).reshape(-1)
        subjects = values["subject_id"].astype(str).reshape(-1)
        labels = values["label"].astype(np.int64).reshape(-1)
        n = len(stays)
        if (
            n < 2 or len(set(stays)) != n or len(subjects) != n or len(labels) != n
            or any(not token.strip() for token in stays) or any(not token.strip() for token in subjects)
            or not np.isin(labels, [0, 1]).all()
        ):
            raise ValueError("P5 shuffle population is empty, duplicated or invalid")
        expected_shapes = {
            "ehr_at_48": (n, 128), "ehr_at_cxr": (n, 128), "cxr": (n, 512),
            "ehr_quality": (n, 5), "cxr_age": (n,), "cxr_hour": (n,),
            "anchor_valid": (n,), "cxr_prediction_entropy": (n,),
        }
        for name, shape in expected_shapes.items():
            if values[name].shape != shape:
                raise ValueError(f"P5 shuffle representation {name} shape mismatch")
        for name, value in values.items():
            if value.ndim == 0 or len(value) != n:
                raise ValueError(f"P5 shuffle representation {name} is not row-aligned")
            if value.dtype.kind in "fci" and not np.isfinite(value).all():
                raise ValueError(f"P5 shuffle representation {name} is nonfinite")
        ages = values["cxr_age"].astype(float)
        hours = values["cxr_hour"].astype(float)
        if np.any((ages < 0) | (ages > 48)) or not np.allclose(hours, 48.0 - ages, atol=1e-4):
            raise ValueError("P5 shuffle recipient CXR timing is invalid")
        if not np.isin(values["anchor_valid"], [0, 1]).all():
            raise ValueError("P5 shuffle anchor validity must be binary")
        hashes = (
            protocol_seal_sha256, configuration_sha256, split_fingerprint,
            cache_sha256, completion_marker_sha256,
        )
        if int(fold) not in DEFAULT_FOLDS or int(seed) not in DEFAULT_SEEDS or any(
            not _is_sha256(value) for value in hashes
        ):
            raise ValueError("P5 shuffle bundle provenance is invalid")
        population_hash = canonical_hash({
            "stays": stays.tolist(), "subjects": subjects.tolist(), "labels": labels.tolist(),
        })
        fingerprint = canonical_hash({
            "fold": int(fold), "seed": int(seed), "population_sha256": population_hash,
            "protocol_seal_sha256": protocol_seal_sha256,
            "configuration_sha256": configuration_sha256,
            "split_fingerprint": split_fingerprint,
            "cache_sha256": cache_sha256,
            "completion_marker_sha256": completion_marker_sha256,
        })
        return cls(
            int(fold), int(seed), values, str(protocol_seal_sha256),
            str(configuration_sha256), str(split_fingerprint), str(cache_sha256),
            str(completion_marker_sha256), fingerprint,
        )


@dataclass(frozen=True, eq=False)
class DonorMap:
    fold: int
    mode: str
    permutation_index: int
    permutation_seed: int
    recipient_stays: np.ndarray
    recipient_subjects: np.ndarray
    recipient_ages: np.ndarray
    donor_indices: np.ndarray
    donor_stays: np.ndarray
    donor_subjects: np.ndarray
    donor_ages: np.ndarray
    age_mismatch: dict[str, float]
    fingerprint: str

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DonorMap):
            return False
        scalar_fields = ("fold", "mode", "permutation_index", "permutation_seed", "age_mismatch", "fingerprint")
        array_fields = (
            "recipient_stays", "recipient_subjects", "recipient_ages", "donor_indices",
            "donor_stays", "donor_subjects", "donor_ages",
        )
        return all(getattr(self, name) == getattr(other, name) for name in scalar_fields) and all(
            np.array_equal(getattr(self, name), getattr(other, name)) for name in array_fields
        )

    def with_donor_indices(self, donor_indices: Sequence[int]) -> "DonorMap":
        return _make_donor_map(
            fold=self.fold, mode=self.mode, permutation_index=self.permutation_index,
            permutation_seed=self.permutation_seed, stays=self.recipient_stays,
            subjects=self.recipient_subjects, ages=self.recipient_ages,
            donor_indices=np.asarray(donor_indices, dtype=np.int64), validate_subjects=False,
        )


def _mismatch_summary(values: np.ndarray) -> dict[str, float]:
    return {
        "mean_hours": float(np.mean(values)),
        "maximum_hours": float(np.max(values)),
        "p50_hours": float(np.percentile(values, 50)),
        "p90_hours": float(np.percentile(values, 90)),
        "p95_hours": float(np.percentile(values, 95)),
        "p99_hours": float(np.percentile(values, 99)),
    }


def _make_donor_map(
    *, fold: int, mode: str, permutation_index: int, permutation_seed: int,
    stays: np.ndarray, subjects: np.ndarray, ages: np.ndarray, donor_indices: np.ndarray,
    validate_subjects: bool,
) -> DonorMap:
    n = len(stays)
    donor = np.asarray(donor_indices, dtype=np.int64).reshape(-1)
    if len(donor) != n or not np.array_equal(np.sort(donor), np.arange(n)):
        raise ValueError("CXR donor map must use every stay exactly once")
    if validate_subjects and np.any(subjects == subjects[donor]):
        raise ValueError("CXR donor map contains a same-subject assignment")
    mismatch = np.abs(ages - ages[donor])
    fingerprint = canonical_hash({
        "fold": int(fold), "mode": mode, "permutation_index": int(permutation_index),
        "permutation_seed": int(permutation_seed),
        "recipient_stays": stays.astype(str).tolist(),
        "donor_stays": stays[donor].astype(str).tolist(),
    })
    return DonorMap(
        int(fold), str(mode), int(permutation_index), int(permutation_seed),
        _readonly(stays.astype(str)), _readonly(subjects.astype(str)), _readonly(ages, dtype=np.float64),
        _readonly(donor, dtype=np.int64), _readonly(stays[donor].astype(str)),
        _readonly(subjects[donor].astype(str)), _readonly(ages[donor], dtype=np.float64),
        _mismatch_summary(mismatch), fingerprint,
    )


def build_donor_map(
    bundle: RepresentationBundle, *, mode: str, permutation_index: int, seed: int,
) -> DonorMap:
    stays = bundle.arrays["stay_id"].astype(str)
    subjects = bundle.arrays["subject_id"].astype(str)
    ages = bundle.arrays["cxr_age"].astype(float)
    donor = make_cxr_permutation(
        subjects, mode=mode, seed=int(seed), image_ages=ages if mode == "image_age_matched" else None,
    )
    return _make_donor_map(
        fold=bundle.fold, mode=mode, permutation_index=permutation_index,
        permutation_seed=seed, stays=stays, subjects=subjects, ages=ages,
        donor_indices=donor, validate_subjects=True,
    )


def substitute_image_inputs(bundle: RepresentationBundle, donor_map: DonorMap) -> dict[str, np.ndarray]:
    if donor_map.fold != bundle.fold:
        raise ValueError("CXR donor map belongs to a different outer fold")
    stays = bundle.arrays["stay_id"].astype(str)
    subjects = bundle.arrays["subject_id"].astype(str)
    if not np.array_equal(stays, donor_map.recipient_stays) or not np.array_equal(
        subjects, donor_map.recipient_subjects,
    ):
        raise ValueError("CXR donor map recipient stay/subject alignment mismatch")
    if not np.allclose(bundle.arrays["cxr_age"], donor_map.recipient_ages, atol=1e-6):
        raise ValueError("CXR donor map recipient age alignment mismatch")
    donor = donor_map.donor_indices
    if not np.array_equal(np.sort(donor), np.arange(len(stays))):
        raise ValueError("CXR donor map is not one-to-one")
    if np.any(donor == np.arange(len(stays))):
        raise ValueError("CXR donor map contains a self assignment")
    if np.any(subjects == subjects[donor]):
        raise ValueError("CXR donor map contains a same-subject assignment")
    result: dict[str, np.ndarray] = {}
    for name, value in bundle.arrays.items():
        array = np.asarray(value)
        result[name] = np.ascontiguousarray(array[donor] if name in IMAGE_DERIVED_FIELDS else array.copy())
    return result


@dataclass(frozen=True)
class InferenceOutput:
    raw_probabilities: np.ndarray
    calibrated_probabilities: np.ndarray


@dataclass(frozen=True)
class FrozenInferenceAdapter:
    fold: int
    seed: int
    model: str
    bundle_fingerprint: str
    checkpoint_sha256: str
    calibrator_sha256: str
    predict_logits: Callable[[Mapping[str, np.ndarray]], np.ndarray]
    calibrate_logits: Callable[[np.ndarray], np.ndarray]

    def infer(self, bundle: RepresentationBundle, arrays: Mapping[str, np.ndarray]) -> InferenceOutput:
        if (
            bundle.fingerprint != self.bundle_fingerprint or bundle.fold != self.fold
            or bundle.seed != self.seed
        ):
            raise ValueError("P5 inference adapter bundle provenance mismatch")
        if not _is_sha256(self.checkpoint_sha256) or not _is_sha256(self.calibrator_sha256):
            raise ValueError("P5 inference adapter checkpoint/calibrator provenance is invalid")
        n = len(bundle.arrays["label"])
        logits = np.asarray(self.predict_logits(arrays), dtype=np.float64).reshape(-1)
        if len(logits) != n or not np.isfinite(logits).all():
            raise ValueError("P5 frozen model returned invalid logits")
        raw = expit(logits)
        calibrated = np.asarray(self.calibrate_logits(logits), dtype=np.float64).reshape(-1)
        if len(calibrated) != n or not np.isfinite(calibrated).all() or np.any(
            (calibrated < 0) | (calibrated > 1)
        ):
            raise ValueError("P5 frozen calibrator returned invalid probabilities")
        return InferenceOutput(_readonly(raw, dtype=np.float64), _readonly(calibrated, dtype=np.float64))


@dataclass(frozen=True)
class ExpectedPrediction:
    fold: int
    seed: int
    model: str
    stays: np.ndarray
    subjects: np.ndarray
    labels: np.ndarray
    raw_probabilities: np.ndarray
    calibrated_probabilities: np.ndarray
    checkpoint_sha256: str
    calibrator_sha256: str

    @classmethod
    def create(cls, **fields: Any) -> "ExpectedPrediction":
        result = cls(
            int(fields["fold"]), int(fields["seed"]), str(fields["model"]),
            _readonly(fields["stays"]).astype(str), _readonly(fields["subjects"]).astype(str),
            _readonly(fields["labels"], dtype=np.int64),
            _readonly(fields["raw_probabilities"], dtype=np.float64),
            _readonly(fields["calibrated_probabilities"], dtype=np.float64),
            str(fields["checkpoint_sha256"]), str(fields["calibrator_sha256"]),
        )
        n = len(result.stays)
        if (
            n < 1 or any(len(getattr(result, name)) != n for name in (
                "subjects", "labels", "raw_probabilities", "calibrated_probabilities",
            )) or len(set(result.stays)) != n
            or not np.isin(result.labels, [0, 1]).all()
            or any(not _is_sha256(value) for value in (
                result.checkpoint_sha256, result.calibrator_sha256,
            ))
        ):
            raise ValueError("authenticated expected prediction is invalid")
        return result

    def constructor_fields(self) -> dict[str, Any]:
        return {
            "fold": self.fold, "seed": self.seed, "model": self.model,
            "stays": self.stays, "subjects": self.subjects, "labels": self.labels,
            "raw_probabilities": self.raw_probabilities,
            "calibrated_probabilities": self.calibrated_probabilities,
            "checkpoint_sha256": self.checkpoint_sha256,
            "calibrator_sha256": self.calibrator_sha256,
        }


@dataclass(frozen=True)
class BaselineTolerance:
    raw_atol: float = 1e-7
    raw_rtol: float = 1e-6
    calibrated_atol: float = 1e-7
    calibrated_rtol: float = 1e-6

    def validate(self) -> None:
        if any(value < 0 or not np.isfinite(value) for value in (
            self.raw_atol, self.raw_rtol, self.calibrated_atol, self.calibrated_rtol,
        )):
            raise ValueError("baseline parity tolerances must be finite and nonnegative")


AdapterFactory = Callable[[tuple[int, int, str]], ContextManager[FrozenInferenceAdapter]]


def verify_baseline_schedule(
    bundles: Mapping[tuple[int, int], RepresentationBundle],
    expected: Mapping[tuple[int, int, str], ExpectedPrediction],
    adapter_factory: AdapterFactory,
    *, folds: Sequence[int], seeds: Sequence[int], models: Sequence[str],
    tolerance: BaselineTolerance,
) -> tuple[dict[str, Any], dict[tuple[int, int, str], InferenceOutput]]:
    tolerance.validate()
    expected_bundle_keys = {(int(fold), int(seed)) for fold in folds for seed in seeds}
    expected_run_keys = {
        (int(fold), int(seed), str(model))
        for fold in folds for seed in seeds for model in models
    }
    if set(bundles) != expected_bundle_keys or set(expected) != expected_run_keys:
        raise ValueError("P5 baseline parity schedule is missing or unexpected")
    outputs: dict[tuple[int, int, str], InferenceOutput] = {}
    rows: list[dict[str, Any]] = []
    for key in sorted(expected_run_keys):
        fold, seed, model = key
        bundle, authenticated = bundles[(fold, seed)], expected[key]
        for name, actual in (
            ("stay", bundle.arrays["stay_id"].astype(str)),
            ("subject", bundle.arrays["subject_id"].astype(str)),
            ("label", bundle.arrays["label"].astype(np.int64)),
        ):
            reference = getattr(authenticated, f"{name}s" if name != "label" else "labels")
            if not np.array_equal(actual, reference):
                raise ValueError(f"P5 baseline parity {name} alignment mismatch")
        with adapter_factory(key) as adapter:
            if adapter.checkpoint_sha256 != authenticated.checkpoint_sha256:
                raise ValueError("P5 baseline parity checkpoint hash mismatch")
            if adapter.calibrator_sha256 != authenticated.calibrator_sha256:
                raise ValueError("P5 baseline parity calibrator hash mismatch")
            inferred = adapter.infer(bundle, bundle.arrays)
        raw_difference = np.abs(inferred.raw_probabilities - authenticated.raw_probabilities)
        calibrated_difference = np.abs(
            inferred.calibrated_probabilities - authenticated.calibrated_probabilities
        )
        if not np.allclose(
            inferred.raw_probabilities, authenticated.raw_probabilities,
            atol=tolerance.raw_atol, rtol=tolerance.raw_rtol,
        ):
            raise ValueError("P5 raw baseline parity failed")
        if not np.allclose(
            inferred.calibrated_probabilities, authenticated.calibrated_probabilities,
            atol=tolerance.calibrated_atol, rtol=tolerance.calibrated_rtol,
        ):
            raise ValueError("P5 calibrated baseline parity failed")
        outputs[key] = inferred
        rows.append({
            "fold": fold, "seed": seed, "model": model,
            "raw_max_absolute_error": float(np.max(raw_difference)),
            "calibrated_max_absolute_error": float(np.max(calibrated_difference)),
            "rows": int(len(authenticated.labels)),
        })
    return {
        "status": "PASS", "verified_runs": len(rows), "runs": rows,
        "tolerances": {
            "raw_atol": tolerance.raw_atol, "raw_rtol": tolerance.raw_rtol,
            "calibrated_atol": tolerance.calibrated_atol,
            "calibrated_rtol": tolerance.calibrated_rtol,
        },
        "tolerance_rationale": (
            "Absolute 1e-7 and relative 1e-6 bound float32 forward/scipy-expit serialization "
            "roundoff while remaining far below clinically meaningful probability changes."
        ),
    }, outputs


@dataclass(frozen=True)
class ShufflePlan:
    folds: tuple[int, ...]
    seeds: tuple[int, ...]
    models: tuple[str, ...]
    modes: tuple[str, ...]
    permutations: int
    base_seed: int
    protocol_seal_sha256: str
    sealed_aggregate_sha256: str
    status: str
    synthetic_test_only: bool
    seal_sha256: str

    @classmethod
    def create_for_synthetic_test(
        cls, *, folds: Sequence[int], seeds: Sequence[int], models: Sequence[str],
        modes: Sequence[str], permutations: int, base_seed: int,
        protocol_seal_sha256: str, sealed_aggregate_sha256: str,
    ) -> "ShufflePlan":
        plain = {
            "analysis_version": ANALYSIS_VERSION, "status": "SYNTHETIC_TEST_ONLY",
            "folds": list(folds), "seeds": list(seeds), "models": list(models),
            "modes": list(modes), "permutations": int(permutations),
            "base_seed": int(base_seed), "protocol_seal_sha256": protocol_seal_sha256,
            "sealed_aggregate_sha256": sealed_aggregate_sha256,
            "raw_primary": True, "calibrated_sensitivity": True,
            "synthetic_test_only": True,
        }
        return cls(
            tuple(int(v) for v in folds), tuple(int(v) for v in seeds),
            tuple(str(v) for v in models), tuple(str(v) for v in modes),
            int(permutations), int(base_seed), str(protocol_seal_sha256),
            str(sealed_aggregate_sha256), "SYNTHETIC_TEST_ONLY", True, canonical_hash(plain),
        )

    def validate(self) -> None:
        if not self.folds or not self.seeds or not self.models or not self.modes:
            raise ValueError("shuffle plan schedule is empty")
        if len(set(self.folds)) != len(self.folds) or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("shuffle plan schedule contains duplicates")
        if not set(self.modes) <= set(DEFAULT_MODES) or self.permutations < 1:
            raise ValueError("shuffle plan modes or permutation count are invalid")
        if any(not _is_sha256(value) for value in (
            self.protocol_seal_sha256, self.sealed_aggregate_sha256, self.seal_sha256,
        )):
            raise ValueError("shuffle plan provenance hash is invalid")
        if self.synthetic_test_only:
            if self.status != "SYNTHETIC_TEST_ONLY":
                raise PermissionError("synthetic shuffle plan status is invalid")
        elif (
            self.status != "APPROVED" or self.folds != DEFAULT_FOLDS
            or self.seeds != DEFAULT_SEEDS or self.models != DEFAULT_MODELS
            or self.modes != DEFAULT_MODES
        ):
            raise PermissionError("a complete approved Stage 3A shuffle plan is required")


@dataclass(frozen=True)
class BaselineParityAuthorization:
    """Fixed read-only P5 schedule; it deliberately cannot authorize shuffling."""

    sealed_aggregate_sha256: str
    folds: tuple[int, ...] = DEFAULT_FOLDS
    seeds: tuple[int, ...] = DEFAULT_SEEDS
    models: tuple[str, ...] = DEFAULT_MODELS
    status: str = "AUTHENTICATED_P5_V6_BASELINE_ONLY"
    synthetic_test_only: bool = False

    @classmethod
    def create(cls, *, sealed_aggregate_sha256: str) -> "BaselineParityAuthorization":
        result = cls(str(sealed_aggregate_sha256))
        result.validate()
        return result

    def validate(self) -> None:
        if (
            self.status != "AUTHENTICATED_P5_V6_BASELINE_ONLY"
            or self.folds != DEFAULT_FOLDS
            or self.seeds != DEFAULT_SEEDS
            or self.models != DEFAULT_MODELS
            or not _is_sha256(self.sealed_aggregate_sha256)
        ):
            raise PermissionError("baseline parity requires the fixed authenticated 36-run P5 schedule")


def load_shuffle_plan(path: str | Path) -> ShufflePlan:
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    verify_record_seal(record, label="Stage 3A shuffle plan")
    required = {
        "analysis_version", "status", "folds", "seeds", "models", "modes",
        "permutations", "base_seed", "protocol_seal_sha256", "sealed_aggregate_sha256",
        "raw_primary", "calibrated_sensitivity", "seal_sha256",
    }
    if set(record) != required or record["analysis_version"] != ANALYSIS_VERSION:
        raise ValueError("Stage 3A shuffle plan schema is incompatible")
    if record["status"] != "APPROVED":
        raise PermissionError("Stage 3A shuffle plan is not approved")
    if record["raw_primary"] is not True or record["calibrated_sensitivity"] is not True:
        raise ValueError("Stage 3A raw/calibrated analysis convention changed")
    plan = ShufflePlan(
        tuple(int(v) for v in record["folds"]), tuple(int(v) for v in record["seeds"]),
        tuple(str(v) for v in record["models"]), tuple(str(v) for v in record["modes"]),
        int(record["permutations"]), int(record["base_seed"]),
        str(record["protocol_seal_sha256"]), str(record["sealed_aggregate_sha256"]),
        str(record["status"]), False, str(record["seal_sha256"]),
    )
    plan.validate()
    return plan


def degradation_metrics(
    labels: Sequence[Any], matched_probabilities: Sequence[Any],
    shuffled_probabilities: Sequence[Any],
) -> dict[str, float | None]:
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    matched = metric_values(y, np.asarray(matched_probabilities, dtype=np.float64))
    shuffled = metric_values(y, np.asarray(shuffled_probabilities, dtype=np.float64))
    return {
        "auroc": None if matched["auroc"] is None else float(matched["auroc"] - shuffled["auroc"]),
        "auprc": None if matched["auprc"] is None else float(matched["auprc"] - shuffled["auprc"]),
        "brier": None if matched["brier"] is None else float(shuffled["brier"] - matched["brier"]),
        "log_loss": None if matched["log_loss"] is None else float(
            shuffled["log_loss"] - matched["log_loss"]
        ),
    }


def _permutation_seeds(plan: ShufflePlan) -> dict[tuple[int, str, int], int]:
    keys = [
        (fold, mode, repeat)
        for fold in plan.folds for mode in plan.modes for repeat in range(plan.permutations)
    ]
    children = np.random.SeedSequence(plan.base_seed).spawn(len(keys))
    return {
        key: int(child.generate_state(1, dtype=np.uint64)[0])
        for key, child in zip(keys, children, strict=True)
    }


def _validate_seed_populations(
    bundles: Mapping[tuple[int, int], RepresentationBundle], plan: ShufflePlan,
) -> None:
    for fold in plan.folds:
        reference = bundles[(fold, plan.seeds[0])]
        for seed in plan.seeds[1:]:
            candidate = bundles[(fold, seed)]
            for field in ("stay_id", "subject_id", "label"):
                if not np.array_equal(reference.arrays[field], candidate.arrays[field]):
                    raise ValueError("P5 shuffle population differs across seeds")
            if not np.allclose(reference.arrays["cxr_age"], candidate.arrays["cxr_age"], atol=1e-6):
                raise ValueError("P5 shuffle recipient image age differs across seeds")


def _assignment_fingerprint(donor_map: DonorMap) -> str:
    """Hash exact assignments without including patient identifiers."""
    return canonical_hash({
        "fold": donor_map.fold,
        "mode": donor_map.mode,
        "donor_indices": donor_map.donor_indices.astype(np.int64).tolist(),
    })


def summarize_donor_map_diagnostics(
    maps: Mapping[tuple[int, str, int], DonorMap],
) -> dict[str, Any]:
    """Summarize assignment diversity and age mismatch without row-level output."""
    if not maps:
        raise ValueError("donor-map diagnostics require at least one map")
    for (fold, mode, repeat), donor_map in maps.items():
        if (donor_map.fold, donor_map.mode, donor_map.permutation_index) != (
            int(fold), str(mode), int(repeat),
        ):
            raise ValueError("donor-map diagnostics key/provenance mismatch")

    def summarize(selected: Sequence[DonorMap]) -> dict[str, Any]:
        distinct = len({_assignment_fingerprint(donor_map) for donor_map in selected})
        requested = len(selected)
        duplicated = requested - distinct
        mismatch = np.concatenate([
            np.abs(donor_map.recipient_ages - donor_map.donor_ages)
            for donor_map in selected
        ])
        return {
            "requested_maps": requested,
            "distinct_donor_assignments": distinct,
            "duplicated_maps": duplicated,
            "duplicated_fraction": float(duplicated / requested),
            "scientific_review_required": duplicated > 0,
            "diversity_interpretation": (
                "EXACT_DUPLICATE_ASSIGNMENTS_PRESENT_NOT_INDEPENDENT_PERTURBATIONS"
                if duplicated else "NO_EXACT_DUPLICATE_ASSIGNMENTS_DETECTED"
            ),
            "age_mismatch": _mismatch_summary(mismatch),
        }

    all_maps = list(maps.values())
    folds = sorted({donor_map.fold for donor_map in all_maps})
    modes = sorted({donor_map.mode for donor_map in all_maps})
    return {
        "overall": summarize(all_maps),
        "per_fold": {
            f"fold_{fold}": summarize([
                donor_map for donor_map in all_maps if donor_map.fold == fold
            ])
            for fold in folds
        },
        "per_mode": {
            mode: summarize([
                donor_map for donor_map in all_maps if donor_map.mode == mode
            ])
            for mode in modes
        },
        "per_fold_mode": {
            f"fold_{fold}": {
                mode: summarize([
                    donor_map for donor_map in all_maps
                    if donor_map.fold == fold and donor_map.mode == mode
                ])
                for mode in modes
                if any(
                    donor_map.fold == fold and donor_map.mode == mode
                    for donor_map in all_maps
                )
            }
            for fold in folds
        },
        "assignment_fingerprints_published": False,
        "donor_assignments_published": False,
    }


def run_cached_shuffle_analysis(
    bundles: Mapping[tuple[int, int], RepresentationBundle],
    expected: Mapping[tuple[int, int, str], ExpectedPrediction],
    adapter_factory: AdapterFactory,
    *, plan: ShufflePlan, tolerance: BaselineTolerance,
    provenance: Mapping[str, Any],
) -> dict[str, Any]:
    """Verify all matched runs first, then perform cached-embedding substitutions."""
    if not isinstance(plan, ShufflePlan):
        raise PermissionError("a genuinely approved shuffle plan is required for shuffling")
    plan.validate()
    _validate_seed_populations(bundles, plan)
    parity, matched = verify_baseline_schedule(
        bundles, expected, adapter_factory,
        folds=plan.folds, seeds=plan.seeds, models=plan.models, tolerance=tolerance,
    )

    seeds = _permutation_seeds(plan)
    maps: dict[tuple[int, str, int], DonorMap] = {}
    for key, permutation_seed in seeds.items():
        fold, mode, repeat = key
        maps[key] = build_donor_map(
            bundles[(fold, plan.seeds[0])], mode=mode,
            permutation_index=repeat, seed=permutation_seed,
        )
    donor_map_diagnostics = summarize_donor_map_diagnostics(maps)

    trials: list[dict[str, Any]] = []
    for model in plan.models:
        # Keep one verified model resident while processing every permutation
        # for its fold/seed, then release it through the factory context.
        shuffled_outputs: dict[tuple[int, int, str, int], InferenceOutput] = {}
        for fold in plan.folds:
            for seed in plan.seeds:
                key = (fold, seed, model)
                bundle = bundles[(fold, seed)]
                with adapter_factory(key) as adapter:
                    for mode in plan.modes:
                        for repeat in range(plan.permutations):
                            donor_map = maps[(fold, mode, repeat)]
                            altered = substitute_image_inputs(bundle, donor_map)
                            shuffled_outputs[(fold, seed, mode, repeat)] = adapter.infer(
                                bundle, altered,
                            )
        for mode in plan.modes:
            for repeat in range(plan.permutations):
                pooled_labels: list[np.ndarray] = []
                pooled_matched = {"raw": [], "calibrated": []}
                pooled_shuffled = {"raw": [], "calibrated": []}
                fold_records: dict[str, Any] = {}
                mismatch_parts: list[np.ndarray] = []
                for fold in plan.folds:
                    donor_map = maps[(fold, mode, repeat)]
                    raw_parts, calibrated_parts = [], []
                    matched_raw_parts, matched_calibrated_parts = [], []
                    for seed in plan.seeds:
                        key = (fold, seed, model)
                        inferred = shuffled_outputs[(fold, seed, mode, repeat)]
                        raw_parts.append(inferred.raw_probabilities)
                        calibrated_parts.append(inferred.calibrated_probabilities)
                        matched_raw_parts.append(matched[key].raw_probabilities)
                        matched_calibrated_parts.append(matched[key].calibrated_probabilities)
                    labels = bundles[(fold, plan.seeds[0])].arrays["label"].astype(np.int64)
                    averaged = {
                        "raw": np.mean(np.stack(raw_parts), axis=0),
                        "calibrated": np.mean(np.stack(calibrated_parts), axis=0),
                    }
                    matched_average = {
                        "raw": np.mean(np.stack(matched_raw_parts), axis=0),
                        "calibrated": np.mean(np.stack(matched_calibrated_parts), axis=0),
                    }
                    fold_records[str(fold)] = {}
                    for scale in ("raw", "calibrated"):
                        fold_records[str(fold)][scale] = {
                            "matched": metric_values(labels, matched_average[scale]),
                            "shuffled": metric_values(labels, averaged[scale]),
                            "positive_degradation": degradation_metrics(
                                labels, matched_average[scale], averaged[scale],
                            ),
                        }
                        pooled_matched[scale].append(matched_average[scale])
                        pooled_shuffled[scale].append(averaged[scale])
                    pooled_labels.append(labels)
                    mismatch_parts.append(np.abs(donor_map.recipient_ages - donor_map.donor_ages))
                labels = np.concatenate(pooled_labels)
                mismatch = np.concatenate(mismatch_parts)
                donor_map_provenance = {
                    str(fold): {
                        "permutation_seed": maps[(fold, mode, repeat)].permutation_seed,
                    }
                    for fold in plan.folds
                }
                for scale in ("raw", "calibrated"):
                    matched_probability = np.concatenate(pooled_matched[scale])
                    shuffled_probability = np.concatenate(pooled_shuffled[scale])
                    trials.append({
                        "model": model, "mode": mode, "permutation": repeat,
                        "probability_scale": scale,
                        "interpretation": "primary" if scale == "raw" else "frozen_calibrator_sensitivity",
                        "matched": metric_values(labels, matched_probability),
                        "shuffled": metric_values(labels, shuffled_probability),
                        "positive_degradation": degradation_metrics(
                            labels, matched_probability, shuffled_probability,
                        ),
                        "fold_metrics": fold_records,
                        "donor_map_provenance": donor_map_provenance,
                        "image_age_mismatch": _mismatch_summary(mismatch),
                    })

    report = {
        "status": "complete", "analysis_version": ANALYSIS_VERSION,
        "classification": "secondary_post_hoc_cached_embedding_perturbation_not_causal",
        "plan": {
            "folds": list(plan.folds), "seeds": list(plan.seeds),
            "models": list(plan.models), "modes": list(plan.modes),
            "permutations": plan.permutations, "base_seed": plan.base_seed,
            "plan_seal_sha256": plan.seal_sha256,
        },
        "provenance": dict(provenance),
        "baseline_parity": parity,
        "donor_map_diagnostics": donor_map_diagnostics,
        "aggregation": {
            "seed_average_before_pooling": True,
            "folds_pooled_after_within_fold_seed_average": True,
            "permutation_draws_are_not_independent_patient_cohorts": True,
        },
        "degradation_orientation": {
            "auroc": "matched_minus_shuffled", "auprc": "matched_minus_shuffled",
            "brier": "shuffled_minus_matched", "log_loss": "shuffled_minus_matched",
            "positive_means_matched_cxr_is_better": True,
        },
        "trials": trials,
        "inference": {
            "weights_frozen": True, "new_forward_pass_after_substitution": True,
            "final_probabilities_or_logits_shuffled": False,
            "cached_embedding_primary": True, "raw_image_reencoding_performed": False,
        },
        "statistical_scope": {
            "permutation_distribution_is_not_population_confidence_interval": True,
            "duplicate_optimal_maps_are_not_independent_perturbations": True,
            "permutation_test_p_values_reported": False,
            "causal_claim_supported": False,
        },
        "privacy": {
            "aggregate_only": True, "patient_identifiers_published": False,
            "donor_assignments_published": False, "row_level_predictions_published": False,
            "embeddings_published": False, "image_paths_published": False,
        },
    }
    return seal_record(report)
