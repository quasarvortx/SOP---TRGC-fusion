"""Subject-safe CXR-input permutation controls.

The donor index returned for recipient row ``i`` identifies the CXR input to
use for that recipient.  Recipient EHR, outcome, identifiers, and Delta_t are
never moved by this module.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Callable, Mapping

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class CXRSubstitution:
    features: dict[str, np.ndarray]
    donor_index: np.ndarray
    donor_subject_id: np.ndarray
    donor_stay_id: np.ndarray


@dataclass(frozen=True)
class CXRShuffleEvaluation:
    observed_probability: np.ndarray
    trials: pd.DataFrame
    assignments: pd.DataFrame


def _subjects_and_feasibility(subject_ids: np.ndarray) -> np.ndarray:
    subjects = np.asarray(subject_ids).astype(str).reshape(-1)
    n = len(subjects)
    if n < 2:
        raise ValueError("at least two rows are required for CXR shuffling")
    largest = max(Counter(subjects).values())
    if largest > n - largest:
        raise ValueError("no subject-safe permutation exists for these subject counts")
    return subjects


def _grouped_fallback(subjects: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    unique = np.unique(subjects)
    unique = unique[rng.permutation(len(unique))]
    groups = []
    for subject in unique:
        positions = np.flatnonzero(subjects == subject)
        groups.append(positions[rng.permutation(len(positions))])
    recipient_order = np.concatenate(groups)
    shifts = rng.permutation(np.arange(1, len(subjects)))
    for shift in shifts:
        donor_order = np.roll(recipient_order, -int(shift))
        donor = np.empty(len(subjects), dtype=np.int64)
        donor[recipient_order] = donor_order
        if not np.any(subjects == subjects[donor]):
            return donor
    raise RuntimeError("failed to construct a feasible subject-safe permutation")


def _random_derangement(subjects: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = len(subjects)
    for _ in range(512):
        donor = rng.permutation(n)
        if not np.any(subjects == subjects[donor]):
            return donor.astype(np.int64, copy=False)
    return _grouped_fallback(subjects, rng)


def _age_matched_derangement(
    subjects: np.ndarray,
    image_ages: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    ages = np.asarray(image_ages, dtype=float).reshape(-1)
    if len(ages) != len(subjects) or not np.isfinite(ages).all():
        raise ValueError("image_ages must be a finite vector aligned to subject_ids")
    # Solve the full recipient-to-donor assignment problem. Shuffling columns
    # before solving provides seeded tie-breaking without perturbing the
    # absolute-age objective, so every result remains globally optimal.
    donor_order = rng.permutation(len(ages))
    cost = np.abs(ages[:, None] - ages[donor_order][None, :])
    forbidden = subjects[:, None] == subjects[donor_order][None, :]
    cost[forbidden] = np.inf
    recipient_index, shuffled_donor_index = linear_sum_assignment(cost)
    if len(recipient_index) != len(ages):
        raise RuntimeError("failed to construct a feasible age-matched permutation")
    donor = np.empty(len(ages), dtype=np.int64)
    donor[recipient_index] = donor_order[shuffled_donor_index]
    if not np.array_equal(np.sort(donor), np.arange(len(ages))):
        raise RuntimeError("age-matched assignment did not use every donor exactly once")
    if np.any(subjects == subjects[donor]):
        raise RuntimeError("age-matched assignment violated subject isolation")
    return donor


def make_cxr_permutation(
    subject_ids: np.ndarray,
    *,
    mode: str,
    seed: int,
    image_ages: np.ndarray | None = None,
) -> np.ndarray:
    """Return a reproducible one-to-one, different-subject donor assignment."""
    subjects = _subjects_and_feasibility(subject_ids)
    rng = np.random.default_rng(seed)
    if mode == "random":
        return _random_derangement(subjects, rng)
    if mode == "image_age_matched":
        if image_ages is None:
            raise ValueError("image_ages are required for image_age_matched shuffling")
        return _age_matched_derangement(subjects, image_ages, rng)
    raise ValueError(f"unknown CXR shuffle mode: {mode}")


def repeated_cxr_permutations(
    subject_ids: np.ndarray,
    *,
    repeats: int,
    mode: str,
    base_seed: int,
    image_ages: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Create independently seeded, exactly reproducible permutation controls."""
    if repeats < 1:
        raise ValueError("repeats must be positive")
    children = np.random.SeedSequence(base_seed).spawn(repeats)
    seeds = [int(child.generate_state(1, dtype=np.uint64)[0]) for child in children]
    return [
        make_cxr_permutation(
            subject_ids, mode=mode, seed=seed, image_ages=image_ages,
        )
        for seed in seeds
    ]


def substitute_cxr_inputs(
    features: Mapping[str, np.ndarray],
    donor_indices: np.ndarray,
    subject_ids: np.ndarray,
    stay_ids: np.ndarray,
) -> CXRSubstitution:
    """Move CXR representation and entropy together; preserve recipient inputs."""
    forbidden = {
        key for key in features
        if "probability" in key.lower() or "prediction" in key.lower()
        or key.lower() in {"logits", "ehr_logits", "fusion_logits"}
    }
    if forbidden:
        raise ValueError(
            "final predictions must not be passed to CXR substitution: "
            + ", ".join(sorted(forbidden))
        )
    required = {"cxr", "cxr_entropy"}
    missing = required - set(features)
    if missing:
        raise ValueError(f"missing CXR-derived input(s): {sorted(missing)}")

    subjects = np.asarray(subject_ids).astype(str).reshape(-1)
    stays = np.asarray(stay_ids).astype(str).reshape(-1)
    donor = np.asarray(donor_indices, dtype=np.int64).reshape(-1)
    n = len(subjects)
    if len(stays) != n or len(donor) != n:
        raise ValueError("subject, stay, and donor vectors must have equal length")
    if not np.array_equal(np.sort(donor), np.arange(n)):
        raise ValueError("donor_indices must be a one-to-one permutation")
    if np.any(subjects == subjects[donor]):
        raise ValueError("same-subject CXR substitution is forbidden")

    copied: dict[str, np.ndarray] = {}
    for key, value in features.items():
        array = np.asarray(value)
        if array.ndim == 0 or len(array) != n:
            raise ValueError(f"feature {key!r} is not row-aligned")
        copied[key] = np.ascontiguousarray(array[donor] if key in required else array.copy())
    return CXRSubstitution(
        features=copied,
        donor_index=donor.copy(),
        donor_subject_id=subjects[donor].copy(),
        donor_stay_id=stays[donor].copy(),
    )


def _validated_predictions(probability: np.ndarray, n: int, name: str) -> np.ndarray:
    result = np.asarray(probability, dtype=float).reshape(-1)
    if len(result) != n or not np.isfinite(result).all():
        raise ValueError(f"{name} returned invalid prediction length or nonfinite values")
    if np.any((result < 0) | (result > 1)):
        raise ValueError(f"{name} returned values outside [0, 1]")
    return result


def evaluate_cxr_shuffling(
    features: Mapping[str, np.ndarray],
    *,
    subject_ids: np.ndarray,
    stay_ids: np.ndarray,
    labels: np.ndarray,
    predict_fusion: Callable[[Mapping[str, np.ndarray]], np.ndarray],
    repeats: int,
    modes: tuple[str, ...] = ("random", "image_age_matched"),
    base_seed: int = 12046,
    image_ages: np.ndarray | None = None,
    recompute_cxr: Callable[[np.ndarray], Mapping[str, np.ndarray]] | None = None,
    observed_probability: np.ndarray | None = None,
) -> CXRShuffleEvaluation:
    """Re-run fusion prediction after every subject-safe CXR substitution.

    ``recompute_cxr`` receives donor indices and must return the donor images'
    seed-matched ``cxr`` representations and ``cxr_entropy``.  Omit it only
    when those exact frozen-encoder outputs are already present in ``features``.
    The function accepts no precomputed shuffled patient predictions.
    """
    if repeats < 1:
        raise ValueError("repeats must be positive")
    if not modes or len(modes) != len(set(modes)):
        raise ValueError("shuffle modes must be a nonempty unique sequence")
    subjects = _subjects_and_feasibility(subject_ids)
    stays = np.asarray(stay_ids).astype(str).reshape(-1)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    n = len(subjects)
    if len(stays) != n or len(y) != n or not np.isin(y, [0, 1]).all():
        raise ValueError("stay_ids and binary labels must align with subject_ids")
    observed = _validated_predictions(
        predict_fusion(features) if observed_probability is None else observed_probability,
        n,
        "predict_fusion" if observed_probability is None else "observed_probability",
    )

    # Local import keeps the shuffle primitives independent from metric libraries.
    from p2_preparation.metrics import binary_metrics

    observed_metrics = binary_metrics(y, observed)
    trial_rows: list[dict[str, object]] = []
    assignment_frames: list[pd.DataFrame] = []
    mode_sequences = np.random.SeedSequence(base_seed).spawn(len(modes))
    for mode_index, mode in enumerate(modes):
        repeat_sequences = mode_sequences[mode_index].spawn(repeats)
        for repeat, sequence in enumerate(repeat_sequences):
            permutation_seed = int(sequence.generate_state(1, dtype=np.uint64)[0])
            donor = make_cxr_permutation(
                subjects,
                mode=mode,
                seed=permutation_seed,
                image_ages=image_ages,
            )
            substituted = substitute_cxr_inputs(features, donor, subjects, stays)
            altered = substituted.features
            representation_source = "compatible_cached_representation"
            if recompute_cxr is not None:
                recomputed = dict(recompute_cxr(donor))
                if set(recomputed) != {"cxr", "cxr_entropy"}:
                    raise ValueError(
                        "recompute_cxr must return exactly 'cxr' and 'cxr_entropy'"
                    )
                altered = dict(altered)
                for key, value in recomputed.items():
                    array = np.asarray(value)
                    if array.ndim == 0 or len(array) != n or not np.isfinite(array).all():
                        raise ValueError(f"recompute_cxr returned invalid {key}")
                    altered[key] = np.ascontiguousarray(array)
                representation_source = "recomputed_from_donor_image"
            shuffled = _validated_predictions(
                predict_fusion(altered), n, "predict_fusion",
            )
            shuffled_metrics = binary_metrics(y, shuffled)
            if image_ages is None:
                recipient_image_age = np.full(n, np.nan)
                donor_image_age = np.full(n, np.nan)
                image_age_mismatch = np.full(n, np.nan)
                mismatch_summary = {
                    "image_age_mismatch_mean_hours": None,
                    "image_age_mismatch_max_hours": None,
                    "image_age_mismatch_p50_hours": None,
                    "image_age_mismatch_p90_hours": None,
                    "image_age_mismatch_p95_hours": None,
                    "image_age_mismatch_p99_hours": None,
                }
            else:
                recipient_image_age = np.asarray(image_ages, dtype=float).reshape(-1)
                if len(recipient_image_age) != n or not np.isfinite(recipient_image_age).all():
                    raise ValueError(
                        "image_ages must be a finite vector aligned to subject_ids"
                    )
                donor_image_age = recipient_image_age[donor]
                image_age_mismatch = np.abs(recipient_image_age - donor_image_age)
                mismatch_summary = {
                    "image_age_mismatch_mean_hours": float(np.mean(image_age_mismatch)),
                    "image_age_mismatch_max_hours": float(np.max(image_age_mismatch)),
                    "image_age_mismatch_p50_hours": float(np.percentile(image_age_mismatch, 50)),
                    "image_age_mismatch_p90_hours": float(np.percentile(image_age_mismatch, 90)),
                    "image_age_mismatch_p95_hours": float(np.percentile(image_age_mismatch, 95)),
                    "image_age_mismatch_p99_hours": float(np.percentile(image_age_mismatch, 99)),
                }
            trial_rows.append({
                "mode": mode,
                "repeat": int(repeat),
                "permutation_seed": permutation_seed,
                "representation_source": representation_source,
                **mismatch_summary,
                "auroc": shuffled_metrics["auroc"],
                "auprc": shuffled_metrics["auprc"],
                "brier": shuffled_metrics["brier"],
                "log_loss": shuffled_metrics["log_loss"],
                "observed_minus_shuffled_auroc": (
                    None if observed_metrics["auroc"] is None
                    else float(observed_metrics["auroc"] - shuffled_metrics["auroc"])
                ),
                "observed_minus_shuffled_auprc": (
                    None if observed_metrics["auprc"] is None
                    else float(observed_metrics["auprc"] - shuffled_metrics["auprc"])
                ),
                "shuffled_minus_observed_brier": float(
                    shuffled_metrics["brier"] - observed_metrics["brier"]
                ),
                "shuffled_minus_observed_log_loss": float(
                    shuffled_metrics["log_loss"] - observed_metrics["log_loss"]
                ),
                "mean_absolute_prediction_change": float(np.mean(np.abs(observed - shuffled))),
            })
            assignment_frames.append(pd.DataFrame({
                "mode": mode,
                "repeat": int(repeat),
                "recipient_stay_id": stays,
                "recipient_subject_id": subjects,
                "donor_stay_id": substituted.donor_stay_id,
                "donor_subject_id": substituted.donor_subject_id,
                "label": y,
                "recipient_cxr_age": recipient_image_age,
                "donor_original_cxr_age": donor_image_age,
                "absolute_image_age_mismatch_hours": image_age_mismatch,
                "shuffled_probability": shuffled,
            }))
    return CXRShuffleEvaluation(
        observed_probability=observed,
        trials=pd.DataFrame(trial_rows),
        assignments=pd.concat(assignment_frames, ignore_index=True),
    )
