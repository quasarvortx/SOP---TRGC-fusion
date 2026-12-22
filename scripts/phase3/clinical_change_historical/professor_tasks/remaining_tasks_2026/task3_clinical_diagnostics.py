"""Outcome-blind Task 3 clinical-change diagnostics.

No filesystem adapter is provided deliberately: row-level loading must be
performed by an authenticated repository adapter under a future authorization.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .analysis_core.safe_posthoc import clinical_change_quality_audit
from .authorization import VerifiedAuthorization, require_secondary_analysis_scope
from .source_inventory import LoadedInventoryArrays, VerifiedSourceInventory

CLINICAL_VARIABLES = (
    "Diastolic blood pressure", "Fraction inspired oxygen",
    "Glascow coma scale total", "Glucose", "Heart Rate",
    "Mean blood pressure", "Oxygen saturation", "Respiratory rate",
    "Systolic blood pressure", "Temperature",
)
CLINICAL_FEATURE_VERSION = "p4-clinical-change-v1-pending-clinical-approval"
OUTCOME_BLIND_FIELDS = (
    "stay_id", "subject_id", "cxr_age", "clinical_pre_available",
    "clinical_post_available", "clinical_pair_mask", "clinical_signed_raw",
    "clinical_signed_standardized", "clinical_absolute_standardized",
    "clinical_change_magnitude", "clinical_change_coverage",
    "clinical_post_observation_count_raw", "clinical_post_variable_count_raw",
    "clinical_post_observation_count", "clinical_post_variable_count",
    "clinical_change_available", "clinical_vector",
)


def validate_clinical_layout(values: Any, *, atol: float = 1e-6) -> np.ndarray:
    """Validate exact 35-D dependencies without treating missing as zero change."""
    x = np.asarray(values, dtype=float)
    if x.ndim != 2 or x.shape[1] != 35 or not np.isfinite(x).all():
        raise ValueError("clinical input must be finite N x 35")
    signed, absolute, mask = x[:, :10], x[:, 10:20], x[:, 20:30]
    if not np.isin(mask, (0.0, 1.0)).all():
        raise ValueError("pair masks must be binary")
    if not np.allclose(absolute, np.abs(signed), atol=atol, rtol=0):
        raise ValueError("absolute changes do not equal absolute signed changes")
    if not np.allclose(signed * (1.0 - mask), 0.0, atol=atol, rtol=0):
        raise ValueError("unavailable signed changes must be zero-filled")
    count = mask.sum(axis=1)
    expected_magnitude = np.divide(
        absolute.sum(axis=1), count, out=np.zeros(len(x)), where=count > 0
    )
    if not np.allclose(x[:, 30], expected_magnitude, atol=atol, rtol=0):
        raise ValueError("change magnitude dependency failed")
    if not np.allclose(x[:, 31], count / 10.0, atol=atol, rtol=0):
        raise ValueError("coverage dependency failed")
    if not np.isin(x[:, 34], (0.0, 1.0)).all() or not np.array_equal(
        x[:, 34].astype(bool), count > 0
    ):
        raise ValueError("global availability dependency failed")
    return x


def _outcome_blind_audit(
    clinical_35: Any, *, role: str,
    variable_names: Sequence[str] = CLINICAL_VARIABLES,
) -> dict[str, Any]:
    """Pure aggregate helper; private source loading is handled by the adapter."""
    x = validate_clinical_layout(clinical_35)
    result = clinical_change_quality_audit(x[:, :10], x[:, 20:30], variable_names)
    result.update({
        "role": role,
        "feature_version": CLINICAL_FEATURE_VERSION,
        "outcome_columns_loaded": False,
        "gcs_source_status": "absent_in_audited_raw_source_episodes",
    })
    return result


def authenticated_mechanism_diagnostics(
    arrays: Mapping[str, Any], *, role: str, fold: int,
    authorization: VerifiedAuthorization, cache_inventory: VerifiedSourceInventory,
    extreme_standardized_threshold: float = 5.0,
    clipping_threshold: float = 10.0,
) -> dict[str, Any]:
    """Run the repository's exact Task 3 diagnostic schema after authentication.

    Returned content is aggregate-only. Identifiers are consumed solely by the
    upstream validator to count unique subjects and are never returned.
    """
    require_secondary_analysis_scope(
        authorization, operation="clinical_diagnostics", role=role, fold=fold
    )
    if role not in {"fit", "monitor"}:
        raise PermissionError("new mechanism diagnostics are limited to fit/monitor")
    if not isinstance(arrays, Mapping) or set(arrays) != set(OUTCOME_BLIND_FIELDS):
        raise ValueError("outcome-blind field schema mismatch")
    if not isinstance(cache_inventory, VerifiedSourceInventory):
        raise PermissionError("authenticated clinical inventory is required")
    if not isinstance(arrays, LoadedInventoryArrays):
        raise PermissionError("clinical arrays must be loaded by the authenticated inventory")
    if (
        arrays.inventory is not cache_inventory
        or cache_inventory.source_name != "clinical_cache_inventory"
        or cache_inventory.candidate_seal_sha256 != authorization.candidate_seal_sha256
        or arrays.entry.fold != fold or arrays.entry.role != role
        or arrays.entry.seed is not None
    ):
        raise PermissionError("clinical arrays do not match authorized inventory scope")
    from professor_tasks.src.task3_feature_diagnostics import (
        summarize_outcome_blind_features,
    )

    summary = summarize_outcome_blind_features(arrays, role=role, fold=fold)
    signed = np.asarray(arrays["clinical_signed_standardized"], dtype=float)
    mask = np.asarray(arrays["clinical_pair_mask"], dtype=bool)
    clipped_fraction: list[float | None] = []
    extreme_fraction: list[float | None] = []
    near_constant: list[bool | None] = []
    for j in range(10):
        values = signed[mask[:, j], j]
        if not len(values):
            clipped_fraction.append(None); extreme_fraction.append(None); near_constant.append(None)
        else:
            clipped_fraction.append(float(np.mean(np.abs(values) >= clipping_threshold - 1e-7)))
            extreme_fraction.append(float(np.mean(np.abs(values) >= extreme_standardized_threshold)))
            near_constant.append(bool(len(values) >= 30 and np.std(values) <= 1e-8))
    corr = summary["correlations"]["encoded_pearson"]
    redundant = []
    for i in range(35):
        for j in range(i + 1, 35):
            value = corr[i][j]
            if value is not None and abs(value) >= .90:
                redundant.append({"feature_i": i, "feature_j": j, "pearson_r": value})
    physiology = summary["correlations"]["physiology_paired_pearson"]
    bp_pairs = [
        {"variable_i": i, "variable_j": j, "pearson_r": physiology[i][j]}
        for i, j in ((0, 5), (0, 8), (5, 8))
    ]
    summary["mechanism_flags"] = {
        "gcs_total_source_absent": bool(
            summary["variable_availability"][2]["pre_n"] == 0
            and summary["variable_availability"][2]["post_n"] == 0
        ),
        "clipped_fraction": clipped_fraction,
        "extreme_standardized_fraction": extreme_fraction,
        "near_constant_among_observed": near_constant,
        "high_encoded_correlation_pairs": redundant,
        "blood_pressure_pair_correlations": bp_pairs,
        "signed_absolute_correlations": [corr[j][j + 10] for j in range(10)],
        "mechanism_claim": "descriptive_outcome_blind_not_causal",
    }
    return summary


def load_authorized_mechanism_diagnostics(
    *, role: str, fold: int, authorization: VerifiedAuthorization,
    extreme_standardized_threshold: float = 5.0,
    clipping_threshold: float = 10.0,
) -> dict[str, Any]:
    """Authenticate exact disk inventory before opening its private child cache."""
    require_secondary_analysis_scope(
        authorization, operation="clinical_diagnostics", role=role, fold=fold
    )
    inventory = authorization.authenticate_inventory(
        "clinical_diagnostics", "clinical_cache_inventory"
    )
    entry = inventory.require_entry(fold=fold, role=role, seed=None)
    arrays = inventory.load_npz(entry, fields=OUTCOME_BLIND_FIELDS)
    return authenticated_mechanism_diagnostics(
        arrays, role=role, fold=fold, authorization=authorization,
        cache_inventory=inventory,
        extreme_standardized_threshold=extreme_standardized_threshold,
        clipping_threshold=clipping_threshold,
    )
