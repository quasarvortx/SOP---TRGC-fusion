"""Exact-timestamp cohort repairs for the post-P1 pipeline."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


OBSERVATION_HOURS = 48.0
REQUIRED_STAY_COLUMNS = {
    "stay_id", "subject_id", "intime", "outtime", "dischtime",
    "deathtime", "dod", "mortality_inhospital",
}


def _timestamp(value: Any) -> pd.Timestamp | pd.NaT:
    return pd.to_datetime(value, errors="coerce")


def classify_outcome(
    *,
    intime: Any,
    outtime: Any,
    dischtime: Any,
    deathtime: Any,
    dod_raw: Any,
    source_label: int,
    cutoff_hours: float = OBSERVATION_HOURS,
) -> dict[str, Any]:
    """Classify prospective eligibility without inventing event times.

    Precise ICU, discharge, and death timestamps are ordered against the
    prediction time. MIMIC ``dod`` is date-only and is therefore audit evidence,
    never silently promoted to a midnight death timestamp.
    """
    parsed = {
        "intime": _timestamp(intime),
        "outtime": _timestamp(outtime),
        "dischtime": _timestamp(dischtime),
        "deathtime": _timestamp(deathtime),
    }
    ambiguities: list[str] = []
    exclusions: list[str] = []
    blocking_ambiguity = False

    for name in ("intime", "outtime", "dischtime"):
        if pd.isna(parsed[name]):
            ambiguities.append(f"missing_{name}")
            blocking_ambiguity = True

    prediction_time = (
        parsed["intime"] + pd.Timedelta(hours=float(cutoff_hours))
        if not pd.isna(parsed["intime"])
        else pd.NaT
    )
    if not pd.isna(prediction_time):
        for name in ("outtime", "dischtime", "deathtime"):
            value = parsed[name]
            if not pd.isna(value) and value <= prediction_time:
                exclusions.append(f"{name}_at_or_before_prediction")

        if not pd.isna(parsed["outtime"]) and parsed["outtime"] < parsed["intime"]:
            ambiguities.append("icu_outtime_before_intime")
            blocking_ambiguity = True
        if not pd.isna(parsed["dischtime"]) and parsed["dischtime"] < parsed["intime"]:
            ambiguities.append("hospital_discharge_before_icu_intime")
        if (
            not pd.isna(parsed["outtime"])
            and not pd.isna(parsed["dischtime"])
            and parsed["outtime"] > parsed["dischtime"]
        ):
            ambiguities.append("icu_outtime_after_hospital_discharge")
        if (
            not pd.isna(parsed["deathtime"])
            and not pd.isna(parsed["dischtime"])
            and parsed["deathtime"] > parsed["dischtime"]
        ):
            ambiguities.append("death_after_hospital_discharge")

        if pd.isna(parsed["deathtime"]) and not pd.isna(dod_raw):
            dod_date = _timestamp(dod_raw)
            if not pd.isna(dod_date) and dod_date.date() <= prediction_time.date():
                ambiguities.append("date_only_dod_not_orderable_at_prediction")

    return {
        "eligible": not exclusions and not blocking_ambiguity,
        "prediction_time": prediction_time,
        "exclusion_reasons": exclusions,
        "ambiguities": ambiguities,
    }


def repair_manifest(
    historical_manifest: pd.DataFrame,
    all_stays: pd.DataFrame,
    *,
    cutoff_hours: float = OBSERVATION_HOURS,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Return repaired manifest, excluded/ambiguous rows, and an audit summary."""
    manifest = historical_manifest.copy()
    stays = all_stays.copy()
    missing = REQUIRED_STAY_COLUMNS - set(stays.columns)
    if missing:
        raise ValueError(f"all_stays is missing columns: {sorted(missing)}")
    required_manifest = {
        "stay_id", "subject_id", "split", "label", "icu_intime",
        "cxr_datetime", "ehr_path", "cxr_path",
    }
    missing = required_manifest - set(manifest.columns)
    if missing:
        raise ValueError(f"manifest is missing columns: {sorted(missing)}")

    for frame in (manifest, stays):
        frame["stay_id"] = frame["stay_id"].astype(str)
        frame["subject_id"] = frame["subject_id"].astype(str)
    if manifest.stay_id.duplicated().any() or stays.stay_id.duplicated().any():
        raise ValueError("stay_id must be unique in both cohort sources")

    source = stays[list(REQUIRED_STAY_COLUMNS)].rename(
        columns={"subject_id": "source_subject_id", "intime": "source_intime"}
    )
    joined = manifest.merge(source, on="stay_id", how="left", validate="one_to_one")
    if joined.source_subject_id.isna().any():
        raise ValueError("at least one manifest stay is absent from all_stays")
    if not joined.subject_id.astype(str).eq(joined.source_subject_id.astype(str)).all():
        raise ValueError("source subject_id differs from manifest")

    labels = pd.to_numeric(joined.label, errors="coerce")
    source_labels = pd.to_numeric(joined.mortality_inhospital, errors="coerce")
    label_mismatch = labels.isna() | source_labels.isna() | labels.ne(source_labels)
    if label_mismatch.any():
        bad = joined.loc[label_mismatch, "stay_id"].head(5).tolist()
        raise ValueError(f"label lineage mismatch for stays: {bad}")

    manifest_intime = pd.to_datetime(joined.icu_intime, errors="coerce")
    source_intime = pd.to_datetime(joined.source_intime, errors="coerce")
    if not manifest_intime.eq(source_intime).all():
        raise ValueError("source ICU admission differs from manifest")
    cxr_time = pd.to_datetime(joined.cxr_datetime, errors="coerce")
    exact_cxr_hour = (cxr_time - source_intime).dt.total_seconds() / 3600.0
    cxr_valid = exact_cxr_hour.notna() & exact_cxr_hour.between(0.0, cutoff_hours, inclusive="both")

    decisions = []
    for row in joined.itertuples(index=False):
        decisions.append(classify_outcome(
            intime=row.source_intime,
            outtime=row.outtime,
            dischtime=row.dischtime,
            deathtime=row.deathtime,
            dod_raw=row.dod,
            source_label=int(row.mortality_inhospital),
            cutoff_hours=cutoff_hours,
        ))
    decision = pd.DataFrame(decisions, index=joined.index)
    joined["prediction_time"] = decision.prediction_time
    joined["outcome_eligible"] = decision.eligible.astype(bool)
    joined["exclusion_reasons"] = decision.exclusion_reasons.map(";".join)
    joined["ambiguities"] = decision.ambiguities.map(";".join)
    joined.loc[~cxr_valid, "exclusion_reasons"] = joined.loc[
        ~cxr_valid, "exclusion_reasons"
    ].map(lambda value: ";".join(filter(None, (value, "cxr_outside_exact_window"))))
    joined["eligible"] = joined.outcome_eligible & cxr_valid

    repaired = manifest.loc[joined.eligible].copy().reset_index(drop=True)
    repaired["icu_intime"] = source_intime.loc[joined.eligible].astype(str).to_numpy()
    repaired["cxr_hour"] = exact_cxr_hour.loc[joined.eligible].astype(float).to_numpy()
    repaired["prediction_hour"] = float(cutoff_hours)
    repaired["cxr_age"] = float(cutoff_hours) - repaired.cxr_hour
    repaired["label"] = source_labels.loc[joined.eligible].astype(int).to_numpy()

    if repaired.groupby("subject_id").split.nunique().max() > 1:
        raise ValueError("subject leakage across repaired splits")
    if repaired.stay_id.duplicated().any():
        raise ValueError("duplicate stay in repaired cohort")

    audit_rows = joined.loc[~joined.eligible | joined.ambiguities.ne("")].copy()
    exclusions = audit_rows[[
        "stay_id", "subject_id", "split", "label", "source_intime", "prediction_time",
        "outtime", "dischtime", "deathtime", "dod", "eligible",
        "exclusion_reasons", "ambiguities",
    ]].reset_index(drop=True)
    audit = {
        "historical_stays": int(len(manifest)),
        "corrected_stays": int(len(repaired)),
        "excluded_stays": int((~joined.eligible).sum()),
        "excluded_at_or_before_prediction": int(joined.exclusion_reasons.str.contains(
            "_at_or_before_prediction", regex=False
        ).sum()),
        "exact_cxr_exclusions": int((~cxr_valid).sum()),
        "ambiguous_rows": int(joined.ambiguities.ne("").sum()),
        "label_mismatches": 0,
        "by_split": repaired.groupby("split").agg(
            stays=("stay_id", "size"), subjects=("subject_id", "nunique"), deaths=("label", "sum")
        ).astype(int).to_dict("index"),
    }
    return repaired, exclusions, audit
