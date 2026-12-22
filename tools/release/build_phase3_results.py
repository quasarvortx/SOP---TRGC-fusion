"""Build reviewed aggregate-only Phase 3 publication projections.

Evidence JSON is authenticated before parsing. Numeric JSON lexemes are kept as
strings so public CSV output does not silently round source values.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
from typing import Callable, Mapping


_SUPPORTED = {"p12", "p13", "p15", "gate_age", "gate_proxy", "arm_a", "arm_b", "preprocessing"}
_IDENTIFIERS = {"admission_id", "dicom_id", "hadm_id", "patient_id", "stay_id", "study_id", "subject_id"}
_PRIVATE_PATH = re.compile(r"(?i)(?:[a-z]:[\\/]+(?:users|medmodwork)[\\/]|/(?:home|users)/[^/\s]+/)")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _load(path: Path, expected: str) -> dict:
    if _sha256(path) != expected.lower():
        raise ValueError(f"HASH_MISMATCH:{path.name}")
    data = json.loads(path.read_text(encoding="utf-8-sig"), parse_float=str, parse_int=str)
    _privacy_scan(data)
    if not isinstance(data, dict):
        raise ValueError("SCHEMA:root")
    return data


def _privacy_scan(value, key: str | None = None) -> None:
    if key is not None and key.casefold() in _IDENTIFIERS:
        raise ValueError(f"IDENTIFIER_FIELD:{key}")
    if isinstance(value, dict):
        for child_key, child in value.items():
            _privacy_scan(child, str(child_key))
    elif isinstance(value, list):
        for child in value:
            _privacy_scan(child)
    elif isinstance(value, str) and _PRIVATE_PATH.search(value):
        raise ValueError("PRIVATE_PATH")


def _schema(value: dict, expected: set[str], label: str) -> None:
    if set(value) != expected:
        raise ValueError(f"SCHEMA:{label}")


def _csv_text(fields: list[str], rows: list[dict]) -> str:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def _triple(value) -> tuple[str, str, str]:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError("SCHEMA:quantiles")
    return tuple(value)


def _interval(value) -> tuple[str, str]:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError("SCHEMA:interval")
    return value[0], value[1]


def _p12(data: dict) -> dict[str, str]:
    _schema(data, {"status", "conditional_recipient_cluster_inference", "descriptive_assignment_results", "stage", "implementation", "input_reports"}, "p12")
    descriptive = []
    for row in data["descriptive_assignment_results"]:
        allowed = {"support", "condition", "model", "own", "shuffled", "own_advantage"}
        if "conditional_bootstrap" in row:
            allowed.add("conditional_bootstrap")
        _schema(row, allowed, "p12.descriptive")
        shuffled = row["shuffled"]["brier"]
        advantage = row["own_advantage"]["brier"]
        qlo, qmed, qhi = _triple(shuffled["q025_median_q975"])
        alo, amed, ahi = _triple(advantage["q025_median_q975"])
        descriptive.append({
            "support": row["support"], "condition": row["condition"], "model": row["model"],
            "own_brier": row["own"]["brier"], "shuffled_brier_mean": shuffled["mean"],
            "shuffled_brier_sd": shuffled["sd"], "shuffled_brier_q025": qlo,
            "shuffled_brier_median": qmed, "shuffled_brier_q975": qhi,
            "own_advantage_brier_mean": advantage["mean"], "own_advantage_brier_q025": alo,
            "own_advantage_brier_median": amed, "own_advantage_brier_q975": ahi,
        })
    contrasts = []
    for row in data["conditional_recipient_cluster_inference"]:
        _schema(row, {"condition", "contrast", "brier_difference", "ci95", "p", "p_holm"}, "p12.inference")
        low, high = _interval(row["ci95"])
        contrasts.append({**{k: row[k] for k in ("condition", "contrast", "brier_difference")},
                          "ci95_low": low, "ci95_high": high, "p": row["p"], "p_holm": row["p_holm"]})
    return {
        "cxr_substitution_brier.csv": _csv_text(list(descriptive[0]) if descriptive else [], descriptive),
        "substitution_statistical_contrasts.csv": _csv_text(list(contrasts[0]) if contrasts else [], contrasts),
    }


def _p13(data: dict) -> dict[str, str]:
    _schema(data, {"status", "fields", "context_means", "seed_mean_records", "stage", "implementation", "input_reports"}, "p13")
    rows = []
    for record in data["seed_mean_records"]:
        keys = set(record)
        if keys == {"condition", "images", "association", "estimate", "bootstrap"}:
            for method in ("pearson", "spearman"):
                boot = record["bootstrap"][method]
                low, _, high = _triple(boot["q025_median_q975"])
                rows.append({"record_type": "association", "condition": record["condition"],
                             "images": record["images"], "field": record["association"], "method": method,
                             "estimate": record["estimate"][method], "ci95_low": low, "ci95_high": high,
                             "estimable": boot["estimable"]})
        elif keys == {"condition", "paired_mean_changes"}:
            for field, estimate in record["paired_mean_changes"].items():
                low, high = _interval(estimate["ci95"])
                rows.append({"record_type": "paired_mean_change", "condition": record["condition"],
                             "images": "own_minus_substituted", "field": field, "method": "subject_cluster_bootstrap",
                             "estimate": estimate["delta"], "ci95_low": low, "ci95_high": high, "estimable": ""})
        elif keys != {"histogram_counts", "histogram_edges", "condition", "images", "stratum", "field", "distribution", "fraction_near_zero", "fraction_near_one", "association_with_brier_gain", "association_with_absolute_error"}:
            raise ValueError("SCHEMA:p13.record")
    return {"reliability_mechanism.csv": _csv_text(list(rows[0]) if rows else [], rows)}


def _p15(data: dict) -> dict[str, str]:
    _schema(data, {"status", "subgroups", "interactions", "unavailable", "stage", "implementation", "input_reports"}, "p15")
    fields = ["record_type", "comparator", "stratum", "status", "stays", "subjects", "deaths",
              "safe_trcg_brier", "comparator_brier", "brier_effect", "ci95_low", "ci95_high",
              "p", "p_holm", "improved", "worsened", "tied"]
    rows = []
    for record in data["subgroups"]:
        if set(record) == {"comparator", "stratum", "status"}:
            rows.append({field: record.get(field, "") for field in fields} | {"record_type": "subgroup"})
            continue
        _schema(record, {"comparator", "stratum", "other_metric_gain_bootstrap", "stays", "subjects", "deaths", "metrics", "brier_gain", "ci95", "improved", "worsened", "tied"}, "p15.subgroup")
        stays, subjects, deaths = map(int, (record["stays"], record["subjects"], record["deaths"]))
        if subjects < 30 or deaths < 10 or stays - deaths < 10:
            raise ValueError("SPARSE_CELL")
        low, high = _interval(record["ci95"])
        comparator = record["comparator"]
        row = {field: "" for field in fields}
        row.update(record_type="subgroup", comparator=comparator, stratum=record["stratum"], status="REPORTED",
                   stays=record["stays"], subjects=record["subjects"], deaths=record["deaths"],
                   safe_trcg_brier=record["metrics"]["safe_trcg"]["brier"],
                   comparator_brier=record["metrics"][comparator]["brier"], brier_effect=record["brier_gain"],
                   ci95_low=low, ci95_high=high, improved=record["improved"], worsened=record["worsened"], tied=record["tied"])
        rows.append(row)
    for record in data["interactions"]:
        _schema(record, {"comparator", "stratum", "brier_interaction", "ci95", "p", "p_holm"}, "p15.interaction")
        low, high = _interval(record["ci95"])
        row = {field: "" for field in fields}
        row.update(record_type="interaction", comparator=record["comparator"], stratum=record["stratum"],
                   status="REPORTED", brier_effect=record["brier_interaction"], ci95_low=low, ci95_high=high,
                   p=record["p"], p_holm=record["p_holm"])
        rows.append(row)
    return {"subgroup_aggregate_results.csv": _csv_text(fields, rows)}


def _association(data: dict, *, proxy: bool) -> dict[str, str]:
    age_keys = {"status", "aggregate_only", "scope", "source_sha256", "score_sha256", "p13_sha256", "pooled_sha256", "verified_shards", "training", "model_forward", "clinical_episode_reads", "valid_stays", "unique_subjects", "excluded_invalid_anchors", "seed_aggregation", "field_order", "method_order", "bootstrap_replicates", "bootstrap_seed", "bootstrap_cluster_method", "multiple_testing_family", "associations", "fold_seed_descriptive", "age_bins", "exploratory_gate_vs_substitution_brier_deterioration", "clinical_change_proxy_status"}
    proxy_keys = {"status", "aggregate_only", "training", "model_forward", "labels_read", "scope", "study", "definition", "variables", "valid_anchors", "included_stays", "unique_subjects", "excluded_no_paired_variable", "by_fold", "association_seed_aggregation", "bootstrap_replicates", "bootstrap_cluster_method", "multiple_testing_family", "associations", "context_spearman_descriptive", "partial_rank_age_paired_count_fold_adjusted_descriptive", "limitations"}
    _schema(data, proxy_keys if proxy else age_keys, "gate_proxy" if proxy else "gate_age")
    rows = []
    for record in data["associations"]:
        _schema(record, {"field", "method", "estimate", "ci95", "centered_bootstrap_p", "valid_draws", "holm_p"}, "gate.association")
        low, high = _interval(record["ci95"])
        rows.append({"field": record["field"], "method": record["method"], "estimate": record["estimate"],
                     "ci95_low": low, "ci95_high": high, "centered_bootstrap_p": record["centered_bootstrap_p"],
                     "valid_draws": record["valid_draws"], "holm_p": record["holm_p"]})
    return {("gate_proxy_associations.csv" if proxy else "gate_age_associations.csv"): _csv_text(list(rows[0]), rows)}


def _arm(data: dict, arm: str) -> dict[str, str]:
    prefix = f"arm_{arm}"
    _schema(data, {"aggregate_only", f"{prefix}_outer_sha256", f"{prefix}_prediction_sha256", "bootstrap", "calibration_refit", "comparisons", "cxr_calibrated_probability_max_abs_difference", "cxr_raw_probability_max_abs_difference", "historical_holdout_access", "inference", "limitations", "metric_parity_checks", "metric_source_sha256", "population", "reference_outer_sha256", "reference_prediction_sha256", "runner_sha256", "scope", "status", "training"}, prefix)
    effect = f"{prefix}_minus_comparator"
    rows = []
    for record in data["comparisons"]:
        _schema(record, {effect, "ci95_percentile_unadjusted", "family", "metric", "model_a", "model_b", "p_centered_bootstrap_two_sided_approx", "p_holm_family", "p_holm_joint_76"}, f"{prefix}.comparison")
        low, high = _interval(record["ci95_percentile_unadjusted"])
        rows.append({"family": record["family"], "model_a": record["model_a"], "model_b": record["model_b"],
                     "metric": record["metric"], "difference": record[effect], "ci95_low": low, "ci95_high": high,
                     "p_centered_bootstrap_two_sided_approx": record["p_centered_bootstrap_two_sided_approx"],
                     "p_holm_family": record["p_holm_family"], "p_holm_joint_76": record["p_holm_joint_76"]})
    return {f"arm_{arm}_sensitivity.csv": _csv_text(list(rows[0]) if rows else [], rows)}


def _preprocessing(data: dict) -> dict[str, str]:
    _schema(data, {"status", "aggregate_only", "views", "fio2_upstream", "fio2_post_pivot", "fio2_magnitude_sensitivity", "conflicts", "top_cross_item_signatures", "limitations"}, "preprocessing")
    rows = []
    for view, record in data["views"].items():
        for metric in ("conflict_groups", "removed_cells"):
            rows.append({"section": "view", "scope": view, "metric": metric, "value": record[metric]})
    for section in ("fio2_upstream", "fio2_post_pivot", "fio2_magnitude_sensitivity", "conflicts"):
        for metric, value in data[section].items():
            rows.append({"section": section, "scope": "all_reviewed_views", "metric": metric, "value": value})
    return {"preprocessing_audit_summary.csv": _csv_text(["section", "scope", "metric", "value"], rows)}


_PROJECTORS: dict[str, Callable[[dict], dict[str, str]]] = {
    "p12": _p12, "p13": _p13, "p15": _p15,
    "gate_age": lambda value: _association(value, proxy=False),
    "gate_proxy": lambda value: _association(value, proxy=True),
    "arm_a": lambda value: _arm(value, "a"),
    "arm_b": lambda value: _arm(value, "b"),
    "preprocessing": _preprocessing,
}


def build_projection(evidence_paths: Mapping[str, Path], output_dir: Path,
                     expected_sha256: Mapping[str, str]) -> list[Path]:
    """Authenticate evidence and write only reviewed aggregate projections."""

    if not evidence_paths or set(evidence_paths) != set(expected_sha256):
        raise ValueError("EVIDENCE_HASH_KEY_MISMATCH")
    if not set(evidence_paths) <= _SUPPORTED:
        raise ValueError("UNSUPPORTED_EVIDENCE")
    rendered: dict[str, str] = {}
    provenance = []
    for name in sorted(evidence_paths):
        path = Path(evidence_paths[name]).resolve(strict=True)
        digest = expected_sha256[name].lower()
        data = _load(path, digest)
        for filename, content in _PROJECTORS[name](data).items():
            if filename in rendered:
                raise ValueError(f"DUPLICATE_OUTPUT:{filename}")
            rendered[filename] = content
        provenance.append({"evidence_key": name, "source_filename": path.name, "source_sha256": digest})
    rendered["version_registry.json"] = json.dumps({
        "artifact_type": "SAFETRCG_PUBLIC_EXPERIMENT_VERSION_REGISTRY_V1",
        "reference": "recording-time-corrected; folds 2/3/4; seeds 42/43/44; clinical-change conditioning disabled",
        "arm_a": "independent measurement-correction sensitivity",
        "arm_b": "independent same-subject-negative-masking sensitivity",
        "arm_c": "blocked_not_executed; no effect estimate",
        "policy_v2": "synthetic candidate only; not evaluated reference",
    }, indent=2, sort_keys=True) + "\n"
    rendered["provenance.json"] = json.dumps({
        "artifact_type": "SAFETRCG_PHASE3_PUBLIC_PROJECTION_PROVENANCE_V1",
        "aggregate_only": True,
        "numeric_rounding": False,
        "arm_c_performance_output": False,
        "inputs": provenance,
    }, indent=2, sort_keys=True) + "\n"

    output_dir = Path(output_dir)
    destinations = [output_dir / name for name in sorted(rendered)]
    if any(path.exists() for path in destinations):
        raise FileExistsError("projection output already exists")
    output_dir.mkdir(parents=True, exist_ok=True)
    for path in destinations:
        with path.open("x", encoding="utf-8", newline="") as stream:
            stream.write(rendered[path.name])
    return destinations


def _key_values(values: list[str], label: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"{label} must use KEY=VALUE")
        key, item = value.split("=", 1)
        if not key or not item or key in parsed:
            raise ValueError(f"invalid or duplicate {label}: {key!r}")
        parsed[key] = item
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", action="append", default=[], metavar="KEY=PATH")
    parser.add_argument("--sha256", action="append", default=[], metavar="KEY=DIGEST")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    paths = {key: Path(value) for key, value in _key_values(args.evidence, "evidence").items()}
    hashes = _key_values(args.sha256, "sha256")
    for path in build_projection(paths, args.output_dir, hashes):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
