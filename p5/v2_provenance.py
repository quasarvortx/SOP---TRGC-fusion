"""Upstream provenance bound to the repaired P5 historical outer assignment."""

from __future__ import annotations

from typing import Any, Iterable, Mapping

from p5.hashing import ordered_string_hash
from p5.v2_splitting import PROTOCOL_VERSION, V2FourRoleSplit


def _ordered(values: Iterable[Any]) -> list[str]:
    return sorted({str(value) for value in values})


def build_v2_upstream_provenance(
    split: V2FourRoleSplit,
    *,
    component: str,
    fitted_subject_ids: Iterable[Any],
    label_trained_subject_ids: Iterable[Any],
    selection_subject_ids: Iterable[Any],
    initialization: Mapping[str, Any],
) -> dict[str, Any]:
    fitted = _ordered(fitted_subject_ids)
    labelled = _ordered(label_trained_subject_ids)
    selected = _ordered(selection_subject_ids)
    return {
        "protocol_version": PROTOCOL_VERSION,
        "split_fingerprint": split.fingerprint,
        "ledger_sha256": split.ledger_sha256,
        "outer_assignment_sha256": split.outer_assignment_sha256,
        "ordered_source_rows_sha256": split.ordered_source_rows_sha256,
        "historical_outer_seed": split.settings["historical_outer_seed"],
        "inner_role_seed": split.settings["inner_role_seed"],
        "outer_fold": split.settings["outer_fold"],
        "component": str(component),
        "fitted_subject_ids": fitted,
        "fitted_subject_hash": ordered_string_hash(fitted),
        "label_trained_subject_ids": labelled,
        "label_trained_subject_hash": ordered_string_hash(labelled),
        "selection_subject_ids": selected,
        "selection_subject_hash": ordered_string_hash(selected),
        "initialization": dict(initialization),
        "source_partition": "corrected_p1r_train_only_historical_outer_v1",
        "historical_validation_accessed": False,
        "historical_test_accessed": False,
    }


def assert_v2_upstream_provenance(
    provenance: Mapping[str, Any],
    split: V2FourRoleSplit,
    *,
    component: str,
    supervised: bool,
) -> None:
    required = {
        "protocol_version": PROTOCOL_VERSION,
        "split_fingerprint": split.fingerprint,
        "ledger_sha256": split.ledger_sha256,
        "outer_assignment_sha256": split.outer_assignment_sha256,
        "ordered_source_rows_sha256": split.ordered_source_rows_sha256,
        "historical_outer_seed": split.settings["historical_outer_seed"],
        "inner_role_seed": split.settings["inner_role_seed"],
        "outer_fold": split.settings["outer_fold"],
        "component": component,
        "source_partition": "corrected_p1r_train_only_historical_outer_v1",
    }
    for name, expected in required.items():
        if provenance.get(name) != expected:
            label = "outer assignment" if name == "outer_assignment_sha256" else name.replace("_", " ")
            raise ValueError(f"P5 v2 upstream {label} mismatch")
    if provenance.get("historical_validation_accessed") is not False or provenance.get(
        "historical_test_accessed"
    ) is not False:
        raise ValueError("P5 v2 upstream provenance permits historical evaluation access")

    fitted = _ordered(provenance.get("fitted_subject_ids", ()))
    labelled = _ordered(provenance.get("label_trained_subject_ids", ()))
    selected = _ordered(provenance.get("selection_subject_ids", ()))
    for name, values in (("fitted", fitted), ("label_trained", labelled), ("selection", selected)):
        if provenance.get(f"{name}_subject_hash") != ordered_string_hash(values):
            raise ValueError(f"P5 v2 upstream {name} subject hash mismatch")
    outer = set(split.subjects("outer_evaluation"))
    if outer & (set(fitted) | set(labelled) | set(selected)):
        raise ValueError("P5 v2 upstream has outer-evaluation-subject overlap")
    if not set(fitted).issubset(split.subjects("fit")) or not set(labelled).issubset(
        split.subjects("fit")
    ):
        raise ValueError("P5 v2 upstream fitting or supervision is not fit-only")
    if not set(selected).issubset(split.subjects("monitor")):
        raise ValueError("P5 v2 upstream checkpoint selection is not monitor-only")
    if supervised and not labelled:
        raise ValueError("P5 v2 supervised component has no label-trained subjects")

    initialization = provenance.get("initialization")
    if not isinstance(initialization, Mapping):
        raise ValueError("P5 v2 upstream initialization provenance is missing")
    if initialization.get("patient_overlap") != "none" or initialization.get(
        "uses_outer_evaluation_labels"
    ) is not False:
        raise ValueError("P5 v2 initialization may overlap outer-evaluation subjects")
    kind = initialization.get("kind")
    if kind not in {"random", "imagenet_resnet34", "p5_fit_only"}:
        raise ValueError("P5 v2 initialization kind is not permitted")
    if kind == "imagenet_resnet34":
        if initialization.get("source_url") != (
            "https://download.pytorch.org/models/resnet34-b627a593.pth"
        ) or not str(initialization.get("source_sha256", "")).startswith("b627a593"):
            raise ValueError("P5 v2 ImageNet initialization provenance is not verified")

