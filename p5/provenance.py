"""P5-only upstream provenance contracts that reject legacy supervision leakage."""
from __future__ import annotations

from typing import Any, Iterable, Mapping

from p5.hashing import ordered_string_hash
from p5.splitting import FourRoleSplit, PROTOCOL_VERSION


def _ordered(values: Iterable[Any]) -> list[str]:
    return sorted({str(value) for value in values})


def build_upstream_provenance(
    split: FourRoleSplit,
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
        "component": str(component),
        "fitted_subject_ids": fitted,
        "fitted_subject_hash": ordered_string_hash(fitted),
        "label_trained_subject_ids": labelled,
        "label_trained_subject_hash": ordered_string_hash(labelled),
        "selection_subject_ids": selected,
        "selection_subject_hash": ordered_string_hash(selected),
        "initialization": dict(initialization),
        "source_partition": "corrected_p1r_train_only",
        "historical_validation_accessed": False,
        "historical_test_accessed": False,
    }


def assert_upstream_provenance(
    provenance: Mapping[str, Any],
    split: FourRoleSplit,
    *,
    component: str,
    supervised: bool,
) -> None:
    if provenance.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError("P3/P4 checkpoint/cache reuse or incompatible P5 protocol")
    if provenance.get("split_fingerprint") != split.fingerprint:
        raise ValueError("P5 upstream split fingerprint mismatch")
    if provenance.get("ledger_sha256") != split.ledger_sha256:
        raise ValueError("P5 upstream examined-fold ledger hash mismatch")
    if provenance.get("component") != component:
        raise ValueError("P5 upstream component mismatch")
    if provenance.get("source_partition") != "corrected_p1r_train_only":
        raise ValueError("P5 upstream source is not corrected P1R training only")
    if provenance.get("historical_validation_accessed") is not False or provenance.get(
        "historical_test_accessed"
    ) is not False:
        raise ValueError("P5 upstream provenance permits historical evaluation access")

    fitted = _ordered(provenance.get("fitted_subject_ids", ()))
    labelled = _ordered(provenance.get("label_trained_subject_ids", ()))
    selected = _ordered(provenance.get("selection_subject_ids", ()))
    for name, values in (
        ("fitted", fitted), ("label-trained", labelled), ("selection", selected),
    ):
        if ordered_string_hash(values) != provenance.get(f"{name.replace('-', '_')}_subject_hash"):
            raise ValueError(f"P5 upstream {name} subject hash mismatch")

    outer = set(split.subjects("outer_evaluation"))
    if outer & (set(fitted) | set(labelled) | set(selected)):
        raise ValueError("P5 upstream has outer-evaluation-subject overlap")
    fit = set(split.subjects("fit"))
    monitor = set(split.subjects("monitor"))
    if not set(fitted).issubset(fit) or not set(labelled).issubset(fit):
        raise ValueError("P5 upstream fitting or label training is not fit-only")
    if not set(selected).issubset(monitor):
        raise ValueError("P5 checkpoint selection is not monitor-only")
    if supervised and not labelled:
        raise ValueError("P5 supervised component has no label-trained subjects")

    initialization = provenance.get("initialization")
    if not isinstance(initialization, Mapping):
        raise ValueError("P5 upstream initialization provenance is missing")
    if initialization.get("patient_overlap") != "none" or initialization.get(
        "uses_outer_evaluation_labels"
    ) is not False:
        raise ValueError("P5 initialization may overlap outer-evaluation subjects")
    kind = initialization.get("kind")
    if kind not in {"random", "imagenet_resnet34", "p5_fit_only"}:
        raise ValueError("P5 initialization kind is not permitted")
    if kind == "imagenet_resnet34":
        expected_url = "https://download.pytorch.org/models/resnet34-b627a593.pth"
        if initialization.get("source_url") != expected_url or not str(
            initialization.get("source_sha256", "")
        ).startswith("b627a593"):
            raise ValueError("P5 ImageNet initialization provenance is not verified")

