"""Fixed-bin calibration summaries and plotting; never fits a calibrator."""
from __future__ import annotations

import io
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .analysis_core.safe_posthoc import calibration_summary
from .authorization import VerifiedAuthorization, require_secondary_analysis_scope
from .task4_case_strata import align_and_average_seed_predictions


def calibration_payload(labels: Any, prediction_sets: Mapping[str, Any]) -> dict[str, Any]:
    if not prediction_sets or any(name not in {"raw", "calibrated"} for name in prediction_sets):
        raise ValueError("prediction sets must be raw and/or calibrated")
    edges = np.linspace(0.0, 1.0, 11)
    return {name: calibration_summary(labels, values, edges=edges)
            for name, values in prediction_sets.items()}


def plot_calibration(
    summary: Mapping[str, Any], destination: Path, *, model: str,
    prediction_type: str,
    authorization: VerifiedAuthorization, publication_root: Path,
) -> None:
    """Publish a validated aggregate PNG using exclusive creation."""
    require_secondary_analysis_scope(
        authorization, operation="p5_calibration_readonly", role="outer_evaluation",
        model=model, prediction_type=prediction_type,
    )
    validate_calibration_export(
        {prediction_type: summary}, expected_prediction_sets=(prediction_type,)
    )
    destination = Path(destination).resolve()
    root = Path(publication_root).resolve()
    if authorization.publication_root is None or root != Path(authorization.publication_root):
        raise PermissionError("publication destination root is not authorization-bound")
    try:
        destination.relative_to(root)
    except ValueError as exc:
        raise PermissionError("publication destination is outside approved root") from exc
    if destination.suffix.lower() != ".png":
        raise ValueError("calibration figure destination must be PNG")
    if not destination.parent.is_dir() or destination.parent.is_symlink():
        raise ValueError("publication destination parent does not exist")
    points = [(b["mean_predicted"], b["observed_event_rate"])
              for b in summary["bins"] if not b["suppressed"]]
    title = f"Calibration: {model} ({prediction_type})"
    buffer = io.BytesIO()
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        _plot_calibration_pillow(points, buffer, title=title)
    else:
        fig, ax = plt.subplots(figsize=(6, 6), dpi=200)
        ax.plot([0, 1], [0, 1], "--", color="0.5", label="ideal")
        if points:
            x, y = zip(*points)
            ax.plot(x, y, "o-", label="model")
        ax.set(xlabel="Mean predicted risk", ylabel="Observed event frequency",
               xlim=(0, 1), ylim=(0, 1), title=title)
        ax.legend()
        fig.tight_layout()
        fig.savefig(buffer, format="png")
        plt.close(fig)
    with destination.open("xb") as stream:
        stream.write(buffer.getvalue())


def _plot_calibration_pillow(
    points: list[tuple[float, float]], destination: io.BytesIO, *, title: str,
) -> None:
    """Dependency-light aggregate renderer used when Matplotlib is unavailable."""
    from PIL import Image, ImageDraw, ImageFont

    size, margin = 1200, 150
    image = Image.new("RGB", (size, size), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=24)
    left, top, right, bottom = margin, margin, size - margin, size - margin
    draw.rectangle((left, top, right, bottom), outline="black", width=4)
    draw.line((left, bottom, right, top), fill=(130, 130, 130), width=4)

    def xy(point: tuple[float, float]) -> tuple[int, int]:
        x, y = point
        return (round(left + x * (right - left)), round(bottom - y * (bottom - top)))

    if len(points) > 1:
        draw.line([xy(point) for point in points], fill=(20, 90, 170), width=6)
    for point in points:
        x, y = xy(point)
        draw.ellipse((x - 9, y - 9, x + 9, y + 9), fill=(20, 90, 170))
    draw.text((left, 55), title, fill="black", font=font)
    draw.text((size // 2 - 120, size - 90), "Mean predicted risk", fill="black", font=font)
    draw.text((20, top - 45), "Observed event frequency", fill="black", font=font)
    image.save(destination, format="PNG", optimize=True)


def require_supported_missing_cxr_pathway(model_contract: Mapping[str, Any]) -> bool:
    if not (
        model_contract.get("supports_missing_cxr") is True
        and model_contract.get("missing_cxr_indicator") is True
        and model_contract.get("trained_fallback") == "ehr_only"
    ):
        raise PermissionError(
            "trained missing-modality indicator and EHR-only fallback are required"
        )
    return True


def validate_calibration_export(
    payload: Mapping[str, Any], *,
    expected_prediction_sets: Sequence[str] = ("raw", "calibrated"),
) -> bool:
    """Validate a fixed recursive aggregate schema before publication."""
    expected = tuple(expected_prediction_sets)
    if (
        not isinstance(payload, Mapping) or set(payload) != set(expected)
        or len(expected) != len(set(expected))
        or any(name not in {"raw", "calibrated"} for name in expected)
    ):
        raise ValueError("calibration export schema mismatch")
    summary_fields = {
        "n_stays", "brier", "ece_fixed_bin", "ece_not_a_hypothesis_test",
        "bins", "suppressed_bins",
    }
    common_bin = {"bin_index", "left", "right", "suppressed"}
    full_bin = common_bin | {
        "n_stays", "mean_predicted", "observed_event_rate", "n_events",
    }
    for name in expected:
        summary = payload[name]
        if not isinstance(summary, Mapping) or set(summary) != summary_fields:
            raise ValueError("calibration summary schema mismatch")
        if type(summary["n_stays"]) is not int or summary["n_stays"] < 0:
            raise ValueError("calibration count range is invalid")
        for metric in ("brier", "ece_fixed_bin"):
            value = summary[metric]
            if not isinstance(value, (int, float)) or not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("calibration metric range is invalid")
        if summary["ece_not_a_hypothesis_test"] is not True:
            raise ValueError("calibration interpretation flag is invalid")
        bins = summary["bins"]
        if not isinstance(bins, list) or len(bins) != 10:
            raise ValueError("calibration export requires ten fixed bins")
        suppressed = 0
        total = 0
        for index, row in enumerate(bins):
            if not isinstance(row, Mapping) or row.get("suppressed") not in {True, False}:
                raise ValueError("calibration bin schema mismatch")
            if row.get("bin_index") != index:
                raise ValueError("calibration bin schema mismatch")
            left, right = row.get("left"), row.get("right")
            if not (
                isinstance(left, (int, float)) and isinstance(right, (int, float))
                and np.isclose(left, index / 10, atol=1e-12)
                and np.isclose(right, (index + 1) / 10, atol=1e-12)
            ):
                raise ValueError("calibration bin boundaries mismatch")
            if row["suppressed"]:
                suppressed += 1
                if set(row) != common_bin:
                    raise ValueError("suppressed calibration bin exposes statistics")
                continue
            if set(row) != full_bin:
                raise ValueError("calibration bin schema mismatch")
            n_stays, n_events = row["n_stays"], row["n_events"]
            if (
                type(n_stays) is not int or type(n_events) is not int
                or n_stays < 30 or n_events < 10 or n_stays - n_events < 10
            ):
                raise ValueError("calibration bin privacy thresholds violated")
            for metric in ("mean_predicted", "observed_event_rate"):
                value = row[metric]
                if not isinstance(value, (int, float)) or not np.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError("calibration bin numeric range is invalid")
            total += n_stays
        if type(summary["suppressed_bins"]) is not int or summary["suppressed_bins"] != suppressed:
            raise ValueError("calibration suppressed-bin count mismatch")
        if total > summary["n_stays"]:
            raise ValueError("calibration bin counts exceed total")
    return True


def prepare_p5_calibration_inputs(
    plan: Any, runs: list[Any], *, models: tuple[str, ...],
    authorization: VerifiedAuthorization, expected_p5_evaluation_sha256: str,
) -> dict[str, Any]:
    """Seed-average authenticated raw/calibrated P5 runs without mixing types."""
    require_secondary_analysis_scope(
        authorization, operation="p5_calibration_readonly", role="outer_evaluation"
    )
    if not models or len(models) != len(set(models)):
        raise ValueError("calibration model selection is invalid")
    plan_models = tuple(str(x) for x in plan.models)
    scope = authorization.operation_scopes["p5_calibration_readonly"]
    folds = tuple(int(x) for x in plan.folds)
    seeds = tuple(int(x) for x in plan.seeds)
    if folds != tuple(scope["folds"]) or seeds != tuple(scope["seeds"]):
        raise PermissionError("P5 calibration fold/seed schedule is outside approved scope")
    if tuple(models) != tuple(scope["models"]):
        raise PermissionError("calibration model selection differs from approved scope")
    if any(model not in plan_models for model in models):
        raise ValueError("calibration model is outside the P5 schedule")
    protocol_seal = str(plan.protocol_seal_sha256)
    if (
        authorization.binding("p5_calibration_readonly", "p5_protocol_seal_sha256") != protocol_seal
        or authorization.binding("p5_calibration_readonly", "p5_evaluation_sha256") != expected_p5_evaluation_sha256
    ):
        raise PermissionError("calibration provenance binding mismatch")
    for fold in folds:
        for seed in seeds:
            for model in models:
                for prediction_type in ("raw", "calibrated"):
                    require_secondary_analysis_scope(
                        authorization, operation="p5_calibration_readonly",
                        role="outer_evaluation", fold=fold, seed=seed,
                        model=model, prediction_type=prediction_type,
                    )
    expected = {(f, s, m) for f in folds for s in seeds for m in plan_models}
    indexed = {(int(r.fold), int(r.seed), str(r.model)): r for r in runs}
    if len(indexed) != len(runs) or set(indexed) != expected:
        raise ValueError("P5 calibration schedule is missing, extra, or duplicated")
    output: dict[str, Any] = {}
    reference_identity = None
    for model in models:
        model_output = {}
        for prediction_type, attribute in (
            ("raw", "raw_probabilities"),
            ("calibrated", "calibrated_probabilities"),
        ):
            records = []
            for fold in folds:
                for seed in seeds:
                    run = indexed[(fold, seed, model)]
                    if (
                        str(run.protocol_seal_sha256) != protocol_seal
                        or str(run.configuration_sha256) != str(plan.configuration_sha256)
                        or str(run.split_fingerprint) != str(plan.split_hashes[fold])
                    ):
                        raise ValueError("P5 calibration run provenance mismatch")
                    arrays = (np.asarray(run.stays), np.asarray(run.subjects),
                              np.asarray(run.labels), np.asarray(getattr(run, attribute), dtype=float))
                    n = len(arrays[0])
                    if n < 1 or any(len(x) != n or x.ndim != 1 for x in arrays):
                        raise ValueError("P5 calibration array shape mismatch")
                    for stay, subject, label, probability in zip(*arrays, strict=True):
                        records.append({
                            "seed": seed, "fold": fold, "stay": str(stay),
                            "subject": str(subject), "label": int(label),
                            "p": float(probability),
                        })
            averaged = align_and_average_seed_predictions(records, expected_seeds=seeds)
            identity = [(x["fold"], x["stay"], x["subject"], x["label"]) for x in averaged]
            if reference_identity is None:
                reference_identity = identity
            elif identity != reference_identity:
                raise ValueError("P5 calibration model/prediction identity mismatch")
            model_output[prediction_type] = np.asarray([x["p"] for x in averaged], dtype=float)
        output[model] = model_output
    assert reference_identity is not None
    return {
        "fold": np.asarray([x[0] for x in reference_identity], dtype=int),
        "stay": np.asarray([x[1] for x in reference_identity], dtype=str),
        "subject": np.asarray([x[2] for x in reference_identity], dtype=str),
        "label": np.asarray([x[3] for x in reference_identity], dtype=int),
        "models": output,
        "seed_averaging": list(seeds),
        "contains_patient_identifiers": True,
        "publication_safe": False,
    }


def load_authorized_p5_calibration_inputs(
    manifest: Mapping[str, Any], ledger: Mapping[str, Any], ledger_sha256: str,
    *, preflight: Any, authorization: VerifiedAuthorization,
    models: tuple[str, ...], expected_p5_evaluation_sha256: str,
    schedule_loader: Any = None,
) -> dict[str, Any]:
    """Verify authorization and provenance before any patient schedule is loaded."""
    require_secondary_analysis_scope(
        authorization, operation="p5_calibration_readonly", role="outer_evaluation"
    )
    scope = authorization.operation_scopes["p5_calibration_readonly"]
    if tuple(models) != tuple(scope["models"]):
        raise PermissionError("calibration model selection differs from approved scope")
    protocol_seal = str(manifest.get("seal_sha256", ""))
    if (
        authorization.binding("p5_calibration_readonly", "p5_protocol_seal_sha256")
        != protocol_seal
        or authorization.binding("p5_calibration_readonly", "p5_evaluation_sha256")
        != expected_p5_evaluation_sha256
    ):
        raise PermissionError("calibration provenance binding mismatch")
    if schedule_loader is None:
        from p5.production_evaluation import load_complete_schedule
        schedule_loader = load_complete_schedule
    plan, runs = schedule_loader(
        manifest, ledger, ledger_sha256, preflight=preflight
    )
    return prepare_p5_calibration_inputs(
        plan, runs, models=models, authorization=authorization,
        expected_p5_evaluation_sha256=expected_p5_evaluation_sha256,
    )
