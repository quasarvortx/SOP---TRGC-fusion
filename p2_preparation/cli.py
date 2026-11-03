"""Read-only P2 preparation CLI for checkpoint inspection and paired analysis."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from p2_preparation.alignment import align_prediction_frames
from p2_preparation.error_correction import ThresholdSpec, error_correction_analysis
from p2_preparation.guards import (
    EvaluationScope,
    assert_evaluation_scope,
    corrected_seed_paths,
    p2_output_path,
)
from p2_preparation.metrics import paired_metric_comparison, subject_clustered_bootstrap


def _analyze(args: argparse.Namespace) -> int:
    # Both safety checks deliberately precede opening the prediction file.
    assert_evaluation_scope(EvaluationScope(
        split=args.split,
        purpose="evaluation",
        allow_retrospective_test=args.allow_retrospective_test,
    ))
    if args.split != "test" and "test" in Path(args.predictions).name.lower():
        raise PermissionError(
            "a test-named prediction file cannot be declared as a non-test split"
        )
    output_dir = p2_output_path(args.output_dir)
    summary_path = output_dir / "paired_analysis.json"
    rows_path = output_dir / "error_correction_rows.csv"
    subgroup_path = output_dir / "subgroup_analysis.json" if args.group_variable else None
    targets = [summary_path, rows_path] + ([subgroup_path] if subgroup_path else [])
    existing = [path for path in targets if path.exists()]
    if existing:
        raise FileExistsError(
            "refusing to overwrite existing P2 output(s): "
            + ", ".join(str(path) for path in existing)
        )

    source = pd.read_csv(
        Path(args.predictions),
        dtype={"stay_id": str, "subject_id": str},
    )
    common = ["stay_id", "subject_id", "label"]
    required = set(common + [args.ehr_column, args.fusion_column])
    missing = required - set(source.columns)
    if missing:
        raise ValueError(f"prediction file missing columns: {sorted(missing)}")
    ehr = source.loc[:, common + [args.ehr_column]].rename(
        columns={args.ehr_column: "ehr_probability"}
    )
    fusion = source.loc[:, common + [args.fusion_column]].rename(
        columns={args.fusion_column: "fusion_probability"}
    )
    paired = align_prediction_frames(ehr, fusion)
    threshold = ThresholdSpec(
        value=args.threshold,
        source_split=args.threshold_source,
        selection_method=args.threshold_method,
        locked=True,
    )
    correction = error_correction_analysis(
        paired, threshold, evaluation_split=args.split,
    )
    comparison = paired_metric_comparison(paired)
    bootstrap = subject_clustered_bootstrap(
        paired, replicates=args.bootstrap, seed=args.seed,
    )
    subgroup_rows = None
    if args.group_variable:
        group_options = (
            args.group_name, args.group_edges, args.group_labels,
            args.group_source, args.group_method,
        )
        if any(value is None for value in group_options):
            raise ValueError(
                "group analysis requires --group-name, --group-edges, --group-labels, "
                "--group-source, and --group-method"
            )
        if args.group_variable not in source:
            raise ValueError(f"prediction file missing group variable: {args.group_variable}")
        from p2_preparation.subgroups import (
            LockedGroupSpec,
            assign_locked_groups,
            subgroup_analysis,
        )

        values_by_stay = source.assign(stay_id=source.stay_id.astype(str)).set_index("stay_id")
        values = values_by_stay.loc[paired.stay_id, args.group_variable].to_numpy(dtype=float)
        spec = LockedGroupSpec(
            name=args.group_name,
            variable=args.group_variable,
            edges=tuple(args.group_edges),
            labels=tuple(args.group_labels),
            source_split=args.group_source,
            selection_method=args.group_method,
        )
        groups = assign_locked_groups(values, spec, evaluation_split=args.split)
        grouped = paired.copy()
        grouped[args.group_name] = groups.astype(str).to_numpy()
        subgroup_rows = subgroup_analysis(
            grouped,
            group_column=args.group_name,
            predefined_levels=tuple(args.group_labels),
            min_n=args.subgroup_min_n,
            bootstrap_replicates=args.bootstrap,
            seed=args.seed,
        )
    classification = "retrospective" if args.split == "test" else "exploratory"
    report = {
        "pipeline": "p2-preparation-v1",
        "evaluation_split": args.split,
        "evaluation_classification": classification,
        "prediction_source": str(Path(args.predictions).resolve()),
        "n": len(paired),
        "deaths": int(paired.label.sum()),
        "paired_metrics": comparison,
        "paired_subject_cluster_bootstrap": bootstrap,
        "error_correction": correction.summary,
        "limitations": [
            "No model, threshold, calibration, or subgroup boundary is selected here.",
            "Bootstrap intervals describe subject-resampling uncertainty only.",
            "Historical validation is exploratory; historical test is retrospective, not independent.",
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8",
    )
    correction.rows.to_csv(rows_path, index=False)
    if subgroup_path is not None:
        subgroup_path.write_text(
            json.dumps(subgroup_rows, indent=2, allow_nan=False), encoding="utf-8",
        )
    print(f"WROTE {summary_path}")
    print(f"WROTE {rows_path}")
    if subgroup_path is not None:
        print(f"WROTE {subgroup_path}")
    return 0


def _check_artifacts(args: argparse.Namespace) -> int:
    paths = corrected_seed_paths(
        args.artifact_root, args.seed, require_exists=args.require_complete,
    )
    print(json.dumps({key: str(path) for key, path in paths.items()}, indent=2))
    return 0


def _shuffle_seed(args: argparse.Namespace) -> int:
    # Scope and output checks happen before lazy Torch/model imports.
    assert_evaluation_scope(EvaluationScope(
        split=args.split,
        purpose="evaluation",
        allow_retrospective_test=args.allow_retrospective_test,
    ))
    output_dir = p2_output_path(args.output_dir)
    targets = {
        "summary": output_dir / "shuffle_summary.json",
        "matched": output_dir / "matched_predictions.csv",
        "trials": output_dir / "shuffle_trials.csv",
        "assignments": output_dir / "shuffle_assignments.csv",
    }
    existing = [str(path) for path in targets.values() if path.exists()]
    if existing:
        raise FileExistsError(
            "refusing to overwrite existing P2 output(s): " + ", ".join(existing)
        )

    from p2_preparation.p1r_adapter import (
        build_corrected_predictor,
        load_feature_bundle,
    )
    from p2_preparation.shuffling import evaluate_cxr_shuffling

    bundle = load_feature_bundle(
        args.artifact_root,
        seed=args.seed,
        split=args.split,
        allow_retrospective_test=args.allow_retrospective_test,
    )
    predictor = build_corrected_predictor(
        args.artifact_root,
        seed=args.seed,
        device=args.device,
        batch_size=args.batch_size,
    )
    ehr_probability, fusion_probability = predictor.predict_both(bundle.features)
    ages = bundle.features["cxr_age"].reshape(-1)
    shuffle = evaluate_cxr_shuffling(
        bundle.features,
        subject_ids=bundle.subject_ids,
        stay_ids=bundle.stay_ids,
        labels=bundle.labels,
        predict_fusion=predictor,
        repeats=args.repeats,
        modes=tuple(args.modes),
        base_seed=args.seed_control,
        image_ages=ages,
        observed_probability=fusion_probability,
    )
    matched = pd.DataFrame({
        "stay_id": bundle.stay_ids,
        "subject_id": bundle.subject_ids,
        "label": bundle.labels,
        "ehr_probability": ehr_probability,
        "fusion_probability": fusion_probability,
        "cxr_age": ages,
        "ehr_change_norm": np.linalg.norm(
            bundle.features["ehr_at_48"] - bundle.features["ehr_at_cxr"], axis=1,
        ),
    })
    classification = "retrospective" if args.split == "test" else "exploratory"
    summary = {
        "pipeline": "p2-preparation-v1",
        "evaluation_split": args.split,
        "evaluation_classification": classification,
        "seed": args.seed,
        "n": len(bundle.labels),
        "deaths": int(bundle.labels.sum()),
        "modes": list(args.modes),
        "repeats_per_mode": args.repeats,
        "permutation_seed": args.seed_control,
        "feature_cache": str(bundle.path),
        "checkpoint_sources": {key: str(value) for key, value in predictor.sources.items()},
        "image_representation_policy": (
            "Swap the exact seed-matched cached CXR representation and its derived "
            "entropy; preserve recipient EHR, outcome, anchor, quality, and original Delta_t."
        ),
        "limitations": [
            "Permutation controls are negative controls, not causal-effect estimates.",
            "No empirical shuffle tail is reported as an unbiased significance test.",
            "Historical validation is exploratory; historical test is retrospective.",
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    targets["summary"].write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8",
    )
    matched.to_csv(targets["matched"], index=False)
    shuffle.trials.to_csv(targets["trials"], index=False)
    shuffle.assignments.to_csv(targets["assignments"], index=False)
    for path in targets.values():
        print(f"WROTE {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Isolated TRCG-Fusion P2 evaluation preparation",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    check = commands.add_parser(
        "check-artifacts", help="validate P1R provenance and print checkpoint paths",
    )
    check.add_argument("--artifact-root", required=True)
    check.add_argument("--seed", type=int, default=42)
    check.add_argument("--require-complete", action="store_true")
    check.set_defaults(handler=_check_artifacts)

    analyze = commands.add_parser(
        "analyze", help="analyze an existing paired prediction CSV without model inference",
    )
    analyze.add_argument("--predictions", required=True)
    analyze.add_argument("--ehr-column", default="ehr_probability")
    analyze.add_argument("--fusion-column", default="fusion_probability")
    analyze.add_argument("--split", choices=("val", "test"), required=True)
    analyze.add_argument("--allow-retrospective-test", action="store_true")
    analyze.add_argument("--threshold", type=float, required=True)
    analyze.add_argument("--threshold-source", required=True)
    analyze.add_argument("--threshold-method", required=True)
    analyze.add_argument("--bootstrap", type=int, default=1500)
    analyze.add_argument("--seed", type=int, default=12046)
    analyze.add_argument("--group-variable")
    analyze.add_argument("--group-name")
    analyze.add_argument("--group-edges", nargs="+", type=float)
    analyze.add_argument("--group-labels", nargs="+")
    analyze.add_argument("--group-source")
    analyze.add_argument("--group-method")
    analyze.add_argument("--subgroup-min-n", type=int, default=20)
    analyze.add_argument("--output-dir", required=True)
    analyze.set_defaults(handler=_analyze)

    shuffle = commands.add_parser(
        "shuffle-seed",
        help="run frozen corrected SafeTRCG matched and CXR-permutation inference",
    )
    shuffle.add_argument("--artifact-root", required=True)
    shuffle.add_argument("--seed", type=int, default=42)
    shuffle.add_argument("--split", choices=("val", "test"), required=True)
    shuffle.add_argument("--allow-retrospective-test", action="store_true")
    shuffle.add_argument("--repeats", type=int, default=100)
    shuffle.add_argument(
        "--modes", nargs="+", choices=("random", "image_age_matched"),
        default=("random", "image_age_matched"),
    )
    shuffle.add_argument("--seed-control", type=int, default=12046)
    shuffle.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    shuffle.add_argument("--batch-size", type=int, default=256)
    shuffle.add_argument("--output-dir", required=True)
    shuffle.set_defaults(handler=_shuffle_seed)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
