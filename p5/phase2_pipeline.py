"""Fail-closed P5 Phase 2B production command line interface."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from p5.ledger import load_examined_fold_ledger
from p5.phase2b_protocol import (
    PHASE2B_DRAFT_PATH,
    load_phase2b_protocol,
    require_phase2b_authorization,
    validate_phase2b_protocol,
)
from p5.production_context import (
    DEFAULT_ASSIGNMENT_ROOT,
    DEFAULT_P3_SPLIT,
    DEFAULT_P4_SPLIT,
    preflight_corrected_source,
)
from p5.production_runtime import (
    build_authorized_runtime,
    prepare_authorized_context,
    require_context,
)
from p5.production_execution import (
    cache_representations, fit_calibrator_and_predict, run_upstream,
    train_primary, verify_primary_run,
)
from p5.production_evaluation import evaluate_once


MODELS = ("ehr", "frozen_mlp", "safe_trcg", "p4_null_w", "p4_a_w", "p5_null_u")


def preflight_requires_approved_validation(manifest: dict[str, Any]) -> bool:
    status = manifest.get("approval", {}).get("status")
    if status == "PENDING":
        return False
    if status == "APPROVED":
        return True
    raise ValueError("P5 Phase 2B protocol approval state is invalid")


def _common(parser: argparse.ArgumentParser, *, artifact_root: bool = True) -> None:
    parser.add_argument("--manifest", required=True, help="Reviewed Phase 2B protocol JSON")
    parser.add_argument("--ledger", required=True, help="Reviewed examined-fold ledger JSON")
    if artifact_root:
        parser.add_argument("--artifact-root", required=True, help="Corrected P1R artifact root")
    else:
        parser.add_argument("--artifact-root", required=True, help="Corrected P1R artifact root")
    parser.add_argument("--assignment-root", default=str(DEFAULT_ASSIGNMENT_ROOT))
    parser.add_argument("--p3-fold0-split", default=str(DEFAULT_P3_SPLIT))
    parser.add_argument("--p4-fold1-split", default=str(DEFAULT_P4_SPLIT))


def _fold_seed(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--outer-fold", type=int, choices=(2, 3, 4), required=True)
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), required=True)


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)

    preflight = commands.add_parser("preflight", allow_abbrev=False)
    _common(preflight)

    prepare = commands.add_parser("prepare-context", allow_abbrev=False)
    _common(prepare); _fold_seed(prepare)

    upstream = commands.add_parser("train-upstream", allow_abbrev=False)
    _common(upstream); _fold_seed(upstream)
    upstream.add_argument(
        "--component", choices=("ehr_encoder", "cxr_encoder", "temporal_alignment"), required=True,
    )
    upstream.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    upstream.add_argument("--imagenet-checkpoint")
    upstream.add_argument("--resume", action="store_true")

    cache = commands.add_parser("cache-representations", allow_abbrev=False)
    _common(cache); _fold_seed(cache)
    cache.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    cache.add_argument("--resume", action="store_true")

    train = commands.add_parser("train-model", allow_abbrev=False)
    _common(train); _fold_seed(train)
    train.add_argument("--model", choices=MODELS, required=True)
    train.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    train.add_argument("--resume", action="store_true")

    calibrate = commands.add_parser("fit-calibrator", allow_abbrev=False)
    _common(calibrate); _fold_seed(calibrate)
    calibrate.add_argument("--model", choices=MODELS, required=True)
    calibrate.add_argument("--device", choices=("cpu",), default="cpu")
    calibrate.add_argument("--resume", action="store_true")

    verify = commands.add_parser("verify-run", allow_abbrev=False)
    _common(verify); _fold_seed(verify)
    verify.add_argument("--model", choices=MODELS, required=True)

    evaluate = commands.add_parser("evaluate-once", allow_abbrev=False)
    _common(evaluate)
    evaluate.add_argument("--require-all-declared-runs", action="store_true", required=True)

    return parser.parse_args(argv)


def _load_inputs(args: argparse.Namespace):
    manifest = load_phase2b_protocol(args.manifest)
    ledger, ledger_sha256 = load_examined_fold_ledger(args.ledger)
    preflight = preflight_corrected_source(
        args.artifact_root,
        assignment_root=args.assignment_root,
        p3_split_path=args.p3_fold0_split,
        p4_split_path=args.p4_fold1_split,
    )
    return manifest, ledger, ledger_sha256, preflight


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_arguments(argv)
    manifest, ledger, ledger_sha256, preflight = _load_inputs(args)
    if args.command == "preflight":
        approved = preflight_requires_approved_validation(manifest)
        validate_phase2b_protocol(
            manifest, ledger, ledger_sha256,
            source_binding=preflight.protocol_source_binding(), require_approved=approved,
        )
        result = {
            "status": "AUTHORIZED" if approved else "BLOCKED_PENDING_APPROVAL",
            "source_metadata_verified": True,
            "protocol_version": manifest["protocol_version"],
            "protocol_approval": manifest["approval"]["status"],
            "candidate_fold_status": manifest["ledger"]["candidate_fold_status"],
            "source_row_count": preflight.source_row_count,
            "subject_count": preflight.subject_count,
            "source_manifest_sha256": preflight.source_manifest_sha256,
            "ordered_source_rows_sha256": preflight.ordered_source_rows_sha256,
            "outer_assignment_sha256": preflight.outer_assignment_sha256,
            "historical_validation_accessed": False,
            "historical_test_accessed": False,
            "patient_identifiers_printed": False,
        }
        print(json.dumps(result, indent=2, sort_keys=True), flush=True)
        return result

    outer_fold = getattr(args, "outer_fold", None)
    seed = getattr(args, "seed", None)
    require_phase2b_authorization(
        manifest, ledger, ledger_sha256,
        source_binding=preflight.protocol_source_binding(),
        outer_fold=outer_fold, seed=seed,
    )
    if args.command == "evaluate-once":
        return evaluate_once(
            manifest, ledger, ledger_sha256, preflight=preflight,
        )
    runtime = build_authorized_runtime(
        manifest, ledger, ledger_sha256, preflight=preflight,
        outer_fold=int(outer_fold), seed=int(seed),
    )
    if args.command == "prepare-context":
        context = prepare_authorized_context(runtime)
        return {"status": "complete", "context_root": str(context.root)}
    if args.command == "train-upstream":
        return run_upstream(
            runtime, component=args.component, device_name=args.device,
            resume=args.resume, imagenet_checkpoint=args.imagenet_checkpoint,
        )
    if args.command == "cache-representations":
        return cache_representations(runtime, device_name=args.device, resume=args.resume)
    if args.command == "train-model":
        return train_primary(
            runtime, model_name=args.model, device_name=args.device, resume=args.resume,
        )
    if args.command == "fit-calibrator":
        return fit_calibrator_and_predict(runtime, model_name=args.model, resume=args.resume)
    if args.command == "verify-run":
        return verify_primary_run(runtime, model_name=args.model)
    raise AssertionError(f"unhandled P5 Phase 2B command: {args.command}")


if __name__ == "__main__":
    main()

