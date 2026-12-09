"""Read-only Phase 1 validation CLI. It intentionally cannot approve a protocol."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from p5.ledger import LEDGER_PATH, load_examined_fold_ledger
from p5.protocol import (
    REPO_ROOT,
    load_protocol_manifest,
    require_training_authorization,
    validate_protocol_manifest,
)


DEFAULT_PROTOCOL_PATH = REPO_ROOT / "p5" / "protocol" / "p5-clean-v1.PENDING.json"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m p5",
        description="Validate P5 Phase 1 locks; no approval or training actions exist.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    ledger = subparsers.add_parser("validate-ledger")
    ledger.add_argument("--ledger", default=str(LEDGER_PATH))
    draft = subparsers.add_parser("validate-draft")
    draft.add_argument("--ledger", default=str(LEDGER_PATH))
    draft.add_argument("--manifest", default=str(DEFAULT_PROTOCOL_PATH))
    authorize = subparsers.add_parser("authorize-training")
    authorize.add_argument("--ledger", default=str(LEDGER_PATH))
    authorize.add_argument("--manifest", default=str(DEFAULT_PROTOCOL_PATH))
    authorize.add_argument("--outer-fold", type=int, required=True)
    authorize.add_argument("--seed", type=int, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    ledger, ledger_sha256 = load_examined_fold_ledger(Path(args.ledger))
    if args.command == "validate-ledger":
        print(json.dumps({
            "ledger_sha256": ledger_sha256,
            "fold_statuses": {
                key: value["status"] for key, value in ledger["folds"].items()
            },
        }, indent=2, sort_keys=True))
        return 0

    manifest = load_protocol_manifest(Path(args.manifest))
    if args.command == "validate-draft":
        fingerprint = validate_protocol_manifest(
            manifest, ledger, ledger_sha256, require_approved=False,
        )
        print(json.dumps({
            "protocol_version": manifest["protocol_version"],
            "approval_status": manifest["approval"]["status"],
            "manifest_sha256": fingerprint,
            "ledger_sha256": ledger_sha256,
        }, indent=2, sort_keys=True))
        return 0

    try:
        authorization = require_training_authorization(
            manifest, ledger, ledger_sha256,
            outer_fold=args.outer_fold, seed=args.seed,
        )
    except (FileNotFoundError, ValueError, PermissionError) as exc:
        print(f"P5 training blocked: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({
        "status": "AUTHORIZED",
        "outer_fold": authorization.outer_fold,
        "ledger_sha256": authorization.ledger_sha256,
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

