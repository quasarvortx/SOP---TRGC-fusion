#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "adapters"))
from tensor_audit_v3 import AuditFailure, execute, read_json, sha256_file  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--authorization", required=True, type=Path)
    parser.add_argument("--recover-stale-lock", action="store_true")
    args = parser.parse_args()
    try:
        config = read_json(args.config)
        expected = {"artifact_type": "TRCG_P11D_TENSOR_V3_PRIVATE_AUTHORIZATION", "status": "APPROVED_FOR_MANUAL_CPU_AGGREGATE_EXECUTION", "config_sha256": sha256_file(args.config), "runner_sha256": sha256_file(Path(__file__)), "output_path": config["output_path"]}
        if read_json(args.authorization) != expected:
            raise AuditFailure("AUTHORIZATION_MISMATCH")
        result = execute(args.config, recover_stale_lock=args.recover_stale_lock)
        print(json.dumps({"status": result["status"], "logical_contexts": result["logical_contexts"], "physical_contexts": result["physical_contexts"]}, sort_keys=True))
        return 0
    except AuditFailure as error:
        print(f"P11D_V3_FAILED:{error}", file=sys.stderr)
        return 1
    except BaseException:
        print("P11D_V3_FAILED:UNEXPECTED", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
