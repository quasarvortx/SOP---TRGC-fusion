from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "configs" / "phase3" / "sensitivity_sources.json"
PRIVATE_PATH = re.compile(r"(?i)(?:[a-z]:[\\/]+(?:users|medmodwork)[\\/]|/(?:home|users)/[^/\s]+/)")


def _registry() -> dict:
    return json.loads(REGISTRY.read_text(encoding="utf-8"))


def test_registry_is_complete_and_paths_are_unique():
    entries = _registry()["entries"]
    assert len(entries) == 23
    assert len({entry["path"] for entry in entries}) == len(entries)
    assert {entry["role"] for entry in entries} == {
        "preprocessing_raw_replay", "tensor_audit", "candidate_policy_v2",
        "arm_a", "arm_b", "arm_c_provenance_only",
    }


def test_registered_hashes_match_public_sources():
    for entry in _registry()["entries"]:
        payload = (ROOT / entry["path"]).read_bytes()
        assert hashlib.sha256(payload).hexdigest() == entry["sha256"], entry["path"]


def test_every_registered_python_source_parses():
    for entry in _registry()["entries"]:
        path = ROOT / entry["path"]
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def test_public_sources_have_no_private_absolute_paths():
    for entry in _registry()["entries"]:
        text = (ROOT / entry["path"]).read_text(encoding="utf-8")
        assert not PRIVATE_PATH.search(text), entry["path"]


def test_arm_c_is_provenance_only_and_has_no_effect_estimate():
    registry = _registry()
    assert registry["arm_c"] == {
        "status": "blocked_not_executed",
        "effect_estimate_available": False,
    }
    assert all(
        entry["role"] == "arm_c_provenance_only"
        for entry in registry["entries"]
        if "/arm_c_provenance/" in entry["path"]
    )


def test_arm_b_calibration_is_explicitly_an_adaptation():
    entry = next(
        item for item in _registry()["entries"]
        if item["path"].endswith("calibrate_arm_b_portable.py")
    )
    assert entry["status"] == "portable_path_adaptation_not_historical_producer"
    assert entry["original_sha256"] == "d3718967acb4d8c3d395ec8c830ee877be03d1b8e785eabeff979b4b305951cf"
    result = subprocess.run(
        [sys.executable, str(ROOT / entry["path"]), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "--repo" in result.stdout and "--downloads" in result.stdout


def test_missing_arm_b_wrapper_pin_is_not_concealed():
    missing = _registry()["missing_dependency"]
    assert missing["required_sha256"] == "e62e97a0370e29dd86903f8c00e88eeff10d6f56ce316728eac7ebd5f27cb33d"
    assert missing["recovered"] is False
