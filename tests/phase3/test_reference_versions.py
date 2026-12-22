from __future__ import annotations

import hashlib
import json
from pathlib import Path, PureWindowsPath


ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "configs" / "phase3" / "reference_versions.json"
EXPECTED = {
    "TRCG_P4E4B2B_EHR_TENSOR_GENERATOR_V1.py": "b3de1d9a847b7120834bbef03b127710c2fd7df86f032651f625c472a1ff62bb",
    "TRCG_P4E5B_TRAINING_CORE_DRAFT_V1.py": "307df0ae3d0c006f0310fe9eed6c3d909d8bec7c2691deaaf207e33458f8bcd0",
    "TRCG_P4E5C_STAGE1_INTEGRATION_DRAFT_V1.py": "6ef40507ed0e295231abe5c96fa065922e8f4e13f253e75841f83435abdd1622",
    "TRCG_P4E5D_STAGE1_RUNNER_V1.py": "6729e00e8c2d287fdb6c461fb8aa7c3c3c9b435cae3234c436569ec1e81606ca",
    "TRCG_P4E6_FUSION_RUNNER_V1.py": "82b499525db97ae3bfc7cfdc4b30ee5ebe230e8a312b5abf2d9923429322d8b3",
    "TRCG_P4E7A_CALIBRATION_RUNNER_V1.py": "9c34f80020a99363eeab85db0d487ae7a6c1edbacb8f0fc226bcf3d6eb5a38ef",
    "TRCG_P4E7B_OUTER_EVALUATION_V1.py": "91ba9f21ae6ce042647119d870008b695f8028784fc9549cc37009233a94ca0b",
    "TRCG_P4E5_TRAINING_SCHEDULE_PENDING_V3.json": "95be5423dc63e2472ae3fe36c3c2795574688844dad230a4628428ecda70f9be",
}


def test_registry_pins_every_authenticated_historical_dependency() -> None:
    payload = json.loads(REGISTRY.read_text(encoding="utf-8"))

    assert payload["artifact_type"] == "SAFETRCG_REFERENCE_VERSION_REGISTRY_V1"
    assert {entry["name"] for entry in payload["entries"]} == set(EXPECTED)
    for entry in payload["entries"]:
        assert entry["source_sha256"] == EXPECTED[entry["name"]]
        assert entry["variant"] == "p12_p15_historical_dependency"
        assert entry["byte_identical_to_public"] is False
        assert entry["producing_commit"] is None
        assert entry["review_status"] == "authenticated_historical_dependency"
        assert not PureWindowsPath(entry["provenance"]).is_absolute()


def test_registry_hashes_match_committed_historical_files() -> None:
    payload = json.loads(REGISTRY.read_text(encoding="utf-8"))

    for entry in payload["entries"]:
        path = ROOT / entry["public_path"]
        assert path.is_file()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["source_sha256"]
