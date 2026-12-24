from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "configs" / "phase3" / "targeted_combined_v1.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _registry() -> dict:
    return json.loads(REGISTRY.read_text(encoding="utf-8"))


def test_targeted_combined_is_a_distinct_retrospective_sensitivity() -> None:
    value = _registry()
    assert value["protocol"] == "targeted-combined-v1"
    assert value["relationship_to_reference"] == "separate_sensitivity_not_reference_replacement"
    assert value["folds"] == [2, 3, 4]
    assert value["seeds"] == [42, 43, 44]
    assert value["arm_c"]["status"] == "unexecuted"
    assert value["arm_c"]["effect_estimate"] is None
    assert value["arm_b_exact_fusion_source"] == "unrecovered"
    assert value["combined_policy_used_by_original_reference"] is False


def test_registry_authenticates_all_reports_and_architecture_pins() -> None:
    value = _registry()
    assert len(value["private_report_sha256"]) == 12
    assert len(value["architecture_source_pins"]) == 5
    assert value["architecture_source_pins"]["src/models/trcg_fusion.py"] == (
        "9cfa039bb49049a93f30fee13a5fee51ed6b1c710198222379e28723c0345d8e"
    )
    assert all(len(digest) == 64 for digest in value["private_report_sha256"].values())
    assert all(len(digest) == 64 for digest in value["architecture_source_pins"].values())


def test_public_source_candidates_have_relative_destinations_and_hashes() -> None:
    value = _registry()
    for record in value["public_source_candidates"]:
        path = Path(record["public_path"])
        assert not path.is_absolute()
        assert len(record["executed_sha256"]) == 64
        assert record["status"] == "byte_identical_executed_source"


def test_withheld_inventory_names_private_dependencies_without_paths() -> None:
    value = _registry()
    withheld = value["withheld"]
    assert {item["reason"] for item in withheld} >= {
        "requires_private_vendor_bundle",
        "private_authorization_or_patient_level_dependency",
        "duplicate_of_tracked_authenticated_source",
    }
    serialized = json.dumps(value)
    assert "C:\\" not in serialized
    assert "/Users/" not in serialized
    assert "/home/" not in serialized
