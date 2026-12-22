from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "configs" / "phase3" / "clinical_change_historical.json"


def _registry() -> dict:
    return json.loads(REGISTRY.read_text(encoding="utf-8"))


def _load(name: str, relative: str):
    path = ROOT / relative
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(name, None)
    return module


def test_all_thirteen_authenticated_sources_match_hashes_and_parse():
    entries = _registry()["entries"]
    assert len(entries) == 13
    for entry in entries:
        path = ROOT / entry["path"]
        payload = path.read_bytes()
        assert hashlib.sha256(payload).hexdigest() == entry["sha256"]
        ast.parse(payload.decode("utf-8"), filename=str(path))


def test_selected_leaf_modules_import_without_private_artifacts():
    _load("_historical_ehr", "scripts/phase3/clinical_change_historical/p1r/ehr.py")
    _load("_historical_head_artifacts", "scripts/phase3/clinical_change_historical/professor_tasks/src/task3_head_artifacts.py")


def test_historical_reliability_head_has_synthetic_shape_and_anchor_contract():
    module = _load(
        "_historical_reliability",
        "scripts/phase3/clinical_change_historical/p4/reliability_models.py",
    )

    class Alignment(nn.Module):
        def forward(self, ehr, cxr):
            return ehr[:, :8], cxr[:, :8]

    model = module.ReliabilityFusion(
        nn.Linear(128, 1), Alignment(), variant="null", hidden_dim=16, dropout=0.0
    ).eval()
    n = 3
    batch = {
        "ehr_at_48": torch.zeros(n, 128),
        "ehr_at_cxr": torch.zeros(n, 128),
        "cxr": torch.zeros(n, 512),
        "cxr_age": torch.tensor([0.0, 24.0, 48.0]),
        "anchor_valid": torch.tensor([1.0, 0.0, 1.0]),
        "ehr_quality": torch.zeros(n, 5),
    }
    output = model(batch)
    assert output["logits"].shape == (n,)
    assert output["effective"].shape == (n,)
    assert output["effective"][1].item() == 0.0


def test_registry_disclaims_outer_metric_authentication():
    registry = _registry()
    assert registry["historical_role"] == "clinical_change_investigation_not_final_model"
    assert registry["independent_outer_metrics_authenticated"] is False
    assert registry["selected_monitor_results_published"] is False
