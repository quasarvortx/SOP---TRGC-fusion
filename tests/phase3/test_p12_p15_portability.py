from __future__ import annotations

import importlib.util
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest


ROOT = Path(__file__).resolve().parents[2]
ENTRY = ROOT / "scripts" / "phase3" / "p12_p15" / "portable_entry.py"
REGISTRY = ROOT / "configs" / "phase3" / "p12_p15_sources.json"


def _entry():
    spec = importlib.util.spec_from_file_location("_safetrg_p12_portable", ENTRY)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_public_checkout_is_rejected_as_private_output_root():
    module = _entry()
    with pytest.raises(ValueError, match="RESEARCH_ROOT_INSIDE_PUBLIC_REPOSITORY"):
        module.validate_private_roots(ROOT, ROOT.parent)
    with pytest.raises(ValueError, match="DOWNLOADS_ROOT_INSIDE_PUBLIC_REPOSITORY"):
        module.validate_private_roots(ROOT.parent, ROOT / "results")


def test_external_temporary_roots_are_accepted_without_writes():
    module = _entry()
    with TemporaryDirectory() as first, TemporaryDirectory() as second:
        research, downloads = module.validate_private_roots(Path(first), Path(second))
        assert research == Path(first).resolve()
        assert downloads == Path(second).resolve()
        assert list(research.iterdir()) == []
        assert list(downloads.iterdir()) == []


def test_authenticated_source_and_adapter_hashes_match_registry():
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    for relative, expected in registry["files"].items():
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == expected
    adapter = registry["portable_adapter"]
    assert adapter["historical_producer"] is False
    assert hashlib.sha256((ROOT / adapter["path"]).read_bytes()).hexdigest() == adapter["sha256"]
