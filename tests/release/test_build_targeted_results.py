import csv
import importlib.util
from hashlib import sha256
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools" / "release" / "build_targeted_results.py"


def load_tool():
    spec = importlib.util.spec_from_file_location("build_targeted_results", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixture(tmp_path, header="metric,value", row="brier,0.12345678901234567"):
    source = tmp_path / "input"
    source.mkdir()
    payload = f"{header}\n{row}\n".encode()
    (source / "result.csv").write_bytes(payload)
    expected = {
        "result.csv": {
            "sha256": sha256(payload).hexdigest(),
            "rows": 1,
            "header": header.split(","),
        }
    }
    return source, expected, payload


def test_exact_projection_preserves_precision(tmp_path):
    source, expected, payload = fixture(tmp_path)
    output = tmp_path / "output"
    load_tool().project(source, output, expected)
    assert (output / "result.csv").read_bytes() == payload
    assert '"numeric_rounding": false' in (output / "provenance.json").read_text()


def test_rejects_hash_mismatch(tmp_path):
    source, expected, _ = fixture(tmp_path)
    expected["result.csv"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="SHA-256"):
        load_tool().project(source, tmp_path / "output", expected)


@pytest.mark.parametrize(
    "header,row,pattern",
    [
        ("subject_id,value", "12,0.1", "identifier"),
        ("metric,value", "brier,C:\\\\" + "Users\\\\private", "private path"),
    ],
)
def test_rejects_restricted_content(tmp_path, header, row, pattern):
    source, expected, _ = fixture(tmp_path, header, row)
    with pytest.raises(ValueError, match=pattern):
        load_tool().project(source, tmp_path / "output", expected)


def test_refuses_overwrite(tmp_path):
    source, expected, _ = fixture(tmp_path)
    output = tmp_path / "output"
    output.mkdir()
    with pytest.raises(FileExistsError):
        load_tool().project(source, output, expected)
