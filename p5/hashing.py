"""Canonical hashing helpers for immutable P5 records."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    ).encode("utf-8")


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ordered_string_hash(values: Iterable[Any]) -> str:
    return canonical_hash(sorted({str(value) for value in values}))


def ordered_row_hash(rows: Iterable[Mapping[str, Any]]) -> str:
    normalized = [dict(row) for row in rows]
    return canonical_hash(normalized)


def seal_record(record: Mapping[str, Any]) -> dict[str, Any]:
    document = json.loads(json.dumps(dict(record), sort_keys=True))
    document.pop("seal_sha256", None)
    document["seal_sha256"] = canonical_hash(document)
    return document


def verify_record_seal(record: Mapping[str, Any], *, label: str) -> str:
    plain = dict(record)
    actual = plain.pop("seal_sha256", None)
    expected = canonical_hash(plain)
    if not isinstance(actual, str) or actual != expected:
        raise ValueError(f"{label} seal mismatch")
    return actual

