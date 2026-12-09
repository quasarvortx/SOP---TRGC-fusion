"""Immutable examined-fold ledger and fail-closed eligibility checks."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from p5.hashing import file_sha256, verify_record_seal


LEDGER_VERSION = "p5-examined-fold-ledger-v1"
LEDGER_PATH = Path(__file__).resolve().parent / "protocol" / "examined_folds.v1.json"
# Updating the ledger requires a new reviewed ledger version and corresponding code change.
EXPECTED_LEDGER_FILE_SHA256 = "41b874c22c64f4f74924d00299503f8d23de5bc65b06904f69149a19f094e027"
ALLOWED_STATUSES = frozenset({"EXAMINED", "PENDING", "ELIGIBLE", "INELIGIBLE"})


class FoldEligibilityError(PermissionError):
    """Raised when an outer fold lacks a complete manual eligibility record."""


@dataclass(frozen=True)
class FoldAuthorization:
    outer_fold: int
    ledger_sha256: str
    reviewed_by: str
    reviewed_at: str
    review_reference: str


def validate_examined_fold_ledger(record: Mapping[str, Any]) -> str:
    seal = verify_record_seal(record, label="P5 examined-fold ledger")
    if record.get("ledger_version") != LEDGER_VERSION:
        raise ValueError("P5 examined-fold ledger version is incompatible")
    folds = record.get("folds")
    if not isinstance(folds, Mapping) or set(folds) != {"0", "1", "2", "3", "4"}:
        raise ValueError("P5 examined-fold ledger must contain exactly folds 0-4")
    for fold_text, item in folds.items():
        if not isinstance(item, Mapping) or item.get("fold") != int(fold_text):
            raise ValueError(f"P5 examined-fold ledger record {fold_text} is malformed")
        status = item.get("status")
        if status not in ALLOWED_STATUSES:
            raise ValueError(f"P5 examined-fold ledger status is invalid for fold {fold_text}")
        if status == "EXAMINED":
            if not str(item.get("examined_during", "")).strip() or not str(
                item.get("evidence", "")
            ).strip():
                raise ValueError(f"examined fold {fold_text} lacks evidence")
        if status in {"ELIGIBLE", "INELIGIBLE"}:
            required = ("reviewed_by", "reviewed_at", "review_reference")
            if any(not str(item.get(name, "")).strip() for name in required):
                raise ValueError(f"fold {fold_text} manual eligibility review is incomplete")
        if status == "PENDING" and any(
            item.get(name) not in {None, ""}
            for name in ("reviewed_by", "reviewed_at", "review_reference")
        ):
            raise ValueError(f"pending fold {fold_text} contains a partial review")
    if folds["0"].get("status") != "EXAMINED" or folds["1"].get("status") != "EXAMINED":
        raise ValueError("P5 ledger must retain folds 0 and 1 as examined")
    return seal


def load_examined_fold_ledger(path: str | Path = LEDGER_PATH) -> tuple[dict[str, Any], str]:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"P5 examined-fold ledger is missing: {source}")
    digest = file_sha256(source)
    if source == LEDGER_PATH.resolve() and digest != EXPECTED_LEDGER_FILE_SHA256:
        raise ValueError("tracked P5 examined-fold ledger file hash mismatch")
    document = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError("P5 examined-fold ledger must be a JSON object")
    validate_examined_fold_ledger(document)
    return document, digest


def authorize_fold(
    ledger: Mapping[str, Any], ledger_sha256: str, outer_fold: int,
) -> FoldAuthorization:
    validate_examined_fold_ledger(ledger)
    if not isinstance(ledger_sha256, str) or len(ledger_sha256) != 64:
        raise ValueError("P5 examined-fold ledger file hash is invalid")
    fold = int(outer_fold)
    item = ledger["folds"].get(str(fold))
    if not isinstance(item, Mapping):
        raise FoldEligibilityError(f"outer fold {fold} is absent from the examined-fold ledger")
    status = item.get("status")
    if status == "EXAMINED":
        raise FoldEligibilityError(f"outer fold {fold} was already examined")
    if status != "ELIGIBLE":
        raise FoldEligibilityError(f"outer fold {fold} eligibility is {status}, not ELIGIBLE")
    return FoldAuthorization(
        outer_fold=fold,
        ledger_sha256=ledger_sha256,
        reviewed_by=str(item["reviewed_by"]),
        reviewed_at=str(item["reviewed_at"]),
        review_reference=str(item["review_reference"]),
    )

