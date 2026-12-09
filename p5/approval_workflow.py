"""Human-input-only P5 fold-review and protocol-approval preparation.

This module formats and validates explicit researcher decisions.  It never
infers eligibility, changes the tracked v1 ledger, or approves a manifest on
its own.
"""
from __future__ import annotations

import copy
import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

from p5.hashing import seal_record, verify_record_seal
from p5.ledger import load_examined_fold_ledger, validate_examined_fold_ledger
from p5.phase2b_protocol import (
    build_phase2b_pending_protocol, load_phase2b_protocol, validate_phase2b_protocol,
)
from p5.production_context import preflight_corrected_source


FOLD_REVIEW_TEMPLATE_VERSION = "p5-fold-eligibility-human-review-v1"
REVIEWED_LEDGER_VERSION = "p5-examined-fold-ledger-reviewed-v2"
_CANDIDATES = (2, 3, 4)
_DECISIONS = frozenset({"ELIGIBLE", "INELIGIBLE", "UNKNOWN"})
_PLACEHOLDER_VALUES = frozenset({
    "n/a", "na", "none", "null", "not provided", "pending", "placeholder",
    "tbd", "todo", "unknown", "your name", "reviewer name", "researcher name",
})
_PLACEHOLDER_PREFIXES = (
    "fill in", "insert ", "placeholder", "replace me", "tbd", "todo", "your ",
)


def _is_sha256(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    text = value.lower()
    return len(text) == 64 and all(character in "0123456789abcdef" for character in text)


def _required_human_text(
    value: Any, *, field: str, context: str, minimum_length: int = 1,
) -> str:
    """Return stripped explicit human text or fail closed on placeholders/types."""
    if not isinstance(value, str):
        raise PermissionError(f"P5 {context} field {field} must be explicit text")
    text = value.strip()
    if not text:
        raise PermissionError(f"P5 {context} field {field} is missing or blank")
    normalized = " ".join(text.casefold().replace("_", " ").split())
    if (
        normalized in _PLACEHOLDER_VALUES
        or normalized.startswith(_PLACEHOLDER_PREFIXES)
        or "<" in text or ">" in text
        or "{{" in text or "}}" in text
    ):
        raise PermissionError(f"P5 {context} field {field} contains a placeholder")
    if len(text) < minimum_length:
        raise PermissionError(f"P5 {context} field {field} is incomplete")
    return text


def _required_human_timestamp(value: Any, *, field: str, context: str) -> str:
    text = _required_human_text(value, field=field, context=context)
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise PermissionError(
            f"P5 {context} field {field} must be an ISO-8601 timestamp with timezone"
        ) from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise PermissionError(
            f"P5 {context} field {field} must be an ISO-8601 timestamp with timezone"
        )
    return text


def _validate_fold_human_decision(item: Any, *, fold: int) -> dict[str, str]:
    context = f"fold {fold} human review"
    if not isinstance(item, Mapping):
        raise PermissionError(f"P5 {context} must be a JSON object")
    raw_decision = item.get("decision")
    if not isinstance(raw_decision, str):
        raise PermissionError(f"P5 {context} decision must be explicit text")
    decision = raw_decision.strip().upper()
    if decision not in _DECISIONS:
        raise ValueError(f"P5 fold {fold} decision is invalid")
    if decision == "UNKNOWN":
        raise PermissionError(f"P5 fold {fold} eligibility remains UNKNOWN")
    return {
        "decision": decision,
        "researcher_attestation": _required_human_text(
            item.get("researcher_attestation"), field="researcher_attestation",
            context=context, minimum_length=20,
        ),
        "reviewed_by": _required_human_text(
            item.get("reviewed_by"), field="reviewed_by", context=context,
        ),
        "reviewed_at": _required_human_timestamp(
            item.get("reviewed_at"), field="reviewed_at", context=context,
        ),
        "evidence_reference": _required_human_text(
            item.get("evidence_reference"), field="evidence_reference", context=context,
        ),
    }


def validate_protocol_approval_input(
    approval_input: Any, *, expected_pending_sha256: str | None = None,
) -> dict[str, str]:
    """Validate explicit human approval fields for creation and runtime gates."""
    context = "protocol human approval"
    if not isinstance(approval_input, Mapping):
        raise PermissionError(f"P5 {context} input must be a JSON object")
    reviewed_sha = _required_human_text(
        approval_input.get("reviewed_pending_manifest_sha256"),
        field="reviewed_pending_manifest_sha256", context=context,
    )
    if not _is_sha256(reviewed_sha):
        raise PermissionError(
            "P5 protocol human approval reviewed_pending_manifest_sha256 is invalid"
        )
    if expected_pending_sha256 is not None and reviewed_sha != expected_pending_sha256:
        raise PermissionError("P5 approval does not bind the exact pending manifest")
    return {
        "approved_by": _required_human_text(
            approval_input.get("approved_by"), field="approved_by", context=context,
        ),
        "approved_at": _required_human_timestamp(
            approval_input.get("approved_at"), field="approved_at", context=context,
        ),
        "approval_reference": _required_human_text(
            approval_input.get("approval_reference"),
            field="approval_reference", context=context,
        ),
        "reviewed_pending_manifest_sha256": reviewed_sha,
    }


def _validate_outer_binding(binding: Mapping[str, Any]) -> dict[str, Any]:
    assignment = binding.get("full_outer_assignment_sha256")
    subjects = binding.get("per_fold_subject_hashes")
    if not _is_sha256(assignment) or not isinstance(subjects, Mapping) or set(subjects) != {
        "0", "1", "2", "3", "4",
    } or any(not _is_sha256(value) for value in subjects.values()):
        raise ValueError("P5 fold review outer/subject hash binding is invalid")
    return {
        "full_outer_assignment_sha256": str(assignment),
        "per_fold_subject_hashes": {str(key): str(value) for key, value in sorted(subjects.items())},
    }


def build_fold_review_template(
    *,
    base_ledger: Mapping[str, Any],
    base_ledger_sha256: str,
    outer_binding: Mapping[str, Any],
    local_evidence: Mapping[str, str],
) -> dict[str, Any]:
    """Return a sealed UNKNOWN template; UNKNOWN can never authorize a fold."""
    parent_seal = validate_examined_fold_ledger(base_ledger)
    if not _is_sha256(base_ledger_sha256):
        raise ValueError("P5 base-ledger file hash is invalid")
    outer = _validate_outer_binding(outer_binding)
    if set(local_evidence) != {"2", "3", "4"}:
        raise ValueError("P5 local fold-exposure evidence is incomplete")
    return seal_record({
        "review_version": FOLD_REVIEW_TEMPLATE_VERSION,
        "status": "AWAITING_HUMAN_REVIEW",
        "base_ledger_file_sha256": str(base_ledger_sha256),
        "base_ledger_seal_sha256": parent_seal,
        "outer_binding": outer,
        "folds": {
            str(fold): {
                "fold": fold,
                "prior_exposure_evidence": str(local_evidence[str(fold)]),
                "researcher_attestation": None,
                "decision": "UNKNOWN",
                "reviewed_by": None,
                "reviewed_at": None,
                "evidence_reference": None,
            }
            for fold in _CANDIDATES
        },
        "unknown_prevents_authorization": True,
        "researcher_decision_inferred": False,
    })


def build_reviewed_ledger(
    *,
    base_ledger: Mapping[str, Any],
    base_ledger_sha256: str,
    outer_binding: Mapping[str, Any],
    decisions: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Create a new in-memory reviewed ledger from complete explicit input."""
    parent_seal = validate_examined_fold_ledger(base_ledger)
    if not _is_sha256(base_ledger_sha256):
        raise ValueError("P5 base-ledger file hash is invalid")
    outer = _validate_outer_binding(outer_binding)
    if set(decisions) != {"2", "3", "4"}:
        raise ValueError("P5 candidate-fold decisions are incomplete")
    reviewed = copy.deepcopy(dict(base_ledger))
    reviewed.pop("seal_sha256", None)
    for fold in _CANDIDATES:
        item = _validate_fold_human_decision(decisions[str(fold)], fold=fold)
        reviewed["folds"][str(fold)] = {
            "fold": fold,
            "status": item["decision"],
            "examined_during": None,
            "evidence": item["evidence_reference"],
            "reviewed_by": item["reviewed_by"],
            "reviewed_at": item["reviewed_at"],
            "review_reference": item["evidence_reference"],
            "researcher_attestation": item["researcher_attestation"],
        }
    reviewed["ledger_revision_version"] = REVIEWED_LEDGER_VERSION
    reviewed["review_binding"] = {
        "parent_ledger_file_sha256": str(base_ledger_sha256),
        "parent_ledger_seal_sha256": parent_seal,
        **outer,
    }
    reviewed["purpose"] = "Immutable human-reviewed P5 outer-fold eligibility record"
    result = seal_record(reviewed)
    validate_reviewed_ledger(result, outer_binding=outer)
    return result


def validate_reviewed_ledger(
    record: Mapping[str, Any], *, outer_binding: Mapping[str, Any] | None = None,
) -> str:
    """Validate the v2 review extension without changing the frozen v1 schema."""
    seal = validate_examined_fold_ledger(record)
    if record.get("ledger_revision_version") != REVIEWED_LEDGER_VERSION:
        raise ValueError("P5 reviewed-ledger version is incompatible")
    binding = record.get("review_binding")
    if not isinstance(binding, Mapping) or not _is_sha256(
        binding.get("parent_ledger_file_sha256")
    ) or not _is_sha256(binding.get("parent_ledger_seal_sha256")):
        raise ValueError("P5 reviewed-ledger review binding is incomplete")
    observed = _validate_outer_binding(binding)
    if outer_binding is not None and observed != _validate_outer_binding(outer_binding):
        raise ValueError("P5 reviewed-ledger subject hashes differ from the frozen assignment")
    for fold in _CANDIDATES:
        item = record["folds"][str(fold)]
        if item.get("status") not in {"ELIGIBLE", "INELIGIBLE"}:
            raise ValueError("P5 reviewed ledger cannot retain a partial candidate review")
        context = f"fold {fold} human review"
        try:
            _required_human_text(
                item.get("researcher_attestation"), field="researcher_attestation",
                context=context, minimum_length=20,
            )
            _required_human_text(item.get("reviewed_by"), field="reviewed_by", context=context)
            _required_human_timestamp(item.get("reviewed_at"), field="reviewed_at", context=context)
            evidence = _required_human_text(
                item.get("evidence"), field="evidence", context=context,
            )
            reference = _required_human_text(
                item.get("review_reference"), field="review_reference", context=context,
            )
        except PermissionError as exc:
            raise ValueError(str(exc)) from exc
        if evidence != reference:
            raise ValueError(f"P5 {context} evidence/reference mismatch")
    return seal


def build_approved_protocol(
    *,
    pending_manifest: Mapping[str, Any],
    reviewed_ledger: Mapping[str, Any],
    reviewed_ledger_sha256: str,
    source_binding: Mapping[str, Any],
    approval_input: Mapping[str, Any],
) -> dict[str, Any]:
    """Bind explicit human approval to one exact pending manifest."""
    validate_reviewed_ledger(reviewed_ledger, outer_binding={
        "full_outer_assignment_sha256": source_binding.get("full_outer_assignment_sha256"),
        "per_fold_subject_hashes": source_binding.get("per_fold_subject_hashes"),
    })
    validate_phase2b_protocol(
        pending_manifest, reviewed_ledger, reviewed_ledger_sha256,
        source_binding=source_binding, require_approved=False,
    )
    approval = validate_protocol_approval_input(
        approval_input, expected_pending_sha256=pending_manifest["seal_sha256"],
    )
    approved = copy.deepcopy(dict(pending_manifest))
    approved.pop("seal_sha256", None)
    approved["status"] = "APPROVED_EXECUTABLE"
    approved["approval"] = {
        "status": "APPROVED",
        "approved_by": approval["approved_by"],
        "approved_at": approval["approved_at"],
        "approval_reference": approval["approval_reference"],
        "reviewed_pending_manifest_sha256": approval["reviewed_pending_manifest_sha256"],
    }
    result = seal_record(approved)
    validate_phase2b_protocol(
        result, reviewed_ledger, reviewed_ledger_sha256,
        source_binding=source_binding, require_approved=True,
    )
    return result


def _load_json(path: str | Path) -> dict[str, Any]:
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError("P5 human-review input must be a JSON object")
    return document


def _outer_binding_from_marker(path: str | Path) -> dict[str, Any]:
    marker = _load_json(path)
    verify_record_seal(marker, label="P5 frozen outer-assignment marker")
    metadata = marker.get("metadata", {})
    return _validate_outer_binding({
        "full_outer_assignment_sha256": metadata.get("full_outer_assignment_sha256"),
        "per_fold_subject_hashes": metadata.get("per_fold_subject_hashes"),
    })


def _write_new_protocol_json(path: str | Path, record: Mapping[str, Any]) -> Path:
    destination = Path(path).expanduser().resolve()
    protocol_root = (Path(__file__).resolve().parent / "protocol").resolve()
    if destination.parent != protocol_root:
        raise ValueError("P5 review/approval outputs must be direct children of p5/protocol")
    if destination.exists():
        raise FileExistsError(f"P5 immutable review/approval output already exists: {destination}")
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(json.dumps(dict(record), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, destination)
    return destination


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    template = commands.add_parser("create-review-template", allow_abbrev=False)
    template.add_argument("--base-ledger", required=True)
    template.add_argument("--outer-assignment-marker", required=True)
    template.add_argument("--local-evidence", required=True)
    template.add_argument("--output", required=True)
    reviewed = commands.add_parser("create-reviewed-ledger", allow_abbrev=False)
    reviewed.add_argument("--base-ledger", required=True)
    reviewed.add_argument("--outer-assignment-marker", required=True)
    reviewed.add_argument("--decisions", required=True)
    reviewed.add_argument("--output", required=True)
    pending = commands.add_parser("create-pending-manifest", allow_abbrev=False)
    pending.add_argument("--ledger", required=True)
    pending.add_argument("--artifact-root", required=True)
    pending.add_argument("--output", required=True)
    approved = commands.add_parser("create-approved-manifest", allow_abbrev=False)
    approved.add_argument("--pending", required=True)
    approved.add_argument("--ledger", required=True)
    approved.add_argument("--artifact-root", required=True)
    approved.add_argument("--approval-input", required=True)
    approved.add_argument("--output", required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_arguments(argv)
    if args.command in {"create-review-template", "create-reviewed-ledger"}:
        ledger, ledger_sha = load_examined_fold_ledger(args.base_ledger)
        outer = _outer_binding_from_marker(args.outer_assignment_marker)
        if args.command == "create-review-template":
            result = build_fold_review_template(
                base_ledger=ledger, base_ledger_sha256=ledger_sha,
                outer_binding=outer, local_evidence=_load_json(args.local_evidence),
            )
        else:
            result = build_reviewed_ledger(
                base_ledger=ledger, base_ledger_sha256=ledger_sha,
                outer_binding=outer, decisions=_load_json(args.decisions),
            )
    else:
        ledger, ledger_sha = load_examined_fold_ledger(args.ledger)
        preflight = preflight_corrected_source(args.artifact_root)
        source_binding = preflight.protocol_source_binding()
        if args.command == "create-pending-manifest":
            result = build_phase2b_pending_protocol(
                ledger_sha256=ledger_sha, source_binding=source_binding,
                candidate_fold_status={
                    str(fold): str(ledger["folds"][str(fold)]["status"])
                    for fold in _CANDIDATES
                },
            )
        else:
            pending = load_phase2b_protocol(args.pending)
            result = build_approved_protocol(
                pending_manifest=pending, reviewed_ledger=ledger,
                reviewed_ledger_sha256=ledger_sha, source_binding=source_binding,
                approval_input=_load_json(args.approval_input),
            )
    destination = _write_new_protocol_json(args.output, result)
    return {
        "status": "created_from_explicit_human_input",
        "path": str(destination),
        "seal_sha256": result["seal_sha256"],
        "automatic_approval": False,
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, sort_keys=True), flush=True)
