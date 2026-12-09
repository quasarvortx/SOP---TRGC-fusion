"""Sanitized subject-set identity checks for the P5 outer-fold audit.

This module deliberately returns counts and statuses only.  Subject identifiers
are accepted in memory so partitions can be compared, but are never included in
the returned audit record.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any, Iterable, Mapping


REQUIRED_EXAMINED = ("p3_fold0", "p4_fold1")
REQUIRED_CANDIDATES = ("p5_fold2", "p5_fold3", "p5_fold4")


def _subject_set(values: Iterable[Any]) -> set[str]:
    if isinstance(values, (str, bytes)):
        raise TypeError("a subject manifest must be an iterable of identifiers")
    return {str(value) for value in values}


def audit_subject_partitions(
    *,
    examined: Mapping[str, Iterable[Any]],
    candidates: Mapping[str, Iterable[Any]],
) -> dict[str, Any]:
    """Compare examined and candidate subject sets without returning identifiers.

    ``BLOCKED`` means a required historical/candidate manifest was unavailable or
    empty. ``FAIL`` means a supplied partition overlaps an examined set or is not
    internally disjoint. ``PASS`` only means that the set-identity checks passed;
    candidate folds intentionally remain pending manual eligibility review.
    """

    missing = [
        name
        for name in (*REQUIRED_EXAMINED, *REQUIRED_CANDIDATES)
        if name not in examined and name not in candidates
    ]
    if missing:
        return {
            "decision": "BLOCKED",
            "blocked_reasons": [f"missing required subject manifest: {name}" for name in missing],
            "identifiers_included": False,
        }

    try:
        examined_sets = {name: _subject_set(examined[name]) for name in REQUIRED_EXAMINED}
        candidate_sets = {
            name: _subject_set(candidates[name]) for name in REQUIRED_CANDIDATES
        }
    except (KeyError, TypeError) as exc:
        return {
            "decision": "BLOCKED",
            "blocked_reasons": [f"invalid required subject manifest: {type(exc).__name__}"],
            "identifiers_included": False,
        }

    empty = [
        name
        for name, values in {**examined_sets, **candidate_sets}.items()
        if not values
    ]
    if empty:
        return {
            "decision": "BLOCKED",
            "blocked_reasons": [f"empty required subject manifest: {name}" for name in empty],
            "identifiers_included": False,
        }

    intersections = {
        examined_name: {
            candidate_name: len(examined_values & candidate_values)
            for candidate_name, candidate_values in candidate_sets.items()
        }
        for examined_name, examined_values in examined_sets.items()
    }
    candidate_pairwise = {
        f"{left}__{right}": len(candidate_sets[left] & candidate_sets[right])
        for left, right in combinations(REQUIRED_CANDIDATES, 2)
    }
    examined_pairwise = len(examined_sets[REQUIRED_EXAMINED[0]] & examined_sets[REQUIRED_EXAMINED[1]])

    candidate_status = {}
    for candidate_name in REQUIRED_CANDIDATES:
        examined_overlap = sum(
            intersections[examined_name][candidate_name]
            for examined_name in REQUIRED_EXAMINED
        )
        candidate_status[candidate_name] = (
            "INELIGIBLE_EXAMINED_SUBJECT_OVERLAP"
            if examined_overlap
            else "PENDING_ELIGIBILITY_REVIEW"
        )

    candidate_pairwise_disjoint = all(count == 0 for count in candidate_pairwise.values())
    has_examined_candidate_overlap = any(
        count
        for by_candidate in intersections.values()
        for count in by_candidate.values()
    )
    decision = (
        "FAIL"
        if has_examined_candidate_overlap
        or not candidate_pairwise_disjoint
        or examined_pairwise != 0
        else "PASS"
    )

    return {
        "decision": decision,
        "set_sizes": {
            **{name: len(values) for name, values in examined_sets.items()},
            **{name: len(values) for name, values in candidate_sets.items()},
        },
        "intersections": intersections,
        "examined_pairwise_intersection": examined_pairwise,
        "candidate_pairwise_intersections": candidate_pairwise,
        "candidate_pairwise_disjoint": candidate_pairwise_disjoint,
        "candidate_status": candidate_status,
        "identifiers_included": False,
    }
