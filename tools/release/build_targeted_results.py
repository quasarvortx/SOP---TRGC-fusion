"""Authenticate and project the reviewed aggregate-only targeted results."""

from __future__ import annotations

import argparse
import csv
import json
import re
from hashlib import sha256
from pathlib import Path


EXPECTED = {
    "fusion_parameter_counts.csv": {"sha256": "080eaaed2acaaaca249e7f61c4047850080577f8ca53826d243a15204111f721", "rows": 4, "header": ["allocated_fusion_slots", "model", "nominal_requires_grad_slots", "positive_control_max_abs_change", "structurally_active_prediction_slots", "structurally_active_trainable_prediction_slots", "synthetic_inactive_perturbation_max_abs_error"]},
    "materiality_long.csv": {"sha256": "9e60858d805d4a0b0a12c9e4fe83ee9b6ce41d991aaa1f7760a7fc0b676ba696", "rows": 19271, "header": ["scope", "audit_key", "counter", "value"]},
    "outer_metrics.csv": {"sha256": "b7b1e39fc2442b9ddb975f6d76f4c66961ad0aa0a1811c34134ed9a967c021bc", "rows": 20, "header": ["version", "model", "score_type", "auprc", "auroc", "brier", "log_loss"]},
    "paired_statistics.csv": {"sha256": "e8f1a730d69e010950a81e9e64d784a5a9fefbc59b1b2761e9af2af8de3f6cf3", "rows": 20, "header": ["after", "before", "difference", "metric", "model", "p", "p_holm", "point_estimate_review_flag", "practical_review_threshold", "ci95_low", "ci95_high"]},
    "substitution_brier.csv": {"sha256": "8d00cf4d2867d7a6711ea9e36e418d30fbfc07bc0543259d9d45bf33a5bd0ec2", "rows": 10, "header": ["condition", "model", "matched_brier", "mean_substituted_brier", "brier_deterioration"]},
    "substitution_contrasts.csv": {"sha256": "91a77b11c0e3de4a233c1b77bcb0403341f7b76ca0af741a5b0d0b0d8a602bfd", "rows": 9, "header": ["contrast", "difference", "p", "p_holm", "ci95_low", "ci95_high"]},
}

IDENTIFIERS = {"patient_id", "subject_id", "stay_id", "hadm_id", "study_id", "dicom_id", "admission_id"}
PRIVATE_PATH = re.compile(
    r"(?:[A-Za-z]:\\+(?:" + "Users|MedModWork" + r")\\+|/" + "home/|/" + "Users/)",
    re.IGNORECASE,
)


def project(source: Path, output: Path, expected=EXPECTED) -> dict:
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    if {p.name for p in source.iterdir() if p.is_file()} != set(expected):
        raise ValueError("source file set does not match the allowlist")

    verified = {}
    for name, rule in expected.items():
        payload = (source / name).read_bytes()
        digest = sha256(payload).hexdigest()
        if digest != rule["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {name}")
        text = payload.decode("utf-8-sig")
        if PRIVATE_PATH.search(text):
            raise ValueError(f"private path found in {name}")
        rows = list(csv.reader(text.splitlines()))
        header = rows[0]
        if header != rule["header"]:
            raise ValueError(f"header mismatch for {name}")
        if IDENTIFIERS.intersection(h.lower() for h in header):
            raise ValueError(f"identifier column found in {name}")
        if len(rows) - 1 != rule["rows"]:
            raise ValueError(f"row count mismatch for {name}")
        verified[name] = {"sha256": digest, "rows": rule["rows"], "header": header}

    output.mkdir(parents=True)
    for name in expected:
        (output / name).write_bytes((source / name).read_bytes())
    provenance = {
        "aggregate_only": True,
        "clinical_inputs_included": False,
        "numeric_rounding": False,
        "projection": "byte-preserving authenticated allowlist",
        "files": verified,
    }
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    return provenance


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    project(args.source, args.output)


if __name__ == "__main__":
    main()
