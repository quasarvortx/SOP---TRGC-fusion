from __future__ import annotations

import ast
import importlib
from pathlib import Path
import unittest

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def verification_module(test_case: unittest.TestCase):
    try:
        return importlib.import_module("p1.verification")
    except ImportError as exc:
        test_case.fail(f"P1 verification rules are missing: {exc}")


class VerificationRulesTest(unittest.TestCase):
    def test_observation_window_is_closed_at_exactly_48_hours(self):
        verification = verification_module(self)
        values = np.array([
            -np.finfo(float).eps,
            0.0,
            np.nextafter(48.0, 0.0),
            48.0,
            np.nextafter(48.0, np.inf),
        ])
        self.assertEqual(
            verification.within_observation_window(values).tolist(),
            [False, True, True, True, False],
        )

    def test_outcome_eligibility_rejects_events_at_prediction_timestamp(self):
        verification = verification_module(self)
        intime = pd.Timestamp("2026-01-01T00:00:00")
        exactly_48 = intime + pd.Timedelta(hours=48)
        after_48 = exactly_48 + pd.Timedelta(microseconds=1)

        self.assertTrue(verification.outcome_eligibility(
            intime=intime, icu_outtime=after_48, dischtime=after_48,
            deathtime=pd.NaT,
        )["eligible"])
        result = verification.outcome_eligibility(
            intime=intime, icu_outtime=after_48, dischtime=after_48,
            deathtime=exactly_48,
        )
        self.assertFalse(result["eligible"])
        self.assertEqual(result["reason"], "death_at_or_before_prediction")

    def test_negative_training_loss_is_rejected(self):
        verification = verification_module(self)
        self.assertEqual(verification.assert_nonnegative_loss(0.0), 0.0)
        with self.assertRaisesRegex(FloatingPointError, "negative training objective"):
            verification.assert_nonnegative_loss(-0.01)

    def test_positive_class_weight_uses_label_count_not_container_keys(self):
        verification = verification_module(self)
        self.assertTrue(
            hasattr(verification, "positive_class_weight"),
            "positive_class_weight is missing",
        )
        labels = np.array([0, 0, 0, 1], dtype=np.int64)
        self.assertEqual(verification.positive_class_weight(labels), 3.0)
        with self.assertRaisesRegex(ValueError, "binary"):
            verification.positive_class_weight(np.array([0, 2]))

    def test_development_folds_are_deterministic_and_subject_grouped(self):
        verification = verification_module(self)
        rows = []
        for subject in range(30):
            for stay in range(1 + (subject % 3 == 0)):
                rows.append({
                    "stay_id": f"{subject}-{stay}",
                    "subject_id": str(subject),
                    "label": int(subject % 5 == 0),
                })
        cohort = pd.DataFrame(rows)
        first = verification.assign_development_folds(cohort, n_splits=5, seed=1401)
        second = verification.assign_development_folds(cohort, n_splits=5, seed=1401)
        self.assertEqual(first.fold.tolist(), second.fold.tolist())
        self.assertEqual(first.groupby("subject_id").fold.nunique().max(), 1)
        self.assertEqual(sorted(first.fold.unique().tolist()), [0, 1, 2, 3, 4])

    def test_historical_fusion_trainers_call_the_nonnegative_loss_guard(self):
        for relative_path in (
            "scripts/30_stage11_train_fusion.py",
            "scripts/35_stage12_train_fusion.py",
        ):
            with self.subTest(relative_path=relative_path):
                tree = ast.parse((ROOT / relative_path).read_text(encoding="utf-8"))
                calls = {
                    node.func.id
                    for node in ast.walk(tree)
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                }
                self.assertIn("assert_nonnegative_loss", calls)
                self.assertIn("positive_class_weight", calls)


if __name__ == "__main__":
    unittest.main()
