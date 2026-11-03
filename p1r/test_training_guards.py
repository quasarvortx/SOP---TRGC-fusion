from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from p1.verification import assert_nonnegative_loss, positive_class_weight
from p1r.runtime import (
    artifact_root_from_environment,
    expected_split_count,
    selected_splits,
)


class ArtifactIsolationTests(unittest.TestCase):
    def test_corrected_artifact_root_requires_marker_and_rejects_historical_root(self):
        project = Path(__file__).resolve().parents[1]
        with self.assertRaisesRegex(ValueError, "historical project root"):
            artifact_root_from_environment(project, {"TRCG_ARTIFACT_ROOT": str(project)})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(FileNotFoundError, "p1r_run.json"):
                artifact_root_from_environment(project, {"TRCG_ARTIFACT_ROOT": str(root)})
            (root / "p1r_run.json").write_text(
                json.dumps({"pipeline_version": "p1r-v1", "historical_artifacts_reused": False}),
                encoding="utf-8",
            )
            self.assertEqual(artifact_root_from_environment(project, {
                "TRCG_ARTIFACT_ROOT": str(root)
            }), root.resolve())

    def test_development_splits_do_not_open_test_unless_explicit(self):
        self.assertEqual(selected_splits(include_test=False), ("train", "val"))
        self.assertEqual(selected_splits(include_test=True), ("train", "val", "test"))

    def test_expected_evaluation_count_comes_from_repaired_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.csv"
            pd.DataFrame({"split": ["train", "train", "val", "test"]}).to_csv(path, index=False)
            self.assertEqual(expected_split_count(path, "val"), 1)
            self.assertEqual(expected_split_count(path, "test"), 1)


class BCERegressionTests(unittest.TestCase):
    def test_actual_training_labels_produce_positive_weight_and_nonnegative_bce(self):
        labels = np.array([0, 0, 0, 1], dtype=np.int64)
        weight = positive_class_weight(labels)
        self.assertEqual(weight, 3.0)
        logits = torch.tensor([-2.0, 1.0, 0.5, -3.0], requires_grad=True)
        targets = torch.tensor(labels, dtype=torch.float32)
        loss = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight))(logits, targets)
        self.assertGreaterEqual(assert_nonnegative_loss(loss), 0.0)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_negative_pos_weight_reproduces_and_guard_rejects_negative_bce(self):
        loss = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(-1.0))(
            torch.tensor([-10.0]), torch.tensor([1.0])
        )
        self.assertLess(loss.item(), 0.0)
        with self.assertRaisesRegex(FloatingPointError, "negative training objective"):
            assert_nonnegative_loss(loss)


if __name__ == "__main__":
    unittest.main()
