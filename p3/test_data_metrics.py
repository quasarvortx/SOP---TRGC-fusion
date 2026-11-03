import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


class DevelopmentSplitTests(unittest.TestCase):
    def test_subject_grouped_fold_is_reproducible_and_isolated(self):
        from p3.data import make_development_split

        subjects = np.array([
            "A", "A", "B", "C", "D", "E", "F", "G", "H", "I",
            "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S",
        ])
        labels = np.array([0, 0, 1, 0, 1, 0, 1, 0, 1, 0,
                           1, 0, 1, 0, 1, 0, 1, 0, 1, 0])

        first = make_development_split(
            subjects, labels, n_splits=5, fold=2, split_seed=12046,
        )
        second = make_development_split(
            subjects, labels, n_splits=5, fold=2, split_seed=12046,
        )

        np.testing.assert_array_equal(first.train_indices, second.train_indices)
        np.testing.assert_array_equal(first.dev_indices, second.dev_indices)
        self.assertEqual(first.fingerprint, second.fingerprint)
        self.assertFalse(
            set(subjects[first.train_indices]) & set(subjects[first.dev_indices])
        )
        self.assertEqual(
            set(first.train_indices) | set(first.dev_indices), set(range(len(subjects)))
        )

    def test_invalid_fold_is_rejected(self):
        from p3.data import make_development_split

        with self.assertRaisesRegex(ValueError, "fold"):
            make_development_split(
                np.array(list("ABCDEFGHIJ")),
                np.array([0, 1] * 5),
                n_splits=5,
                fold=5,
                split_seed=1,
            )


class CorrectedTrainingFeatureTests(unittest.TestCase):
    def test_loads_only_corrected_training_cache_and_checks_manifest_alignment(self):
        from p3.data import load_corrected_training_features

        with tempfile.TemporaryDirectory(dir="p3") as tmp:
            root = Path(tmp)
            (root / "cache").mkdir()
            (root / "p1r_run.json").write_text(json.dumps({
                "pipeline_version": "p1r-v1",
                "historical_artifacts_reused": False,
                "historical_test_for_development": False,
            }), encoding="utf-8")
            stay = np.array(["s1", "s2"])
            subject = np.array(["A", "B"])
            labels = np.array([0, 1])
            np.savez_compressed(
                root / "cache" / "trcg_stage11_seed42_train_features.npz",
                stay_id=stay,
                subject_id=subject,
                label=labels,
                source_seed=np.array([42]),
                ehr_at_48=np.zeros((2, 128), dtype=np.float32),
                ehr_at_cxr=np.zeros((2, 128), dtype=np.float32),
                cxr=np.zeros((2, 512), dtype=np.float32),
                cxr_age=np.array([1.0, 24.0], dtype=np.float32),
                anchor_valid=np.ones(2, dtype=np.float32),
                ehr_quality=np.zeros((2, 5), dtype=np.float32),
                cxr_entropy=np.zeros(2, dtype=np.float32),
            )
            pd.DataFrame({
                "stay_id": stay,
                "subject_id": subject,
                "label": labels,
                "split": ["train", "train"],
                "cxr_hour": [47.0, 24.0],
                "cxr_path": ["a.jpg", "b.jpg"],
            }).to_csv(root / "cache" / "trcg_manifest.csv", index=False)

            bundle = load_corrected_training_features(root, seed=42)

            np.testing.assert_array_equal(bundle.stay_ids, stay)
            np.testing.assert_array_equal(bundle.subject_ids, subject)
            np.testing.assert_array_equal(bundle.labels, labels)
            np.testing.assert_array_equal(bundle.features["cxr_age"], [1.0, 24.0])

    def test_marker_that_allows_historical_reuse_is_rejected(self):
        from p3.data import load_corrected_training_features

        with tempfile.TemporaryDirectory(dir="p3") as tmp:
            root = Path(tmp)
            (root / "p1r_run.json").write_text(json.dumps({
                "pipeline_version": "p1r-v1",
                "historical_artifacts_reused": True,
                "historical_test_for_development": False,
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "historical artifact"):
                load_corrected_training_features(root, seed=42)


class MetricTests(unittest.TestCase):
    def test_reports_all_four_metrics_with_correct_directions(self):
        from p3.metrics import binary_metrics

        result = binary_metrics(
            np.array([0, 0, 1, 1]),
            np.array([0.1, 0.4, 0.35, 0.8]),
        )

        self.assertAlmostEqual(result["auroc"], 0.75)
        self.assertAlmostEqual(result["auprc"], 0.8333333333333333)
        self.assertAlmostEqual(result["brier"], 0.158125)
        self.assertAlmostEqual(result["log_loss"], 0.47228795380917615)

    def test_invalid_probabilities_are_rejected(self):
        from p3.metrics import binary_metrics

        with self.assertRaisesRegex(ValueError, "probabilities"):
            binary_metrics(np.array([0, 1]), np.array([0.2, 1.2]))


if __name__ == "__main__":
    unittest.main()
