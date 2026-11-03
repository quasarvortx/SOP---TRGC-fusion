import unittest

import numpy as np
import pandas as pd


def synthetic_predictions():
    return pd.DataFrame({
        "stay_id": ["s1", "s2", "s3", "s4", "s5", "s6"],
        "subject_id": ["p1", "p1", "p2", "p3", "p4", "p5"],
        "label": [0, 0, 0, 1, 1, 1],
        "ehr_probability": [0.4, 0.6, 0.5, 0.4, 0.6, 0.55],
        "fusion_probability": [0.1, 0.2, 0.15, 0.8, 0.9, 0.85],
    })


class PairedMetricTests(unittest.TestCase):
    def test_positive_difference_always_means_fusion_is_better(self):
        from p2_preparation.metrics import paired_metric_comparison

        result = paired_metric_comparison(synthetic_predictions())
        for metric in ("auroc", "auprc", "brier", "log_loss"):
            with self.subTest(metric=metric):
                self.assertGreater(result["improvement"][metric], 0)
        self.assertEqual(result["direction"], "positive_is_fusion_better")

    def test_subject_bootstrap_draw_keeps_all_stays_in_each_sampled_cluster(self):
        from p2_preparation.metrics import draw_subject_cluster_indices

        subjects = np.array(["A", "A", "B", "C", "C", "C"])
        selected = draw_subject_cluster_indices(subjects, np.random.default_rng(7))
        counts = np.bincount(selected, minlength=len(subjects))
        self.assertEqual(counts[0], counts[1])
        self.assertEqual(counts[3], counts[4])
        self.assertEqual(counts[4], counts[5])

    def test_clustered_bootstrap_is_reproducible_and_includes_all_four_metrics(self):
        from p2_preparation.metrics import subject_clustered_bootstrap

        first = subject_clustered_bootstrap(
            synthetic_predictions(), replicates=200, seed=912,
        )
        second = subject_clustered_bootstrap(
            synthetic_predictions(), replicates=200, seed=912,
        )
        self.assertEqual(first, second)
        self.assertGreaterEqual(first["valid_replicates"], 160)
        self.assertEqual(set(first["intervals"]), {"auroc", "auprc", "brier", "log_loss"})
        for interval in first["intervals"].values():
            self.assertLessEqual(interval["low"], interval["high"])


if __name__ == "__main__":
    unittest.main()
