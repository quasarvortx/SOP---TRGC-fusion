import unittest

import numpy as np
import pandas as pd


class ErrorCorrectionTests(unittest.TestCase):
    def setUp(self):
        self.paired = pd.DataFrame({
            "stay_id": ["s1", "s2", "s3", "s4"],
            "subject_id": ["p1", "p2", "p3", "p4"],
            "label": [1, 0, 1, 0],
            "ehr_probability": [0.4, 0.6, 0.8, 0.2],
            "fusion_probability": [0.7, 0.3, 0.4, 0.8],
        })

    def test_corrections_harms_fp_fn_and_individual_scores_are_correct(self):
        from p2_preparation.error_correction import ThresholdSpec, error_correction_analysis

        threshold = ThresholdSpec(
            value=0.5, source_split="development", selection_method="locked Youden",
        )
        result = error_correction_analysis(
            self.paired, threshold, evaluation_split="test",
        )

        self.assertEqual(result.summary["ehr_errors_corrected"], 2)
        self.assertEqual(result.summary["ehr_correct_harmed"], 2)
        self.assertEqual(result.summary["false_positives_corrected"], 1)
        self.assertEqual(result.summary["false_positives_introduced"], 1)
        self.assertEqual(result.summary["false_negatives_corrected"], 1)
        self.assertEqual(result.summary["false_negatives_introduced"], 1)
        self.assertTrue(np.all(result.rows.individual_brier_improvement.iloc[:2] > 0))
        self.assertTrue(np.all(result.rows.individual_brier_improvement.iloc[2:] < 0))
        self.assertTrue(np.all(result.rows.individual_log_loss_improvement.iloc[:2] > 0))
        self.assertTrue(np.all(result.rows.individual_log_loss_improvement.iloc[2:] < 0))

    def test_threshold_must_be_locked_and_selected_away_from_evaluation_patients(self):
        from p2_preparation.error_correction import ThresholdSpec, error_correction_analysis

        for threshold in (
            ThresholdSpec(0.5, source_split="test", selection_method="bad"),
            ThresholdSpec(0.5, source_split="historical_test_fold", selection_method="bad"),
            ThresholdSpec(0.5, source_split="val", selection_method="bad", locked=False),
            ThresholdSpec(0.5, source_split="val", selection_method="bad"),
        ):
            with self.subTest(threshold=threshold):
                with self.assertRaisesRegex(ValueError, "threshold"):
                    error_correction_analysis(
                        self.paired, threshold, evaluation_split="val",
                    )


if __name__ == "__main__":
    unittest.main()
