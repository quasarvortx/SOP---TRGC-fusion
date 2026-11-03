import unittest

import pandas as pd


class PredictionAlignmentTests(unittest.TestCase):
    def test_predictions_are_aligned_by_stay_not_row_position(self):
        from p2_preparation.alignment import align_prediction_frames

        ehr = pd.DataFrame({
            "stay_id": ["s2", "s1"], "subject_id": ["p2", "p1"],
            "label": [1, 0], "ehr_probability": [0.8, 0.1],
        })
        fusion = pd.DataFrame({
            "stay_id": ["s1", "s2"], "subject_id": ["p1", "p2"],
            "label": [0, 1], "fusion_probability": [0.2, 0.9],
        })

        paired = align_prediction_frames(ehr, fusion)
        self.assertEqual(paired.stay_id.tolist(), ["s1", "s2"])
        self.assertEqual(paired.ehr_probability.tolist(), [0.1, 0.8])
        self.assertEqual(paired.fusion_probability.tolist(), [0.2, 0.9])
        self.assertEqual(paired.label.tolist(), [0, 1])

    def test_label_or_subject_mismatch_is_rejected(self):
        from p2_preparation.alignment import align_prediction_frames

        ehr = pd.DataFrame({
            "stay_id": ["s1"], "subject_id": ["p1"], "label": [0],
            "ehr_probability": [0.1],
        })
        bad = pd.DataFrame({
            "stay_id": ["s1"], "subject_id": ["other"], "label": [1],
            "fusion_probability": [0.2],
        })
        with self.assertRaisesRegex(ValueError, "subject_id|label"):
            align_prediction_frames(ehr, bad)

    def test_duplicate_or_different_stay_sets_are_rejected(self):
        from p2_preparation.alignment import align_prediction_frames

        ehr = pd.DataFrame({
            "stay_id": ["s1", "s1"], "subject_id": ["p1", "p1"],
            "label": [0, 0], "ehr_probability": [0.1, 0.1],
        })
        fusion = pd.DataFrame({
            "stay_id": ["s1", "s2"], "subject_id": ["p1", "p2"],
            "label": [0, 1], "fusion_probability": [0.2, 0.8],
        })
        with self.assertRaisesRegex(ValueError, "duplicate"):
            align_prediction_frames(ehr, fusion)


if __name__ == "__main__":
    unittest.main()
