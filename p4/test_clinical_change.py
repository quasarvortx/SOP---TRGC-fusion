import unittest

import numpy as np
import pandas as pd

from p1r.ehr import NUMERIC, VARIABLES


def episode(rows):
    data = []
    for hours, values in rows:
        row = {name: np.nan for name in VARIABLES}
        row.update(values)
        row["Hours"] = hours
        data.append(row)
    return pd.DataFrame(data)


def numeric_stats(default_std=10.0):
    return {name: {"mean": 0.0, "std": default_std, "count": 10} for name in NUMERIC}


class ClinicalChangeBoundaryTests(unittest.TestCase):
    def test_image_time_is_pre_hour_48_is_post_and_future_is_excluded(self):
        from p4.clinical_change import extract_raw_clinical_change

        raw = extract_raw_clinical_change(episode([
            (24.0, {"Heart Rate": 80.0}),
            (24.5, {"Heart Rate": 90.0}),
            (48.0, {"Heart Rate": 110.0}),
            (48.1, {"Heart Rate": 300.0}),
        ]), cxr_hour=24.0)
        index = raw.variable_names.index("Heart Rate")
        self.assertEqual(raw.pre_values[index], 80.0)
        self.assertEqual(raw.post_values[index], 110.0)
        self.assertEqual(raw.post_observation_count, 2)

    def test_cxr_at_hour_48_has_no_post_interval(self):
        from p4.clinical_change import extract_raw_clinical_change

        raw = extract_raw_clinical_change(
            episode([(48.0, {"Heart Rate": 80.0})]), cxr_hour=48.0,
        )
        index = raw.variable_names.index("Heart Rate")
        self.assertEqual(raw.pre_available[index], 1.0)
        self.assertEqual(raw.post_available[index], 0.0)

    def test_out_of_range_cxr_time_is_rejected(self):
        from p4.clinical_change import extract_raw_clinical_change

        with self.assertRaisesRegex(ValueError, "CXR hour"):
            extract_raw_clinical_change(
                episode([(1.0, {"Heart Rate": 80.0})]), cxr_hour=49.0,
            )


class ClinicalChangeTransformTests(unittest.TestCase):
    def test_signed_absolute_mask_and_summaries_are_hand_calculated(self):
        from p4.clinical_change import (
            extract_raw_clinical_change,
            fit_clinical_change_scaler,
            transform_clinical_change,
        )

        raw = extract_raw_clinical_change(episode([
            (12.0, {"Heart Rate": 80.0, "Systolic blood pressure": 120.0}),
            (36.0, {"Heart Rate": 110.0, "Systolic blood pressure": 100.0}),
        ]), cxr_hour=24.0)
        scaler = fit_clinical_change_scaler([raw], numeric_stats())
        feature = transform_clinical_change(raw, scaler)
        hr = feature.variable_names.index("Heart Rate")
        sbp = feature.variable_names.index("Systolic blood pressure")
        self.assertEqual(feature.signed_standardized[hr], 3.0)
        self.assertEqual(feature.signed_standardized[sbp], -2.0)
        self.assertEqual(feature.absolute_standardized[hr], 3.0)
        self.assertEqual(feature.pair_mask[hr], 1.0)
        self.assertEqual(feature.change_magnitude, 2.5)
        self.assertEqual(feature.change_coverage, 0.2)
        self.assertEqual(feature.change_available, 1.0)

    def test_missing_change_is_distinct_from_measured_zero_change(self):
        from p4.clinical_change import (
            extract_raw_clinical_change,
            fit_clinical_change_scaler,
            transform_clinical_change,
        )

        zero = extract_raw_clinical_change(episode([
            (12.0, {"Heart Rate": 80.0}), (36.0, {"Heart Rate": 80.0}),
        ]), cxr_hour=24.0)
        missing = extract_raw_clinical_change(
            episode([(12.0, {"Heart Rate": 80.0})]), cxr_hour=24.0,
        )
        scaler = fit_clinical_change_scaler([zero, missing], numeric_stats())
        observed = transform_clinical_change(zero, scaler)
        absent = transform_clinical_change(missing, scaler)
        hr = observed.variable_names.index("Heart Rate")
        self.assertEqual(observed.signed_standardized[hr], 0.0)
        self.assertEqual(absent.signed_standardized[hr], 0.0)
        self.assertEqual(observed.pair_mask[hr], 1.0)
        self.assertEqual(absent.pair_mask[hr], 0.0)
        self.assertEqual(observed.change_available, 1.0)
        self.assertEqual(absent.change_available, 0.0)

    def test_standardized_change_is_clipped_to_ten(self):
        from p4.clinical_change import (
            extract_raw_clinical_change,
            fit_clinical_change_scaler,
            transform_clinical_change,
        )

        raw = extract_raw_clinical_change(episode([
            (12.0, {"Glucose": 50.0}), (36.0, {"Glucose": 250.0}),
        ]), cxr_hour=24.0)
        scaler = fit_clinical_change_scaler([raw], numeric_stats())
        feature = transform_clinical_change(raw, scaler)
        glucose = feature.variable_names.index("Glucose")
        self.assertEqual(feature.signed_standardized[glucose], 10.0)


if __name__ == "__main__":
    unittest.main()
