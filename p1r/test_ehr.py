from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from p1r.ehr import VARIABLES, clean_episode, fit_preprocessor, build_stay


def episode(hours, **columns):
    frame = pd.DataFrame({"Hours": hours})
    for variable in VARIABLES:
        frame[variable] = columns.get(variable, [np.nan] * len(hours))
    return frame


class EHRCleaningTests(unittest.TestCase):
    def test_supported_units_are_normalized_before_range_rules(self):
        source = episode(
            [0, 1, 2],
            **{
                "Fraction inspired oxygen": [50.0, 0.4, 120.0],
                "Oxygen saturation": [0.95, 98.0, 120.0],
                "Temperature": [95.0, 37.0, 5445.56],
            },
        )
        cleaned, audit = clean_episode(source)
        self.assertAlmostEqual(cleaned.loc[0, "Fraction inspired oxygen"], 0.5)
        self.assertTrue(np.isnan(cleaned.loc[2, "Fraction inspired oxygen"]))
        self.assertAlmostEqual(cleaned.loc[0, "Oxygen saturation"], 95.0)
        self.assertEqual(cleaned.loc[2, "Oxygen saturation"], 100.0)
        self.assertAlmostEqual(cleaned.loc[0, "Temperature"], 35.0)
        self.assertTrue(np.isnan(cleaned.loc[2, "Temperature"]))
        self.assertEqual(audit["Fraction inspired oxygen"]["unit_converted"], 2)
        self.assertEqual(audit["Oxygen saturation"]["unit_converted"], 1)
        self.assertEqual(audit["Temperature"]["unit_converted"], 1)

    def test_medmod_outliers_are_missing_and_valid_edges_are_clipped(self):
        source = episode(
            [0, 1, 2, 3],
            **{
                "Glucose": [999999.0, -1.0, 10.0, 2500.0],
                "Mean blood pressure": [-22767.0, 5.0, 75.0, 1234570.0],
                "pH": [5.0, 6.4, 7.4, 999999.0],
            },
        )
        cleaned, audit = clean_episode(source)
        self.assertTrue(np.isnan(cleaned.loc[0, "Glucose"]))
        self.assertTrue(np.isnan(cleaned.loc[1, "Glucose"]))
        self.assertEqual(cleaned.loc[2, "Glucose"], 33.0)
        self.assertTrue(np.isnan(cleaned.loc[3, "Glucose"]))
        self.assertTrue(np.isnan(cleaned.loc[0, "Mean blood pressure"]))
        self.assertEqual(cleaned.loc[1, "Mean blood pressure"], 14.0)
        self.assertTrue(np.isnan(cleaned.loc[3, "Mean blood pressure"]))
        self.assertTrue(np.isnan(cleaned.loc[0, "pH"]))
        self.assertTrue(np.isnan(cleaned.loc[3, "pH"]))
        self.assertEqual(audit["Glucose"]["masked_outlier"], 3)
        self.assertEqual(audit["Glucose"]["clipped_valid_range"], 1)

    def test_fitted_statistics_use_repaired_training_rows_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_path = root / "train.csv"
            val_path = root / "val.csv"
            episode([0, 1, 2], **{"Glucose": [100.0, 200.0, 999999.0]}).to_csv(train_path, index=False)
            episode([0], **{"Glucose": [1000.0]}).to_csv(val_path, index=False)
            manifest = pd.DataFrame([
                {"split": "train", "stay_id": "1", "ehr_path": str(train_path)},
                {"split": "val", "stay_id": "2", "ehr_path": str(val_path)},
            ])
            fitted = fit_preprocessor(manifest)
        stats = fitted["numeric_stats"]["Glucose"]
        self.assertEqual(stats["count"], 2)
        self.assertEqual(stats["mean"], 150.0)
        self.assertEqual(stats["std"], 50.0)
        self.assertEqual(fitted["fit_split"], "train")

    def test_mask_is_computed_after_cleaning(self):
        frame = episode([0, 1], **{"Glucose": [999999.0, 150.0]})
        fitted = fit_preprocessor(pd.DataFrame([
            {"split": "train", "stay_id": "1", "ehr_path": "unused"}
        ]), episode_loader=lambda _: frame)
        row = pd.Series(dict(subject_id=1, stay_id=1, label=0, cxr_hour=1.0,
                             cxr_age=47.0, cxr_path="cxr", ehr_path="unused"))
        sample = build_stay(row, fitted, episode_loader=lambda _: frame)
        index = VARIABLES.index("Glucose")
        self.assertEqual(sample["mask"][:, index].tolist(), [0.0, 1.0])
        self.assertEqual(sample["values"][0, index].item(), 0.0)
        self.assertTrue(np.isfinite(sample["values"].numpy()).all())


if __name__ == "__main__":
    unittest.main()
