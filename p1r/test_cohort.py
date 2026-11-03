from __future__ import annotations

import unittest

import pandas as pd

from p1r.cohort import classify_outcome, repair_manifest


class OutcomeEligibilityTests(unittest.TestCase):
    def setUp(self):
        self.intime = pd.Timestamp("2020-01-01 00:00:00")
        self.prediction = self.intime + pd.Timedelta(hours=48)
        self.after = self.prediction + pd.Timedelta(seconds=1)

    def classify(self, **overrides):
        values = dict(
            intime=self.intime,
            outtime=self.after,
            dischtime=self.after,
            deathtime=pd.NaT,
            dod_raw=None,
            source_label=0,
        )
        values.update(overrides)
        return classify_outcome(**values)

    def test_terminal_event_exactly_at_prediction_is_excluded(self):
        for field in ("outtime", "dischtime", "deathtime"):
            with self.subTest(field=field):
                result = self.classify(**{field: self.prediction})
                self.assertFalse(result["eligible"])
                self.assertIn(f"{field}_at_or_before_prediction", result["exclusion_reasons"])

    def test_terminal_events_after_prediction_are_eligible(self):
        result = self.classify(deathtime=self.after, source_label=1)
        self.assertTrue(result["eligible"])
        self.assertEqual(result["exclusion_reasons"], [])

    def test_missing_required_timestamps_fail_closed(self):
        for field in ("intime", "outtime", "dischtime"):
            with self.subTest(field=field):
                result = self.classify(**{field: pd.NaT})
                self.assertFalse(result["eligible"])
                self.assertIn(f"missing_{field}", result["ambiguities"])

    def test_date_only_dod_at_prediction_is_documented_without_inventing_time(self):
        result = self.classify(source_label=1, dod_raw="2020-01-03")
        self.assertTrue(result["eligible"])
        self.assertIn("date_only_dod_not_orderable_at_prediction", result["ambiguities"])


class ManifestRepairTests(unittest.TestCase):
    def test_repair_recomputes_exact_cxr_hour_preserves_labels_and_grouping(self):
        manifest = pd.DataFrame(
            [
                dict(subject_id="1", stay_id="11", split="train", label=1,
                     icu_intime="2020-01-01 00:00:00", cxr_datetime="2020-01-02 23:59:59",
                     cxr_hour=48.0, prediction_hour=48.0, cxr_age=0.0,
                     dicom_id="a", study_id="101", ehr_path="ehr-a", cxr_path="cxr-a"),
                dict(subject_id="2", stay_id="22", split="val", label=0,
                     icu_intime="2020-02-01 00:00:00", cxr_datetime="2020-02-02 00:00:00",
                     cxr_hour=24.0, prediction_hour=48.0, cxr_age=24.0,
                     dicom_id="b", study_id="102", ehr_path="ehr-b", cxr_path="cxr-b"),
            ]
        )
        stays = pd.DataFrame(
            [
                dict(subject_id="1", stay_id="11", intime="2020-01-01 00:00:00",
                     outtime="2020-01-04 00:00:00", dischtime="2020-01-04 00:00:00",
                     deathtime="2020-01-03 12:00:00", dod="2020-01-03",
                     mortality_inhospital=1),
                dict(subject_id="2", stay_id="22", intime="2020-02-01 00:00:00",
                     outtime="2020-02-04 00:00:00", dischtime="2020-02-02 00:00:00",
                     deathtime=None, dod=None, mortality_inhospital=0),
            ]
        )

        repaired, exclusions, audit = repair_manifest(manifest, stays)

        self.assertEqual(repaired.stay_id.astype(str).tolist(), ["11"])
        self.assertEqual(repaired.label.tolist(), [1])
        self.assertAlmostEqual(repaired.cxr_hour.iloc[0], 47.9997222222)
        self.assertAlmostEqual(repaired.cxr_age.iloc[0], 0.0002777778)
        self.assertEqual(exclusions.stay_id.astype(str).tolist(), ["22"])
        self.assertEqual(audit["excluded_at_or_before_prediction"], 1)
        self.assertEqual(audit["label_mismatches"], 0)

    def test_repair_rejects_subject_leakage(self):
        manifest = pd.DataFrame([
            dict(subject_id="1", stay_id="11", split="train", label=0,
                 icu_intime="2020-01-01", cxr_datetime="2020-01-01 01:00", cxr_hour=1,
                 prediction_hour=48, cxr_age=47, dicom_id="a", study_id="1",
                 ehr_path="a", cxr_path="a"),
            dict(subject_id="1", stay_id="12", split="val", label=0,
                 icu_intime="2020-02-01", cxr_datetime="2020-02-01 01:00", cxr_hour=1,
                 prediction_hour=48, cxr_age=47, dicom_id="b", study_id="2",
                 ehr_path="b", cxr_path="b"),
        ])
        stays = pd.DataFrame([
            dict(subject_id="1", stay_id="11", intime="2020-01-01", outtime="2020-01-04",
                 dischtime="2020-01-04", deathtime=None, dod=None, mortality_inhospital=0),
            dict(subject_id="1", stay_id="12", intime="2020-02-01", outtime="2020-02-04",
                 dischtime="2020-02-04", deathtime=None, dod=None, mortality_inhospital=0),
        ])
        with self.assertRaisesRegex(ValueError, "subject leakage"):
            repair_manifest(manifest, stays)


if __name__ == "__main__":
    unittest.main()
