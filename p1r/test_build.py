from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from p1r.build import build_cohort_artifacts, resolve_artifact_root


class BuildIsolationTests(unittest.TestCase):
    def test_historical_project_root_is_rejected_as_repair_output(self):
        root = Path(__file__).resolve().parents[1]
        with self.assertRaisesRegex(ValueError, "historical project root"):
            resolve_artifact_root(root)

    def test_cohort_artifacts_are_written_only_under_requested_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            historical = base / "historical.csv"
            stays = base / "all_stays.csv"
            output = base / "p1r-artifacts"
            pd.DataFrame([
                dict(subject_id=1, stay_id=11, split="train", label=0,
                     icu_intime="2020-01-01", cxr_datetime="2020-01-02",
                     cxr_hour=24, prediction_hour=48, cxr_age=24,
                     dicom_id="a", study_id=1, ehr_path="ehr", cxr_path="cxr")
            ]).to_csv(historical, index=False)
            pd.DataFrame([
                dict(subject_id=1, stay_id=11, intime="2020-01-01", outtime="2020-01-04",
                     dischtime="2020-01-04", deathtime=None, dod=None,
                     mortality_inhospital=0)
            ]).to_csv(stays, index=False)

            audit = build_cohort_artifacts(output, historical, stays)

            self.assertEqual(audit["corrected_stays"], 1)
            self.assertTrue((output / "cache" / "trcg_manifest.csv").is_file())
            self.assertTrue((output / "audits" / "cohort_audit.json").is_file())
            marker = json.loads((output / "p1r_run.json").read_text(encoding="utf-8"))
            self.assertEqual(marker["pipeline_version"], "p1r-v1")
            self.assertFalse((base / "cache").exists())


if __name__ == "__main__":
    unittest.main()
