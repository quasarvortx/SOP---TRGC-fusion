import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


class CorrectedFeatureAdapterTests(unittest.TestCase):
    def test_feature_cache_is_joined_to_active_manifest_by_stay_id(self):
        from p2_preparation.p1r_adapter import load_feature_bundle

        package_root = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory(dir=package_root) as tmp:
            root = Path(tmp)
            (root / "cache").mkdir()
            (root / "p1r_run.json").write_text(json.dumps({
                "pipeline_version": "p1r-v1",
                "historical_artifacts_reused": False,
                "historical_test_for_development": False,
            }), encoding="utf-8")
            pd.DataFrame({
                "stay_id": ["s1", "s2"], "subject_id": ["p1", "p2"],
                "label": [0, 1], "split": ["val", "val"],
            }).to_csv(root / "cache" / "trcg_manifest.csv", index=False)
            np.savez_compressed(
                root / "cache" / "trcg_stage11_seed42_val_features.npz",
                stay_id=np.array(["s2", "s1"]), subject_id=np.array(["p2", "p1"]),
                label=np.array([1, 0]), source_seed=np.array([42]),
                ehr_at_48=np.zeros((2, 128)), ehr_at_cxr=np.zeros((2, 128)),
                cxr=np.zeros((2, 512)), cxr_age=np.array([1.0, 2.0]),
                anchor_valid=np.ones(2), ehr_quality=np.zeros((2, 5)),
                cxr_entropy=np.array([0.2, 0.3]),
            )

            bundle = load_feature_bundle(root, seed=42, split="val")
            self.assertEqual(bundle.stay_ids.tolist(), ["s2", "s1"])
            self.assertEqual(bundle.subject_ids.tolist(), ["p2", "p1"])
            self.assertEqual(bundle.labels.tolist(), [1, 0])
            self.assertEqual(bundle.features["cxr"].shape, (2, 512))

    def test_test_feature_access_is_denied_before_path_lookup(self):
        from p2_preparation.p1r_adapter import load_feature_bundle

        with self.assertRaisesRegex(PermissionError, "explicitly authorized"):
            load_feature_bundle(
                "does-not-exist", seed=42, split="test",
                allow_retrospective_test=False,
            )


if __name__ == "__main__":
    unittest.main()
