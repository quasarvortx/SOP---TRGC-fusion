import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from p4.test_v2_protocol import synthetic_manifest


class V2CacheTests(unittest.TestCase):
    def setUp(self):
        from p4.v2_protocol import make_v2_split

        self.protocol = make_v2_split(
            synthetic_manifest(), seed=42, split_seed=12046,
            outer_folds=5, outer_fold=1, monitor_folds=4, monitor_fold=0,
        )

    def arrays(self, role="fit"):
        frame = self.protocol.manifest.loc[self.protocol.manifest.role.eq(role)]
        n = len(frame)
        return {
            "stay_id": frame.stay_id.astype(str).to_numpy(),
            "subject_id": frame.subject_id.astype(str).to_numpy(),
            "label": frame.label.to_numpy(dtype=np.int64),
            "clinical_signed": np.zeros((n, 10), dtype=np.float32),
            "quality_raw": np.zeros((n, 10), dtype=np.float32),
        }

    def test_valid_cache_round_trip(self):
        from p4.cache import load_v2_feature_cache, save_v2_feature_cache

        with tempfile.TemporaryDirectory(dir="p4") as tmp:
            allowed = Path(tmp)
            path = allowed / "generated" / "fit_context.npz"
            save_v2_feature_cache(
                path, self.arrays(), self.protocol, role="fit",
                preprocessing_hash="a" * 64,
                feature_versions={"clinical_change": "change-v1", "quality": "quality-v1"},
                resolved_config={"seed": 42}, allowed_root=allowed,
            )
            loaded = load_v2_feature_cache(
                path, self.protocol, role="fit", preprocessing_hash="a" * 64,
                feature_versions={"clinical_change": "change-v1", "quality": "quality-v1"},
                allowed_root=allowed,
            )
        np.testing.assert_array_equal(loaded["label"], self.arrays()["label"])

    def test_reordered_stays_and_changed_labels_are_rejected(self):
        from p4.cache import save_v2_feature_cache

        reordered = self.arrays()
        for key in reordered:
            reordered[key] = reordered[key][::-1]
        changed = self.arrays()
        changed["label"] = changed["label"].copy()
        changed["label"][0] = 1 - changed["label"][0]
        with tempfile.TemporaryDirectory(dir="p4") as tmp:
            allowed = Path(tmp)
            for name, arrays, message in (
                ("reordered", reordered, "stay order"),
                ("changed", changed, "labels"),
            ):
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, message):
                    save_v2_feature_cache(
                        allowed / "generated" / f"{name}.npz", arrays, self.protocol,
                        role="fit", preprocessing_hash="a" * 64,
                        feature_versions={"clinical_change": "change-v1"},
                        resolved_config={}, allowed_root=allowed,
                    )

    def test_cache_outside_generated_root_is_rejected(self):
        from p4.cache import save_v2_feature_cache

        with tempfile.TemporaryDirectory(dir="p4") as tmp:
            allowed = Path(tmp) / "allowed"
            outside = Path(tmp) / "outside.npz"
            with self.assertRaisesRegex(ValueError, "generated root"):
                save_v2_feature_cache(
                    outside, self.arrays(), self.protocol, role="fit",
                    preprocessing_hash="a" * 64,
                    feature_versions={"clinical_change": "change-v1"},
                    resolved_config={}, allowed_root=allowed,
                )

    def test_sidecar_protocol_feature_and_preprocessor_mismatch_are_rejected(self):
        from p4.cache import load_v2_feature_cache, save_v2_feature_cache

        with tempfile.TemporaryDirectory(dir="p4") as tmp:
            allowed = Path(tmp)
            path = allowed / "generated" / "fit_context.npz"
            save_v2_feature_cache(
                path, self.arrays(), self.protocol, role="fit",
                preprocessing_hash="a" * 64,
                feature_versions={"clinical_change": "change-v1"},
                resolved_config={}, allowed_root=allowed,
            )
            sidecar_path = path.with_suffix(".provenance.json")
            original = json.loads(sidecar_path.read_text("utf-8"))
            mutations = (
                ("protocol_version", "p3-clean-v1", "protocol"),
                ("split_fingerprint", "wrong-split", "split"),
                ("preprocessing_hash", "b" * 64, "preprocessing"),
                ("feature_versions", {"clinical_change": "change-v0"}, "feature"),
                ("resolved_config", {"seed": 99}, "configuration"),
            )
            for field, value, message in mutations:
                with self.subTest(field=field):
                    changed = dict(original)
                    changed[field] = value
                    sidecar_path.write_text(json.dumps(changed), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, message):
                        load_v2_feature_cache(
                            path, self.protocol, role="fit",
                            preprocessing_hash="a" * 64,
                            feature_versions={"clinical_change": "change-v1"},
                            allowed_root=allowed,
                        )
            sidecar_path.write_text(json.dumps(original), encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
