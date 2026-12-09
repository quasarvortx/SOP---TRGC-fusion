import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from p1r.ehr import VARIABLES


def synthetic_manifest(subject_count: int = 50) -> pd.DataFrame:
    rows = []
    for subject in range(subject_count):
        for stay_number in range(2 if subject % 11 == 0 else 1):
            rows.append({
                "subject_id": f"s{subject:03d}",
                "stay_id": f"x{subject:03d}-{stay_number}",
                "split": "train",
                "label": subject % 2,
                "ehr_path": f"episode-{subject}-{stay_number}.csv",
                "cxr_path": f"image-{subject}-{stay_number}.jpg",
                "cxr_hour": 24.0,
                "cxr_age": 24.0,
            })
    return pd.DataFrame(rows)


def episode(value: float, category: str = "Normal") -> pd.DataFrame:
    row = {name: np.nan for name in VARIABLES}
    row.update({"Hours": 1.0, "Heart Rate": value,
                "Glascow coma scale eye opening": category})
    return pd.DataFrame([row])


class V2SplitTests(unittest.TestCase):
    def test_source_loader_accepts_only_corrected_training_rows_at_48_hours(self):
        from p4.v2_protocol import load_v2_source_manifest

        frame = synthetic_manifest(20)
        frame["prediction_hour"] = 48.0
        historical = frame.iloc[[0]].copy()
        historical["stay_id"] = "historical-validation-row"
        historical["split"] = "val"
        source = pd.concat([frame, historical], ignore_index=True)
        with tempfile.TemporaryDirectory(dir="p4") as tmp:
            root = Path(tmp)
            (root / "cache").mkdir()
            (root / "p1r_run.json").write_text(
                '{"pipeline_version":"p1r-v1","historical_artifacts_reused":false,'
                '"historical_test_for_development":false}', encoding="utf-8",
            )
            source.to_csv(root / "cache" / "trcg_manifest.csv", index=False)
            loaded = load_v2_source_manifest(root)
        self.assertTrue(loaded.split.eq("train").all())
        self.assertNotIn("historical-validation-row", set(loaded.stay_id))
        self.assertTrue(loaded.prediction_hour.eq(48.0).all())

    def test_source_loader_rejects_non_48_hour_prediction_semantics(self):
        from p4.v2_protocol import load_v2_source_manifest

        frame = synthetic_manifest(20)
        frame["prediction_hour"] = 47.0
        with tempfile.TemporaryDirectory(dir="p4") as tmp:
            root = Path(tmp)
            (root / "cache").mkdir()
            (root / "p1r_run.json").write_text(
                '{"pipeline_version":"p1r-v1","historical_artifacts_reused":false,'
                '"historical_test_for_development":false}', encoding="utf-8",
            )
            frame.to_csv(root / "cache" / "trcg_manifest.csv", index=False)
            with self.assertRaisesRegex(ValueError, "48-hour"):
                load_v2_source_manifest(root)

    def test_subjects_are_disjoint_and_multiple_stays_remain_together(self):
        from p4.v2_protocol import make_v2_split

        protocol = make_v2_split(
            synthetic_manifest(), seed=42, split_seed=12046,
            outer_folds=5, outer_fold=1, monitor_folds=4, monitor_fold=0,
        )
        roles = protocol.manifest.groupby("role")["subject_id"].apply(set).to_dict()
        self.assertFalse(roles["fit"] & roles["monitor"])
        self.assertFalse(roles["fit"] & roles["development"])
        self.assertFalse(roles["monitor"] & roles["development"])
        self.assertTrue((protocol.manifest.groupby("subject_id").role.nunique() == 1).all())

    def test_examined_outer_fold_zero_is_rejected(self):
        from p4.v2_protocol import make_v2_split

        with self.assertRaisesRegex(ValueError, "examined outer fold"):
            make_v2_split(
                synthetic_manifest(), seed=42, split_seed=12046,
                outer_folds=5, outer_fold=0, monitor_folds=4, monitor_fold=0,
            )

    def test_protocol_round_trip_uses_separate_v2_root(self):
        from p4.v2_protocol import load_v2_split, make_v2_split, save_v2_split

        protocol = make_v2_split(
            synthetic_manifest(), seed=42, split_seed=12046,
            outer_folds=5, outer_fold=1, monitor_folds=4, monitor_fold=0,
        )
        with tempfile.TemporaryDirectory(dir="p4") as tmp:
            allowed = Path(tmp)
            output = allowed / "generated" / "seed42_fold1"
            save_v2_split(protocol, output, allowed_root=allowed)
            loaded = load_v2_split(output, allowed_root=allowed)
        self.assertEqual(loaded.fingerprint, protocol.fingerprint)
        pd.testing.assert_frame_equal(loaded.manifest, protocol.manifest)


class FitOnlyPreprocessingTests(unittest.TestCase):
    def test_monitor_and_development_covariates_cannot_change_fitted_preprocessor(self):
        from p4.v2_protocol import fit_v2_ehr_preprocessor, make_v2_split

        protocol = make_v2_split(
            synthetic_manifest(), seed=42, split_seed=12046,
            outer_folds=5, outer_fold=1, monitor_folds=4, monitor_fold=0,
        )
        role_by_path = dict(zip(protocol.manifest.ehr_path, protocol.manifest.role, strict=True))

        def loader_a(path):
            return episode(80.0 if role_by_path[str(path)] == "fit" else 200.0, "FitOnly" if role_by_path[str(path)] == "fit" else "Other")

        def loader_b(path):
            return episode(80.0 if role_by_path[str(path)] == "fit" else 350.0, "FitOnly" if role_by_path[str(path)] == "fit" else "Changed")

        first = fit_v2_ehr_preprocessor(protocol, episode_loader=loader_a)
        second = fit_v2_ehr_preprocessor(protocol, episode_loader=loader_b)
        self.assertEqual(first["numeric_stats"], second["numeric_stats"])
        self.assertEqual(first["categorical_vocab"], second["categorical_vocab"])
        self.assertEqual(first["fit_roles"], ["fit"])
        self.assertEqual(first["fit_subject_hash"], second["fit_subject_hash"])

    def test_monitor_stay_uses_frozen_fit_preprocessor_and_v1_metadata_is_rejected(self):
        from p4.v2_protocol import (
            build_v2_stay,
            fit_v2_ehr_preprocessor,
            make_v2_split,
        )

        protocol = make_v2_split(
            synthetic_manifest(), seed=42, split_seed=12046,
            outer_folds=5, outer_fold=1, monitor_folds=4, monitor_fold=0,
        )
        role_by_path = dict(zip(protocol.manifest.ehr_path, protocol.manifest.role, strict=True))

        def loader(path):
            return episode(80.0 if role_by_path.get(str(path), "monitor") == "fit" else 200.0)

        fitted = fit_v2_ehr_preprocessor(protocol, episode_loader=loader)
        row = pd.Series({
            "subject_id": 1, "stay_id": 2, "label": 0,
            "ehr_path": "synthetic-monitor.csv", "cxr_path": "image.jpg",
            "cxr_hour": 24.0, "cxr_age": 24.0,
        })
        sample = build_v2_stay(row, fitted, protocol=protocol, episode_loader=loader)
        heart_rate_index = VARIABLES.index("Heart Rate")
        self.assertEqual(float(sample["values"][0, heart_rate_index]), 10.0)
        invalid = dict(fitted)
        invalid["v2_protocol_version"] = "p3-clean-v1"
        with self.assertRaisesRegex(ValueError, "V2 preprocessor"):
            build_v2_stay(row, invalid, protocol=protocol, episode_loader=loader)

        wrong_split = dict(fitted)
        wrong_split["split_fingerprint"] = "different-v2-split"
        wrong_split.pop("preprocessing_hash")
        from p4.v2_protocol import canonical_hash
        wrong_split["preprocessing_hash"] = canonical_hash(wrong_split)
        with self.assertRaisesRegex(ValueError, "split fingerprint"):
            build_v2_stay(row, wrong_split, protocol=protocol, episode_loader=loader)


class V2ProvenanceTests(unittest.TestCase):
    def setUp(self):
        from p4.v2_protocol import make_v2_split

        self.protocol = make_v2_split(
            synthetic_manifest(), seed=42, split_seed=12046,
            outer_folds=5, outer_fold=1, monitor_folds=4, monitor_fold=0,
        )

    def test_v1_supervised_checkpoint_metadata_is_rejected(self):
        from p4.v2_protocol import assert_v2_checkpoint_provenance

        provenance = {
            "protocol_version": "p3-clean-v1",
            "split_fingerprint": self.protocol.fingerprint,
            "component": "ehr_encoder",
        }
        with self.assertRaisesRegex(ValueError, "V1|protocol"):
            assert_v2_checkpoint_provenance(
                provenance, self.protocol, component="ehr_encoder", supervised=True,
            )

    def test_verified_imagenet_initialization_is_permitted(self):
        from p4.v2_protocol import (
            assert_v2_checkpoint_provenance,
            checkpoint_provenance,
        )

        provenance = checkpoint_provenance(
            self.protocol,
            component="cxr_encoder",
            fitted_subject_ids=self.protocol.subjects("fit"),
            label_trained_subject_ids=self.protocol.subjects("fit"),
            selection_subject_ids=self.protocol.subjects("monitor"),
            initialization={
                "kind": "imagenet_resnet34",
                "uses_development_labels": False,
                "patient_overlap": "none",
                "source_sha256": "b627a593" + "0" * 56,
                "source_url": "https://download.pytorch.org/models/resnet34-b627a593.pth",
            },
        )
        assert_v2_checkpoint_provenance(
            provenance, self.protocol, component="cxr_encoder", supervised=True,
        )

    def test_supervised_development_overlap_is_rejected(self):
        from p4.v2_protocol import (
            assert_v2_checkpoint_provenance,
            checkpoint_provenance,
        )

        fitted = [*self.protocol.subjects("fit"), self.protocol.subjects("development")[0]]
        provenance = checkpoint_provenance(
            self.protocol,
            component="ehr_encoder",
            fitted_subject_ids=fitted,
            label_trained_subject_ids=fitted,
            selection_subject_ids=self.protocol.subjects("monitor"),
            initialization={"kind": "random", "uses_development_labels": False,
                            "patient_overlap": "none"},
        )
        with self.assertRaisesRegex(ValueError, "development-subject overlap"):
            assert_v2_checkpoint_provenance(
                provenance, self.protocol, component="ehr_encoder", supervised=True,
            )


if __name__ == "__main__":
    unittest.main()
