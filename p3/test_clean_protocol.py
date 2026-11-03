import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


def _manifest() -> pd.DataFrame:
    rows = []
    # Two stays for some subjects ensure grouping, with both outcomes available.
    for subject in range(30):
        for stay_number in range(2 if subject % 5 == 0 else 1):
            rows.append({
                "subject_id": str(1000 + subject),
                "stay_id": str(2000 + subject * 2 + stay_number),
                "split": "train",
                "label": subject % 2,
                "ehr_path": f"episode-{subject}-{stay_number}.csv",
                "cxr_path": f"image-{subject}-{stay_number}.jpg",
                "cxr_hour": 24.0,
                "cxr_age": 24.0,
            })
    return pd.DataFrame(rows)


class CleanSplitTests(unittest.TestCase):
    def test_outer_development_is_split_before_nested_fit_monitor(self):
        from p3.clean_protocol import make_clean_split

        split = make_clean_split(
            _manifest(), seed=42, split_seed=12046, outer_folds=5,
            outer_fold=0, monitor_folds=4, monitor_fold=0,
        )
        roles = split.manifest.groupby("role")["subject_id"].apply(set).to_dict()
        self.assertFalse(roles["fit"] & roles["monitor"])
        self.assertFalse(roles["fit"] & roles["development"])
        self.assertFalse(roles["monitor"] & roles["development"])
        self.assertEqual(set().union(*roles.values()), set(_manifest().subject_id))
        for _, stays in split.manifest.groupby("subject_id"):
            self.assertEqual(stays.role.nunique(), 1)

    def test_split_is_reproducible_and_changes_with_outer_fold(self):
        from p3.clean_protocol import make_clean_split

        kwargs = dict(seed=42, split_seed=12046, outer_folds=5,
                      monitor_folds=4, monitor_fold=0)
        first = make_clean_split(_manifest(), outer_fold=0, **kwargs)
        second = make_clean_split(_manifest(), outer_fold=0, **kwargs)
        other = make_clean_split(_manifest(), outer_fold=1, **kwargs)
        self.assertEqual(first.fingerprint, second.fingerprint)
        self.assertNotEqual(first.fingerprint, other.fingerprint)

    def test_preprocessor_fit_manifest_excludes_outer_development(self):
        from p3.clean_protocol import make_clean_split, preprocessor_fit_manifest

        split = make_clean_split(
            _manifest(), seed=42, split_seed=12046, outer_folds=5,
            outer_fold=0, monitor_folds=4, monitor_fold=0,
        )
        fit = preprocessor_fit_manifest(split.manifest)
        dev_subjects = set(split.manifest.loc[
            split.manifest.role.eq("development"), "subject_id"
        ])
        fitted_subjects = set(fit.loc[fit.split.eq("train"), "subject_id"])
        self.assertFalse(dev_subjects & fitted_subjects)
        self.assertEqual(
            fitted_subjects,
            set(split.manifest.loc[split.manifest.role.ne("development"), "subject_id"]),
        )


class CheckpointProvenanceTests(unittest.TestCase):
    def _protocol(self):
        from p3.clean_protocol import make_clean_split

        return make_clean_split(
            _manifest(), seed=42, split_seed=12046, outer_folds=5,
            outer_fold=0, monitor_folds=4, monitor_fold=0,
        )

    def test_rejects_checkpoint_supervised_on_development_subject(self):
        from p3.clean_protocol import assert_checkpoint_provenance, checkpoint_provenance

        protocol = self._protocol()
        fit_ids = protocol.subjects("fit")
        dev_id = protocol.subjects("development")[0]
        provenance = checkpoint_provenance(
            protocol, component="ehr_encoder",
            fitted_subject_ids=[*fit_ids, dev_id],
            label_trained_subject_ids=[*fit_ids, dev_id],
            initialization={"kind": "random", "uses_development_labels": False,
                            "patient_overlap": "none"},
        )
        with self.assertRaisesRegex(ValueError, "development-subject overlap"):
            assert_checkpoint_provenance(
                provenance, protocol, component="ehr_encoder", supervised=True,
            )

    def test_rejects_checkpoint_selected_on_development_subject(self):
        from p3.clean_protocol import assert_checkpoint_provenance, checkpoint_provenance

        protocol = self._protocol()
        provenance = checkpoint_provenance(
            protocol, component="ehr_encoder",
            fitted_subject_ids=protocol.subjects("fit"),
            label_trained_subject_ids=protocol.subjects("fit"),
            selection_subject_ids=protocol.subjects("development"),
            initialization={"kind": "random", "uses_development_labels": False,
                            "patient_overlap": "none"},
        )
        with self.assertRaisesRegex(ValueError, "development-subject overlap"):
            assert_checkpoint_provenance(
                provenance, protocol, component="ehr_encoder", supervised=True,
            )

    def test_rejects_unknown_external_initialization_overlap(self):
        from p3.clean_protocol import assert_checkpoint_provenance, checkpoint_provenance

        protocol = self._protocol()
        fit_ids = protocol.subjects("fit")
        provenance = checkpoint_provenance(
            protocol, component="cxr_encoder", fitted_subject_ids=fit_ids,
            label_trained_subject_ids=fit_ids,
            initialization={"kind": "external", "uses_development_labels": False,
                            "patient_overlap": "unknown"},
        )
        with self.assertRaisesRegex(ValueError, "patient overlap"):
            assert_checkpoint_provenance(
                provenance, protocol, component="cxr_encoder", supervised=True,
            )

    def test_accepts_declared_imagenet_initialization_without_patient_overlap(self):
        from p3.clean_protocol import assert_checkpoint_provenance, checkpoint_provenance

        protocol = self._protocol()
        fit_ids = protocol.subjects("fit")
        provenance = checkpoint_provenance(
            protocol, component="cxr_encoder", fitted_subject_ids=fit_ids,
            label_trained_subject_ids=fit_ids,
            initialization={"kind": "imagenet_resnet34",
                            "uses_development_labels": False,
                            "patient_overlap": "none",
                            "source_sha256": "b627a593" + "0" * 56,
                            "source_url": "https://download.pytorch.org/models/resnet34-b627a593.pth"},
        )
        assert_checkpoint_provenance(
            provenance, protocol, component="cxr_encoder", supervised=True,
        )

    def test_rejects_forged_imagenet_provenance(self):
        from p3.clean_protocol import assert_checkpoint_provenance, checkpoint_provenance

        protocol = self._protocol()
        provenance = checkpoint_provenance(
            protocol, component="cxr_encoder",
            fitted_subject_ids=protocol.subjects("fit"),
            label_trained_subject_ids=protocol.subjects("fit"),
            initialization={"kind": "imagenet_resnet34",
                            "uses_development_labels": False,
                            "patient_overlap": "none",
                            "source_sha256": "deadbeef" + "0" * 56,
                            "source_url": "https://download.pytorch.org/models/resnet34-b627a593.pth"},
        )
        with self.assertRaisesRegex(ValueError, "ImageNet"):
            assert_checkpoint_provenance(
                provenance, protocol, component="cxr_encoder", supervised=True,
            )

    def test_rejects_checkpoint_from_another_fold(self):
        from p3.clean_protocol import assert_checkpoint_provenance, checkpoint_provenance

        protocol = self._protocol()
        other = make_other = __import__(
            "p3.clean_protocol", fromlist=["make_clean_split"]
        ).make_clean_split(
            _manifest(), seed=42, split_seed=12046, outer_folds=5,
            outer_fold=1, monitor_folds=4, monitor_fold=0,
        )
        provenance = checkpoint_provenance(
            other, component="ehr_encoder", fitted_subject_ids=other.subjects("fit"),
            label_trained_subject_ids=other.subjects("fit"),
            initialization={"kind": "random", "uses_development_labels": False,
                            "patient_overlap": "none"},
        )
        with self.assertRaisesRegex(ValueError, "split fingerprint"):
            assert_checkpoint_provenance(
                provenance, protocol, component="ehr_encoder", supervised=True,
            )


class ProtocolPersistenceTests(unittest.TestCase):
    def test_protocol_round_trip_preserves_fingerprint(self):
        from p3.clean_protocol import load_clean_split, make_clean_split, save_clean_split

        protocol = make_clean_split(
            _manifest(), seed=42, split_seed=12046, outer_folds=5,
            outer_fold=0, monitor_folds=4, monitor_fold=0,
        )
        with tempfile.TemporaryDirectory(dir="p3") as tmp:
            root = Path(tmp)
            save_clean_split(protocol, root)
            loaded = load_clean_split(root)
        self.assertEqual(protocol.fingerprint, loaded.fingerprint)
        pd.testing.assert_frame_equal(protocol.manifest, loaded.manifest)


if __name__ == "__main__":
    unittest.main()
