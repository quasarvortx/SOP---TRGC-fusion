import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from p1r.ehr import VARIABLES


def _episode(subject: int, *, changed: bool = False) -> pd.DataFrame:
    rows = []
    for hour, heart_rate in ((24.0, 80.0), (48.0, np.nan if subject % 2 else 80.0), (48.1, 210.0)):
        row = {name: np.nan for name in VARIABLES}
        row.update({"Hours": hour, "Heart Rate": heart_rate})
        if changed:
            row["Heart Rate"] = 170.0 if hour <= 48.0 else 210.0
        rows.append(row)
    return pd.DataFrame(rows)


def create_corrected_artifact(root: Path, subject_count: int = 30) -> pd.DataFrame:
    cache = root / "cache"
    episodes = root / "episodes"
    images = root / "images"
    cache.mkdir(parents=True)
    episodes.mkdir()
    images.mkdir()
    rows = []
    for subject in range(subject_count):
        subject_id = str(100000 + subject)
        stay_id = str(200000 + subject)
        episode_path = episodes / f"episode-{subject}.csv"
        image_path = images / f"image-{subject}.jpg"
        _episode(subject).to_csv(episode_path, index=False)
        pixels = np.tile(np.arange(12, dtype=np.uint8) * (10 + subject % 4), (8 + subject % 3, 1))
        Image.fromarray(pixels).save(image_path)
        rows.append({
            "subject_id": subject_id,
            "stay_id": stay_id,
            "split": "train",
            "label": subject % 2,
            "ehr_path": str(episode_path.resolve()),
            "cxr_path": str(image_path.resolve()),
            "cxr_hour": 24.0,
            "cxr_age": 24.0,
            "prediction_hour": 48.0,
        })
    frame = pd.DataFrame(rows)
    historical = frame.iloc[[0]].copy()
    historical["stay_id"] = "999999"
    historical["split"] = "val"
    historical["ehr_path"] = str(root / "must-not-read-validation.csv")
    historical["cxr_path"] = str(root / "must-not-read-validation.jpg")
    pd.concat([frame, historical], ignore_index=True).to_csv(cache / "trcg_manifest.csv", index=False)
    (root / "p1r_run.json").write_text(json.dumps({
        "pipeline_version": "p1r-v1",
        "historical_artifacts_reused": False,
        "historical_test_for_development": False,
    }), encoding="utf-8")
    return frame


def run_prepare(artifact_root: Path, allowed_root: Path, run_name: str) -> Path:
    from p4.context_pipeline import main

    main([
        "prepare-context",
        "--artifact-root", str(artifact_root),
        "--run-name", run_name,
        "--seed", "42",
        "--split-seed", "12046",
        "--outer-folds", "3",
        "--outer-fold", "1",
        "--monitor-folds", "2",
        "--monitor-fold", "0",
    ], allowed_root=allowed_root)
    return allowed_root / "generated" / run_name


class StageB1ContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(dir="p4")
        cls.allowed = Path(cls.temporary.name)
        cls.artifact = cls.allowed / "corrected"
        create_corrected_artifact(cls.artifact)
        cls.output = run_prepare(cls.artifact, cls.allowed, "synthetic-fold1")

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_cli_builds_complete_exact_round_trip_context(self):
        from p4.context_pipeline import (
            CONTEXT_FEATURE_VERSIONS,
            load_b1_context_cache,
        )
        from p4.training_interfaces import require_v2_prepared_context

        context = require_v2_prepared_context(
            self.output, allowed_root=self.allowed, source_artifact_root=self.artifact,
        )
        self.assertEqual(set(context.cache_paths), {"fit", "monitor", "development"})
        self.assertFalse(context.metadata["historical_validation_accessed"])
        self.assertFalse(context.metadata["historical_test_accessed"])
        role_subjects = {}
        for role, path in context.cache_paths.items():
            arrays = load_b1_context_cache(path, context=context, role=role)
            role_subjects[role] = set(arrays["subject_id"].astype(str))
            self.assertEqual(arrays["ehr_values"].shape[2], len(VARIABLES))
            self.assertEqual(arrays["clinical_pair_mask"].shape[1], 10)
            self.assertEqual(arrays["quality_proxy_raw"].shape[1], 10)
            self.assertNotIn("cxr_entropy", arrays)
            self.assertNotIn("cxr_prediction_entropy", arrays)
            with np.load(path, allow_pickle=False) as raw:
                for name in raw.files:
                    np.testing.assert_array_equal(arrays[name], raw[name])
        self.assertFalse(role_subjects["fit"] & role_subjects["monitor"])
        self.assertFalse(role_subjects["fit"] & role_subjects["development"])
        self.assertFalse(role_subjects["monitor"] & role_subjects["development"])
        self.assertEqual(context.feature_versions, CONTEXT_FEATURE_VERSIONS)

    def test_missing_change_remains_distinct_from_observed_zero_and_future_is_excluded(self):
        from p4.context_pipeline import load_b1_context_cache
        from p4.training_interfaces import require_v2_prepared_context

        context = require_v2_prepared_context(self.output, allowed_root=self.allowed)
        heart_rate = context.clinical_variable_names.index("Heart Rate")
        found_zero = found_missing = False
        for role, path in context.cache_paths.items():
            arrays = load_b1_context_cache(path, context=context, role=role)
            even = arrays["subject_id"].astype(np.int64) % 2 == 0
            odd = ~even
            if even.any():
                self.assertTrue(np.all(arrays["clinical_pair_mask"][even, heart_rate] == 1.0))
                self.assertTrue(np.all(arrays["clinical_signed_raw"][even, heart_rate] == 0.0))
                found_zero = True
            if odd.any():
                self.assertTrue(np.all(arrays["clinical_pair_mask"][odd, heart_rate] == 0.0))
                self.assertTrue(np.all(arrays["clinical_signed_raw"][odd, heart_rate] == 0.0))
                found_missing = True
            self.assertTrue(np.all(arrays["ehr_times"] <= 48.0))
        self.assertTrue(found_zero and found_missing)

    def test_fit_only_transformations_are_invariant_to_nonfit_changes(self):
        from p4.v2_protocol import load_v2_split

        protocol = load_v2_split(self.output, allowed_root=self.allowed)
        nonfit = protocol.manifest.loc[protocol.manifest.role.ne("fit")]
        for row in nonfit.itertuples(index=False):
            _episode(int(row.subject_id), changed=True).to_csv(row.ehr_path, index=False)
            Image.fromarray(np.full((7, 9), 255, dtype=np.uint8)).save(row.cxr_path)
        second = run_prepare(self.artifact, self.allowed, "synthetic-fold1-changed-nonfit")
        for name in ("ehr_preprocessor.json", "clinical_change_scaler.json", "quality_normalizer.json"):
            first_payload = json.loads((self.output / "transforms" / name).read_text("utf-8"))
            second_payload = json.loads((second / "transforms" / name).read_text("utf-8"))
            self.assertEqual(first_payload, second_payload)

    def test_examined_fold_and_path_escape_are_rejected(self):
        from p4.context_pipeline import main

        with self.assertRaisesRegex(ValueError, "examined outer fold"):
            main([
                "prepare-context", "--artifact-root", str(self.artifact),
                "--run-name", "fold0", "--outer-folds", "3", "--outer-fold", "0",
                "--monitor-folds", "2", "--monitor-fold", "0",
            ], allowed_root=self.allowed)
        with self.assertRaisesRegex(ValueError, "run name"):
            main([
                "prepare-context", "--artifact-root", str(self.artifact),
                "--run-name", "../escape", "--outer-folds", "3", "--outer-fold", "1",
                "--monitor-folds", "2", "--monitor-fold", "0",
            ], allowed_root=self.allowed)

    def test_changed_source_split_label_transform_and_cache_are_rejected(self):
        from p4.context_pipeline import load_b1_context_cache
        from p4.training_interfaces import require_v2_prepared_context

        manifest_path = self.artifact / "cache" / "trcg_manifest.csv"
        original_manifest = manifest_path.read_bytes()
        try:
            frame = pd.read_csv(manifest_path)
            frame.loc[0, "label"] = 1 - int(frame.loc[0, "label"])
            frame.to_csv(manifest_path, index=False)
            with self.assertRaisesRegex(ValueError, "source manifest"):
                require_v2_prepared_context(
                    self.output, allowed_root=self.allowed, source_artifact_root=self.artifact,
                )
        finally:
            manifest_path.write_bytes(original_manifest)

        transform = self.output / "transforms" / "clinical_change_scaler.json"
        original_transform = transform.read_bytes()
        try:
            payload = json.loads(transform.read_text("utf-8"))
            payload["clip"] = 9.0
            transform.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "transform"):
                require_v2_prepared_context(self.output, allowed_root=self.allowed)
        finally:
            transform.write_bytes(original_transform)

        protocol_manifest = self.output / "split_manifest.csv"
        original_split = protocol_manifest.read_bytes()
        try:
            split = pd.read_csv(protocol_manifest)
            split.iloc[::-1].to_csv(protocol_manifest, index=False)
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                require_v2_prepared_context(self.output, allowed_root=self.allowed)
        finally:
            protocol_manifest.write_bytes(original_split)

        context = require_v2_prepared_context(self.output, allowed_root=self.allowed)
        cache_path = context.cache_paths["fit"]
        original_cache = cache_path.read_bytes()
        try:
            with np.load(cache_path, allow_pickle=False) as source:
                arrays = {name: source[name].copy() for name in source.files}
            arrays["label"][0] = 1 - arrays["label"][0]
            np.savez_compressed(cache_path, **arrays)
            with self.assertRaisesRegex(ValueError, "hash"):
                load_b1_context_cache(cache_path, context=context, role="fit")
        finally:
            cache_path.write_bytes(original_cache)


class StageB1TrainingInterfaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(dir="p4")
        cls.allowed = Path(cls.temporary.name)
        cls.artifact = cls.allowed / "corrected"
        create_corrected_artifact(cls.artifact)
        cls.output = run_prepare(cls.artifact, cls.allowed, "interfaces")

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_future_encoder_representation_and_alignment_contracts(self):
        from p4.training_interfaces import (
            alignment_training_contract,
            encoder_training_contract,
            representation_cache_contract,
            require_v2_prepared_context,
        )
        from p4.v2_protocol import checkpoint_provenance

        context = require_v2_prepared_context(self.output, allowed_root=self.allowed)
        ehr_request = encoder_training_contract(
            context, component="ehr_encoder",
            initialization={"kind": "random", "uses_development_labels": False, "patient_overlap": "none"},
        )
        self.assertEqual(ehr_request["fit_role"], "fit")
        self.assertEqual(ehr_request["selection_role"], "monitor")
        ehr = checkpoint_provenance(
            context.protocol, component="ehr_encoder",
            fitted_subject_ids=context.protocol.subjects("fit"),
            label_trained_subject_ids=context.protocol.subjects("fit"),
            selection_subject_ids=context.protocol.subjects("monitor"),
            initialization={"kind": "random", "uses_development_labels": False, "patient_overlap": "none"},
        )
        cxr = checkpoint_provenance(
            context.protocol, component="cxr_encoder",
            fitted_subject_ids=context.protocol.subjects("fit"),
            label_trained_subject_ids=context.protocol.subjects("fit"),
            selection_subject_ids=context.protocol.subjects("monitor"),
            initialization={"kind": "random", "uses_development_labels": False, "patient_overlap": "none"},
        )
        metadata = {
            role: representation_cache_contract(context, role=role, ehr_provenance=ehr, cxr_provenance=cxr)
            for role in ("fit", "monitor", "development")
        }
        alignment = alignment_training_contract(context, metadata)
        self.assertEqual(alignment["fit_role"], "fit")
        self.assertEqual(alignment["selection_role"], "monitor")
        self.assertEqual(alignment["development_use"], "evaluation_only")
        changed = {role: dict(value) for role, value in metadata.items()}
        changed["monitor"]["ordered_label_hash"] = "changed"
        with self.assertRaisesRegex(ValueError, "provenance mismatch"):
            alignment_training_contract(context, changed)

    def test_v1_and_unverified_external_initialization_are_rejected(self):
        from p4.training_interfaces import (
            encoder_training_contract,
            representation_cache_contract,
            require_v2_prepared_context,
        )

        context = require_v2_prepared_context(self.output, allowed_root=self.allowed)
        with self.assertRaisesRegex(ValueError, "ImageNet|initialization"):
            encoder_training_contract(
                context, component="cxr_encoder",
                initialization={"kind": "imagenet_resnet34", "uses_development_labels": False,
                                "patient_overlap": "none", "source_sha256": "bad", "source_url": "bad"},
            )
        v1 = {"protocol_version": "p3-clean-v1", "component": "ehr_encoder"}
        with self.assertRaisesRegex(ValueError, "V1|protocol"):
            representation_cache_contract(
                context, role="fit", ehr_provenance=v1, cxr_provenance=v1,
            )

        marker = self.output / "prepare_context_complete.json"
        original = marker.read_bytes()
        try:
            payload = json.loads(marker.read_text("utf-8"))
            payload["protocol_version"] = "p3-clean-v1"
            marker.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "V1|incompatible"):
                require_v2_prepared_context(self.output, allowed_root=self.allowed)
        finally:
            marker.write_bytes(original)


if __name__ == "__main__":
    unittest.main()
