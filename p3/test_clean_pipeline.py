import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class CleanPipelineCLITests(unittest.TestCase):
    def test_imagenet_initialization_rejects_unverified_weight_file(self):
        from p3.clean_pipeline import verified_imagenet_resnet34

        with tempfile.TemporaryDirectory(dir="p3") as tmp:
            path = Path(tmp) / "resnet34-b627a593.pth"
            path.write_bytes(b"not official torchvision weights")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                verified_imagenet_resnet34(path)

    def test_cli_exposes_only_clean_stages_and_no_test_split(self):
        from p3.clean_pipeline import parse_arguments

        with self.assertRaises(SystemExit):
            parse_arguments([
                "cache-features", "--clean-root", "p3/clean/seed42_fold0",
                "--role", "test",
            ])

    def test_seed42_prepare_defaults_are_fixed_and_grouped(self):
        from p3.clean_pipeline import parse_arguments

        args = parse_arguments([
            "prepare", "--artifact-root", "p1r/artifacts",
            "--clean-root", "p3/clean/seed42_fold0",
        ])
        self.assertEqual(args.seed, 42)
        self.assertEqual(args.split_seed, 12046)
        self.assertEqual(args.outer_fold, 0)
        self.assertEqual(args.monitor_fold, 0)


class AccumulationTests(unittest.TestCase):
    def test_alignment_shrinks_batch_to_valid_anchors_without_zero_batches(self):
        from p3.clean_pipeline import alignment_batch_plan

        effective_batch, drop_last = alignment_batch_plan(
            valid_anchor_count=3, requested_batch_size=128,
        )
        loader = DataLoader(
            TensorDataset(torch.zeros(3, 2)),
            batch_size=effective_batch,
            drop_last=drop_last,
        )
        self.assertEqual(effective_batch, 3)
        self.assertTrue(drop_last)
        self.assertEqual(len(loader), 1)

    def test_accumulated_epoch_steps_optimizer_at_boundaries(self):
        from p3.clean_pipeline import accumulated_binary_epoch

        torch.manual_seed(4)
        x = torch.randn(5, 2)
        y = torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0])
        loader = DataLoader(TensorDataset(x, y), batch_size=1, shuffle=False)
        model = nn.Linear(2, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        steps = 0
        original_step = optimizer.step

        def counted_step(*args, **kwargs):
            nonlocal steps
            steps += 1
            return original_step(*args, **kwargs)

        optimizer.step = counted_step
        loss = accumulated_binary_epoch(
            model, loader, optimizer, device=torch.device("cpu"),
            pos_weight=torch.tensor(1.0), accumulation_steps=2,
            forward=lambda batch: model(batch[0]).reshape(-1), scaler=None,
        )
        self.assertEqual(steps, 3)
        self.assertGreaterEqual(loss, 0.0)
        self.assertTrue(np.isfinite(loss))


class CleanCheckpointLoadTests(unittest.TestCase):
    def _protocol(self):
        import pandas as pd
        from p3.clean_protocol import make_clean_split

        rows = []
        for subject in range(30):
            rows.append({
                "subject_id": str(subject), "stay_id": str(subject),
                "split": "train", "label": subject % 2,
                "ehr_path": "unused.csv", "cxr_path": "unused.jpg",
                "cxr_hour": 12.0, "cxr_age": 36.0,
            })
        return make_clean_split(
            pd.DataFrame(rows), seed=42, split_seed=12046,
            outer_folds=5, outer_fold=0, monitor_folds=4, monitor_fold=0,
        )

    def test_state_is_not_loaded_until_provenance_passes(self):
        from p3.clean_pipeline import load_clean_model_checkpoint
        from p3.clean_protocol import checkpoint_provenance

        protocol = self._protocol()
        source = nn.Linear(2, 1)
        target = nn.Linear(2, 1)
        original = target.weight.detach().clone()
        bad = checkpoint_provenance(
            protocol, component="ehr_encoder",
            fitted_subject_ids=[*protocol.subjects("fit"), protocol.subjects("development")[0]],
            label_trained_subject_ids=protocol.subjects("fit"),
            initialization={"kind": "random", "uses_development_labels": False,
                            "patient_overlap": "none"},
        )
        with tempfile.TemporaryDirectory(dir="p3") as tmp:
            path = Path(tmp) / "bad.pt"
            torch.save({"checkpoint_version": "p3-clean-checkpoint-v1",
                        "model": source.state_dict(), "provenance": bad}, path)
            with self.assertRaisesRegex(ValueError, "development-subject overlap"):
                load_clean_model_checkpoint(
                    path, target, protocol, component="ehr_encoder", supervised=True,
                )
        torch.testing.assert_close(target.weight, original)

    def test_valid_checkpoint_loads_strictly(self):
        from p3.clean_pipeline import load_clean_model_checkpoint
        from p3.clean_protocol import checkpoint_provenance

        protocol = self._protocol()
        source = nn.Linear(2, 1)
        target = nn.Linear(2, 1)
        provenance = checkpoint_provenance(
            protocol, component="ehr_encoder",
            fitted_subject_ids=protocol.subjects("fit"),
            label_trained_subject_ids=protocol.subjects("fit"),
            initialization={"kind": "random", "uses_development_labels": False,
                            "patient_overlap": "none"},
        )
        with tempfile.TemporaryDirectory(dir="p3") as tmp:
            path = Path(tmp) / "good.pt"
            torch.save({"checkpoint_version": "p3-clean-checkpoint-v1",
                        "model": source.state_dict(), "provenance": provenance}, path)
            load_clean_model_checkpoint(
                path, target, protocol, component="ehr_encoder", supervised=True,
            )
        torch.testing.assert_close(target.weight, source.weight)

    def test_completed_checkpoint_loader_rejects_missing_or_wrong_stage_marker(self):
        import json
        from p3.clean_pipeline import load_completed_model_checkpoint
        from p3.clean_protocol import checkpoint_provenance

        protocol = self._protocol()
        source = nn.Linear(2, 1)
        target = nn.Linear(2, 1)
        original = target.weight.detach().clone()
        provenance = checkpoint_provenance(
            protocol, component="ehr_encoder",
            fitted_subject_ids=protocol.subjects("fit"),
            label_trained_subject_ids=protocol.subjects("fit"),
            initialization={"kind": "random", "uses_development_labels": False,
                            "patient_overlap": "none"},
        )
        with tempfile.TemporaryDirectory(dir="p3") as tmp:
            root = Path(tmp)
            checkpoint_dir = root / "checkpoints"
            checkpoint_dir.mkdir()
            best = checkpoint_dir / "ehr_encoder_best.pt"
            marker = checkpoint_dir / "ehr_encoder_complete.json"
            torch.save({"checkpoint_version": "p3-clean-checkpoint-v1",
                        "model": source.state_dict(), "provenance": provenance}, best)

            with self.assertRaises(FileNotFoundError):
                load_completed_model_checkpoint(
                    root, target, protocol, component="ehr_encoder", supervised=True,
                )
            torch.testing.assert_close(target.weight, original)

            marker.write_text(json.dumps({
                "status": "complete", "component": "ehr_encoder",
                "split_fingerprint": "wrong-fold", "best_checkpoint": str(best),
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                load_completed_model_checkpoint(
                    root, target, protocol, component="ehr_encoder", supervised=True,
                )

            marker.write_text(json.dumps({
                "status": "complete", "component": "ehr_encoder",
                "split_fingerprint": protocol.fingerprint,
                "best_checkpoint": str(best.resolve()),
            }), encoding="utf-8")
            load_completed_model_checkpoint(
                root, target, protocol, component="ehr_encoder", supervised=True,
            )
            torch.testing.assert_close(target.weight, source.weight)

    def test_resumable_stage_refuses_overwrite_and_missing_resume(self):
        from p3.clean_pipeline import guard_resumable_stage

        with tempfile.TemporaryDirectory(dir="p3") as tmp:
            root = Path(tmp)
            complete = root / "complete.json"
            last = root / "last.pt"
            with self.assertRaises(FileNotFoundError):
                guard_resumable_stage(complete, last, resume=True)
            last.touch()
            with self.assertRaises(FileExistsError):
                guard_resumable_stage(complete, last, resume=False)
            guard_resumable_stage(complete, last, resume=True)
            complete.touch()
            with self.assertRaises(FileExistsError):
                guard_resumable_stage(complete, last, resume=True)


class RepresentationCacheTests(unittest.TestCase):
    def test_incomplete_cache_pair_is_rejected_as_an_unfinished_stage(self):
        from p3.clean_pipeline import _load_feature_cache

        protocol = CleanCheckpointLoadTests()._protocol()
        with tempfile.TemporaryDirectory(dir="p3") as tmp:
            root = Path(tmp)
            (root / "cache").mkdir()
            (root / "cache" / "fit_features.npz").touch()
            with self.assertRaisesRegex(FileNotFoundError, "not complete"):
                _load_feature_cache(root, protocol, "fit")

    def test_cache_validation_rejects_wrong_role_ids(self):
        from p3.clean_pipeline import validate_feature_arrays

        arrays = {
            "ehr_at_48": np.zeros((2, 128), np.float32),
            "ehr_at_cxr": np.zeros((2, 128), np.float32),
            "cxr": np.zeros((2, 512), np.float32),
            "cxr_age": np.array([12.0, 13.0], np.float32),
            "anchor_valid": np.ones(2, np.float32),
            "ehr_quality": np.zeros((2, 5), np.float32),
            "cxr_entropy": np.zeros(2, np.float32),
            "label": np.array([0, 1], np.int64),
            "stay_id": np.array(["a", "wrong"]),
            "subject_id": np.array(["p1", "p2"]),
        }
        with self.assertRaisesRegex(ValueError, "stay IDs"):
            validate_feature_arrays(
                arrays, expected_stay_ids=["a", "b"], expected_subject_ids=["p1", "p2"],
                expected_labels=np.array([0, 1]), expected_cxr_age=np.array([12.0, 13.0]),
            )


if __name__ == "__main__":
    unittest.main()
