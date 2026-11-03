import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


class _TinyFusionDataset(Dataset):
    def __init__(self):
        self.labels = torch.tensor([0.0, 1.0, 0.0, 1.0])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return ({
            "ehr_at_48": torch.tensor([float(index), 1.0]),
            "cxr": torch.tensor([1.0, float(index), 0.5]),
            "cxr_age": torch.tensor(float(index * 12)),
        }, self.labels[index], f"s{index}", f"p{index}")


class EpochSamplerTests(unittest.TestCase):
    def test_epoch_sampler_is_reproducible_and_epoch_specific(self):
        from p3.datasets import EpochRandomSampler

        dataset = list(range(10))
        first = EpochRandomSampler(dataset, seed=42)
        second = EpochRandomSampler(dataset, seed=42)
        first.set_epoch(3)
        second.set_epoch(3)
        self.assertEqual(list(first), list(second))
        first.set_epoch(4)
        self.assertNotEqual(list(first), list(second))


class CheckpointTests(unittest.TestCase):
    def test_cpu_rng_capture_does_not_include_cuda_state(self):
        from p3.checkpointing import capture_rng_state

        state = capture_rng_state(include_cuda=False)
        self.assertIsNone(state["cuda_rng"])

    def test_resume_restores_model_optimizer_state_and_epoch(self):
        from p3.checkpointing import restore_last_checkpoint, save_last_checkpoint

        with tempfile.TemporaryDirectory(dir="p3") as tmp:
            path = Path(tmp) / "last.pt"
            model = nn.Linear(2, 1)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
            expected_weight = model.weight.detach().clone()
            settings = {"config": "frozen_mlp", "seed": 42}
            save_last_checkpoint(
                path,
                model=model,
                optimizer=optimizer,
                scaler=None,
                training_state={"epoch_next": 4, "best_auprc": 0.7},
                settings=settings,
                split_fingerprint="abc123",
            )
            with torch.no_grad():
                model.weight.add_(10.0)

            state = restore_last_checkpoint(
                path,
                model=model,
                optimizer=optimizer,
                scaler=None,
                expected_settings=settings,
                expected_split_fingerprint="abc123",
                device=torch.device("cpu"),
            )

            torch.testing.assert_close(model.weight, expected_weight)
            self.assertEqual(state["epoch_next"], 4)
            self.assertEqual(state["best_auprc"], 0.7)

    def test_resume_rejects_changed_settings_before_model_restore(self):
        from p3.checkpointing import restore_last_checkpoint, save_last_checkpoint

        with tempfile.TemporaryDirectory(dir="p3") as tmp:
            path = Path(tmp) / "last.pt"
            model = nn.Linear(2, 1)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
            save_last_checkpoint(
                path,
                model=model,
                optimizer=optimizer,
                scaler=None,
                training_state={"epoch_next": 2},
                settings={"seed": 42},
                split_fingerprint="fold-a",
            )
            original = model.weight.detach().clone()
            with self.assertRaisesRegex(RuntimeError, "settings"):
                restore_last_checkpoint(
                    path,
                    model=model,
                    optimizer=optimizer,
                    scaler=None,
                    expected_settings={"seed": 43},
                    expected_split_fingerprint="fold-a",
                    device=torch.device("cpu"),
                )
            torch.testing.assert_close(model.weight, original)

    def test_output_directory_is_confined_below_p3(self):
        from p3.checkpointing import resolve_p3_output_dir

        accepted = resolve_p3_output_dir("p3/runs/unit-test")
        self.assertEqual(accepted.name, "unit-test")
        with self.assertRaisesRegex(ValueError, "p3"):
            resolve_p3_output_dir("results/p3-unit-test")


class TrainingPrimitiveTests(unittest.TestCase):
    def test_one_cpu_epoch_updates_unrestricted_mlp_with_nonnegative_loss(self):
        from p3.models import FrozenMLPFusionModel
        from p3.train import mlp_loss, train_one_epoch

        torch.manual_seed(3)
        model = FrozenMLPFusionModel(
            ehr_dim=2, cxr_dim=3, hidden_dim=4, fusion_dim=2, dropout=0.0,
        )
        loader = DataLoader(_TinyFusionDataset(), batch_size=4, shuffle=False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        before = model.fusion.output.weight.detach().clone()

        loss = train_one_epoch(
            model,
            loader,
            optimizer,
            scaler=None,
            device=torch.device("cpu"),
            pos_weight=torch.tensor(1.0),
            loss_function=mlp_loss,
            max_batches=None,
        )

        self.assertGreaterEqual(loss, 0.0)
        self.assertTrue(np.isfinite(loss))
        self.assertFalse(torch.equal(before, model.fusion.output.weight.detach()))

    def test_smoke_validation_uses_one_batch_and_accepts_one_class(self):
        from p3.models import FrozenMLPFusionModel
        from p3.train import mlp_loss, smoke_validation_loss

        class OneClassDataset(_TinyFusionDataset):
            def __init__(self):
                super().__init__()
                self.labels[:] = 0.0

        model = FrozenMLPFusionModel(
            ehr_dim=2, cxr_dim=3, hidden_dim=4, fusion_dim=2, dropout=0.0,
        )
        loader = DataLoader(OneClassDataset(), batch_size=2, shuffle=False)
        loss = smoke_validation_loss(
            model,
            loader,
            device=torch.device("cpu"),
            pos_weight=torch.tensor(1.0),
            loss_function=mlp_loss,
        )
        self.assertGreaterEqual(loss, 0.0)
        self.assertTrue(np.isfinite(loss))


class CLIGuardTests(unittest.TestCase):
    def test_inherited_mode_is_explicitly_not_leakage_free(self):
        from p3.train import INHERITED_MODE_CLASSIFICATION

        self.assertEqual(
            INHERITED_MODE_CLASSIFICATION,
            "exploratory_pretrained_encoder_overlap_not_leakage_free",
        )

    def test_cli_has_no_test_split_escape_hatch(self):
        from p3.train import parse_arguments

        with self.assertRaises(SystemExit):
            parse_arguments([
                "--config", "frozen_mlp",
                "--artifact-root", "p1r/artifacts",
                "--output-dir", "p3/runs/example",
                "--split", "test",
            ])


if __name__ == "__main__":
    unittest.main()
