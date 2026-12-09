"""Synthetic CPU coverage of Stage C training mechanics. No clinical data or GPU."""
from __future__ import annotations

import unittest

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from p4.factorial_pipeline import (
    FeatureDataset, MODEL_FIELDS, SeededEpochSampler, binary_pos_weight,
    evaluate_monitor, is_better, parse_args, train_epoch, validate_selected_checkpoint,
)
from p4.reliability_models import FACTORIAL_VARIANTS, ReliabilityFusion


class DummyAlignment(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.ehr = nn.Linear(128, 128)
        self.cxr = nn.Linear(512, 128)

    def forward(self, ehr, cxr):
        return self.ehr(ehr), self.cxr(cxr)


def synthetic(n=12):
    rng = np.random.default_rng(42)
    x = {
        "ehr_at_48": rng.normal(size=(n, 128)).astype("float32"),
        "ehr_at_cxr": rng.normal(size=(n, 128)).astype("float32"),
        "cxr": rng.normal(size=(n, 512)).astype("float32"),
        "cxr_age": np.linspace(0, 48, n, dtype="float32"),
        "anchor_valid": np.ones(n, dtype="float32"),
        "ehr_quality": rng.normal(size=(n, 5)).astype("float32"),
        "clinical_signed_standardized": np.zeros((n, 10), dtype="float32"),
        "clinical_absolute_standardized": np.zeros((n, 10), dtype="float32"),
        "clinical_pair_mask": np.zeros((n, 10), dtype="float32"),
        "clinical_change_magnitude": np.zeros(n, dtype="float32"),
        "clinical_change_coverage": np.zeros(n, dtype="float32"),
        "clinical_post_observation_count": np.zeros(n, dtype="float32"),
        "clinical_post_variable_count": np.zeros(n, dtype="float32"),
        "clinical_change_available": np.zeros(n, dtype="float32"),
        "quality_proxy_normalized": np.zeros((n, 10), dtype="float32"),
        "quality_proxy_available": np.ones((n, 10), dtype="float32"),
        "quality_proxy_low_reliability": np.zeros(n, dtype="float32"),
        "quality_proxy_any_available": np.ones(n, dtype="float32"),
        "label": np.asarray(([0, 1] * (n // 2)), dtype="float32"),
        "stay_id": np.asarray([f"fake_{i}" for i in range(n)]),
        "subject_id": np.asarray([f"fake_subj_{i}" for i in range(n)]),
        "cxr_prediction_entropy": np.ones(n, dtype="float32"),
    }
    x["clinical_pair_mask"][0, 0] = 1
    x["clinical_change_available"][0] = 1
    return x


def model(variant="acq"):
    return ReliabilityFusion(nn.Linear(128, 1), DummyAlignment(), variant=variant,
                             clinical_dim=10, quality_dim=10, projection_dim=128)


class StageCPipelineTests(unittest.TestCase):
    def test_fields_exclude_patient_ids_and_prediction_entropy(self):
        x = synthetic()
        d = FeatureDataset(x)
        self.assertEqual(len(d), 12)
        features, label = d[0]
        self.assertEqual(set(features), set(MODEL_FIELDS))
        self.assertNotIn("stay_id", features)
        self.assertNotIn("subject_id", features)
        self.assertNotIn("cxr_prediction_entropy", features)
        self.assertEqual(label.ndim, 0)

    def test_missing_and_invalid_data_fail(self):
        x = synthetic()
        del x["quality_proxy_normalized"]
        with self.assertRaises(ValueError):
            FeatureDataset(x)
        x = synthetic()
        x["ehr_at_48"][0, 0] = np.nan
        with self.assertRaises(ValueError):
            FeatureDataset(x)
        x = synthetic()
        x["label"][0] = 2
        with self.assertRaises(ValueError):
            FeatureDataset(x)

    def test_deterministic_shuffle_by_epoch(self):
        a, b = SeededEpochSampler(17, 42), SeededEpochSampler(17, 42)
        for epoch in (1, 2, 3):
            a.set_epoch(epoch); b.set_epoch(epoch)
            self.assertEqual(list(a), list(b))
        a.set_epoch(1); first = list(a)
        a.set_epoch(2)
        self.assertNotEqual(first, list(a))

    def test_fit_only_weight(self):
        self.assertEqual(binary_pos_weight(torch.tensor([0., 0., 1.])), 2.0)
        with self.assertRaises(ValueError):
            binary_pos_weight(torch.zeros(8))

    def test_training_monitor_and_frozen_upstreams(self):
        torch.manual_seed(42)
        d = FeatureDataset(synthetic())
        loader = DataLoader(d, batch_size=5, shuffle=False)
        m = model("acq")
        optimizer = torch.optim.AdamW((p for p in m.parameters() if p.requires_grad), lr=3e-4)
        w = torch.tensor(binary_pos_weight(d.labels))
        loss = train_epoch(m, loader, optimizer, device=torch.device("cpu"),
                           pos_weight=w, accumulation_steps=2)
        metrics = evaluate_monitor(m, loader, device=torch.device("cpu"), pos_weight=w)
        self.assertTrue(np.isfinite(loss))
        for key in ("auroc", "auprc", "brier", "log_loss"):
            self.assertTrue(np.isfinite(metrics[key]))
        self.assertFalse(any(p.grad is not None for p in m.alignment.parameters()))
        self.assertFalse(any(p.grad is not None for p in m.ehr_head.parameters()))

    def test_each_variant_produces_finite_logits(self):
        d = FeatureDataset(synthetic())
        x, _ = next(iter(DataLoader(d, batch_size=4)))
        for v in FACTORIAL_VARIANTS:
            m = model(v)
            self.assertTrue(torch.isfinite(m(x)["logits"]).all(), v)

    def test_monitor_selection_tie_break(self):
        self.assertTrue(is_better({"auprc": 0.45, "auroc": 0.8}, 0.44, 0.85))
        self.assertTrue(is_better({"auprc": 0.45, "auroc": 0.82}, 0.45, 0.8))
        self.assertFalse(is_better({"auprc": 0.45, "auroc": 0.79}, 0.45, 0.8))

    def test_selected_checkpoint_must_match_completion_marker(self):
        checkpoint = {
            "epoch": 4,
            "monitor": {"auprc": 0.45, "auroc": 0.8, "brier": 0.2, "log_loss": 0.5},
        }
        marker = {"best_epoch": 4, "best_monitor_metrics": dict(checkpoint["monitor"])}
        validate_selected_checkpoint(marker, checkpoint)
        marker["best_epoch"] = 3
        with self.assertRaisesRegex(ValueError, "epoch"):
            validate_selected_checkpoint(marker, checkpoint)
        marker["best_epoch"] = 4
        marker["best_monitor_metrics"]["auprc"] = 0.46
        with self.assertRaisesRegex(ValueError, "monitor"):
            validate_selected_checkpoint(marker, checkpoint)

    def test_short_final_batch_accumulation_is_sample_weighted(self):
        class TinyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(1, 1, bias=False)

            def forward(self, inputs):
                return {"logits": self.linear(inputs["x"]).reshape(-1)}

        class TinyDataset(torch.utils.data.Dataset):
            def __init__(self):
                self.x = torch.tensor([[1.], [2.], [3.], [4.], [8.]])
                self.y = torch.tensor([0., 1., 0., 1., 1.])

            def __len__(self):
                return len(self.y)

            def __getitem__(self, index):
                return {"x": self.x[index]}, self.y[index]

        dataset = TinyDataset()
        full = TinyModel()
        accumulated = TinyModel()
        accumulated.load_state_dict(full.state_dict())
        full_optimizer = torch.optim.SGD(full.parameters(), lr=0.1)
        accumulated_optimizer = torch.optim.SGD(accumulated.parameters(), lr=0.1)
        full_loss = train_epoch(
            full, DataLoader(dataset, batch_size=5), full_optimizer,
            device=torch.device("cpu"), pos_weight=torch.tensor(1.), accumulation_steps=1,
        )
        accumulated_loss = train_epoch(
            accumulated, DataLoader(dataset, batch_size=4), accumulated_optimizer,
            device=torch.device("cpu"), pos_weight=torch.tensor(1.), accumulation_steps=2,
        )
        self.assertAlmostEqual(full_loss, accumulated_loss, places=7)
        self.assertTrue(torch.allclose(
            full.linear.weight, accumulated.linear.weight, atol=1e-7, rtol=0,
        ))

    def test_training_cli_requires_manifest_and_rejects_old_boolean(self):
        required = [
            "train-variant", "--context-root", "context", "--artifact-root", "artifacts",
            "--variant", "null",
        ]
        with self.assertRaises(SystemExit):
            parse_args([*required, "--protocol-locked"])
        parsed = parse_args([*required, "--protocol-manifest", "approved.json"])
        self.assertEqual(parsed.protocol_manifest, "approved.json")


if __name__ == "__main__":
    unittest.main()
