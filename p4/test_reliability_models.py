"""Synthetic CPU tests for the eight controlled P4 factorial gate variants."""
from __future__ import annotations

import unittest

import torch
from torch import nn

from p4.reliability_models import FACTORIAL_VARIANTS, ReliabilityFusion


class DummyAlignment(nn.Module):
    def __init__(self):
        super().__init__()
        self.e = nn.Linear(128, 128)
        self.c = nn.Linear(512, 128)

    def forward(self, ehr, cxr):
        return self.e(ehr), self.c(cxr)


def sample(n=4):
    torch.manual_seed(207)
    pair = torch.zeros(n, 10)
    pair[0, 0] = 1
    pair[1, 1] = 1
    values = torch.zeros(n, 10)
    values[0, 0] = 0.5
    values[1, 1] = -1.0
    return {
        "ehr_at_48": torch.randn(n, 128),
        "ehr_at_cxr": torch.randn(n, 128),
        "cxr": torch.randn(n, 512),
        "cxr_age": torch.tensor([0., 4., 16., 36.])[:n],
        "anchor_valid": torch.ones(n),
        "ehr_quality": torch.randn(n, 5),
        "clinical_signed_standardized": values,
        "clinical_absolute_standardized": values.abs(),
        "clinical_pair_mask": pair,
        "clinical_change_magnitude": torch.tensor([0.5, 1., 0., 0.])[:n],
        "clinical_change_coverage": torch.tensor([.1, .1, 0., 0.])[:n],
        "clinical_post_observation_count": torch.zeros(n),
        "clinical_post_variable_count": torch.zeros(n),
        "clinical_change_available": torch.tensor([1., 1., 0., 0.])[:n],
        "quality_proxy_normalized": torch.randn(n, 10),
        "quality_proxy_available": torch.ones(n, 10),
        "quality_proxy_low_reliability": torch.tensor([0., 1., 0., 0.])[:n],
        "quality_proxy_any_available": torch.ones(n),
    }


def construct(variant):
    return ReliabilityFusion(nn.Linear(128, 1), DummyAlignment(), variant=variant)


class P4FactorialTest(unittest.TestCase):
    def test_eight_variants_have_equal_parameter_counts_and_initialization(self):
        counts = set()
        state = None
        for variant in FACTORIAL_VARIANTS:
            torch.manual_seed(42)
            model = construct(variant)
            counts.add(sum(p.numel() for p in model.parameters()))
            if state is None:
                state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                for k, v in model.state_dict().items():
                    self.assertTrue(torch.equal(v, state[k]), f"{variant}: {k}")
        self.assertEqual(len(counts), 1)

    def test_disabled_branches_cannot_change_logits(self):
        for variant in FACTORIAL_VARIANTS:
            model = construct(variant).eval()
            x = sample()
            with torch.no_grad():
                first = model(x)["logits"]
                changed = dict(x)
                if not FACTORIAL_VARIANTS[variant][0]:
                    changed["cxr_age"] = torch.tensor([48., 30., 20., 1.])
                if not FACTORIAL_VARIANTS[variant][1]:
                    changed["clinical_signed_standardized"] = torch.randn(4, 10)
                    changed["clinical_change_magnitude"] = torch.ones(4)
                if not FACTORIAL_VARIANTS[variant][2]:
                    changed["quality_proxy_normalized"] = torch.randn(4, 10)
                second = model(changed)["logits"]
            self.assertTrue(torch.equal(first, second), variant)

    def test_gradients_only_for_enabled_branches(self):
        for variant, flags in FACTORIAL_VARIANTS.items():
            model = construct(variant)
            out = model(sample())["logits"].sum()
            out.backward()
            for enabled, layer in zip(flags, (
                model.age_encoder, model.change_encoder, model.quality_encoder,
            )):
                gradients = [p.grad for p in layer.parameters()]
                self.assertEqual(any(g is not None for g in gradients), enabled, variant)
            self.assertFalse(any(p.grad is not None for p in model.ehr_head.parameters()))
            self.assertFalse(any(p.grad is not None for p in model.alignment.parameters()))

    def test_missing_change_different_from_observed_zero(self):
        model = construct("c")
        x = sample()
        # Row 0: observed change exactly zero, mask still 1.
        x["clinical_signed_standardized"][0, 0] = 0
        x["clinical_absolute_standardized"][0, 0] = 0
        x["clinical_change_magnitude"][0] = 0
        # Row 2: no paired observations; availability remains 0.
        a = model._float(x, "clinical_change_available", 1)
        self.assertEqual(a[0].item(), 1.)
        self.assertEqual(a[2].item(), 0.)
        self.assertEqual(x["clinical_pair_mask"][0].sum().item(), 1.)
        self.assertEqual(x["clinical_pair_mask"][2].sum().item(), 0.)
        self.assertEqual(model(x)["logits"].shape, (4,))

    def test_bad_feature_shapes_and_timing_fail(self):
        model = construct("acq")
        x = sample()
        x["cxr_age"][0] = 49.
        with self.assertRaises(ValueError):
            model(x)
        x = sample()
        x["quality_proxy_normalized"] = torch.ones(4, 7)
        with self.assertRaises(ValueError):
            model(x)
        x = sample()
        x["clinical_change_available"][0] = 0.
        with self.assertRaises(ValueError):
            model(x)

    def test_quality_availability_flags_must_be_binary_and_consistent(self):
        model = construct("q")
        x = sample()
        x["quality_proxy_low_reliability"][0] = 0.5
        with self.assertRaisesRegex(ValueError, "quality"):
            model(x)
        x = sample()
        x["quality_proxy_any_available"][0] = 0.
        with self.assertRaisesRegex(ValueError, "quality"):
            model(x)

    def test_gate_hard_masks_missing_anchor(self):
        model = construct("acq").eval()
        x = sample()
        x["anchor_valid"][0] = 0.
        with torch.no_grad():
            output = model(x)
        self.assertEqual(output["effective"][0].item(), 0.)
        self.assertEqual(output["logits"][0].item(), output["ehr_logits"][0].item())

    def test_predictive_entropy_not_in_primary_factorial(self):
        model = construct("acq").eval()
        x = sample()
        with torch.no_grad():
            first = model(x)["logits"]
            x["cxr_prediction_entropy"] = torch.rand(4)
            last = model(x)["logits"]
        self.assertTrue(torch.equal(first, last))


if __name__ == "__main__":
    unittest.main()
