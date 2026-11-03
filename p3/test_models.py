import unittest

import torch
from torch import nn


class UnrestrictedMLPTests(unittest.TestCase):
    def test_forward_concatenates_ehr_cxr_and_delta_without_gate(self):
        from p3.models import FrozenMLPFusionModel

        model = FrozenMLPFusionModel(
            ehr_dim=2, cxr_dim=3, hidden_dim=4, fusion_dim=2, dropout=0.0,
        )
        output = model({
            "ehr_at_48": torch.zeros(5, 2),
            "cxr": torch.zeros(5, 3),
            "cxr_age": torch.arange(5, dtype=torch.float32),
        })

        self.assertEqual(output["logits"].shape, (5,))
        parameter_names = list(dict(model.named_parameters()))
        self.assertFalse(any("gate" in name for name in parameter_names))
        self.assertFalse(any("reliability" in name for name in parameter_names))

    def test_parameter_count_is_exact(self):
        from p3.models import FrozenMLPFusionModel, parameter_counts

        model = FrozenMLPFusionModel(
            ehr_dim=2, cxr_dim=3, hidden_dim=4, fusion_dim=2, dropout=0.0,
        )
        self.assertEqual(parameter_counts(model), {"total": 49, "trainable": 49})


class _ToyEHRCore(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList([nn.Linear(2, 2), nn.Linear(2, 2)])
        self.out_norm = nn.LayerNorm(2)

    def forward(self, batch):
        value = batch["x"]
        for layer in self.encoder.layers:
            value = layer(value)
        return self.out_norm(value)


class _ToyEHR(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = _ToyEHRCore()
        self.head = nn.Linear(2, 1)


class _ToyCXRCore(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Linear(3, 3)
        self.layer4 = nn.Linear(3, 3)

    def forward(self, image):
        return self.layer4(self.stem(image))


class _ToyCXR(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = _ToyCXRCore()
        self.head = nn.Linear(3, 1)


class _ToyCXRWithBatchNormCore(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Linear(3, 3)
        self.layer4 = nn.Sequential(nn.Linear(3, 3), nn.BatchNorm1d(3))

    def forward(self, image):
        return self.layer4(self.stem(image))


class _ToyCXRWithBatchNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = _ToyCXRWithBatchNormCore()
        self.head = nn.Linear(3, 1)


class SelectiveFineTuningTests(unittest.TestCase):
    def test_layer4_batchnorm_stays_eval_with_affine_gradients_after_repeated_train(self):
        from p3.models import SelectiveEncoderMLPFusionModel

        model = SelectiveEncoderMLPFusionModel(
            _ToyEHR(), _ToyCXRWithBatchNorm(),
            ehr_dim=2, cxr_dim=3, hidden_dim=4, fusion_dim=2, dropout=0.0,
        )
        batch_norm = model.cxr_model.encoder.layer4[1]

        model.train()
        model.train()
        self.assertFalse(batch_norm.training)
        self.assertTrue(batch_norm.weight.requires_grad)
        running_mean = batch_norm.running_mean.detach().clone()

        output = model({
            "ehr": {"x": torch.ones(1, 2)},
            "image": torch.ones(1, 3),
            "cxr_age": torch.tensor([12.0]),
        })
        output["logits"].sum().backward()
        torch.testing.assert_close(batch_norm.running_mean, running_mean)
        self.assertIsNotNone(model.cxr_model.encoder.layer4[0].weight.grad)
        self.assertIsNotNone(batch_norm.weight.grad)

    def test_only_declared_final_encoder_layers_and_mlp_receive_gradients(self):
        from p3.models import SelectiveEncoderMLPFusionModel

        model = SelectiveEncoderMLPFusionModel(
            _ToyEHR(),
            _ToyCXR(),
            ehr_dim=2,
            cxr_dim=3,
            hidden_dim=4,
            fusion_dim=2,
            dropout=0.0,
        )
        output = model({
            "ehr": {"x": torch.ones(4, 2)},
            "image": torch.ones(4, 3),
            "cxr_age": torch.tensor([0.0, 12.0, 24.0, 48.0]),
        })
        output["logits"].sum().backward()

        self.assertFalse(model.ehr_model.encoder.encoder.layers[0].weight.requires_grad)
        self.assertIsNone(model.ehr_model.encoder.encoder.layers[0].weight.grad)
        self.assertTrue(model.ehr_model.encoder.encoder.layers[-1].weight.requires_grad)
        self.assertIsNotNone(model.ehr_model.encoder.encoder.layers[-1].weight.grad)
        self.assertTrue(model.ehr_model.encoder.out_norm.weight.requires_grad)
        self.assertTrue(model.cxr_model.encoder.layer4.weight.requires_grad)
        self.assertIsNotNone(model.cxr_model.encoder.layer4.weight.grad)
        self.assertFalse(model.cxr_model.encoder.stem.weight.requires_grad)
        self.assertFalse(model.ehr_model.head.weight.requires_grad)
        self.assertFalse(model.cxr_model.head.weight.requires_grad)

        model.train()
        self.assertFalse(model.cxr_model.encoder.stem.training)
        self.assertTrue(model.cxr_model.encoder.layer4.training)


class CorrectedSafeTRCGTests(unittest.TestCase):
    def test_safe_trcg_is_a_separate_gated_comparator(self):
        from p3.models import CorrectedSafeTRCG

        ehr_head = {
            "weight": torch.zeros(1, 128),
            "bias": torch.zeros(1),
        }
        cxr_head = {
            "weight": torch.zeros(1, 512),
            "bias": torch.zeros(1),
        }
        model = CorrectedSafeTRCG(ehr_head, cxr_head, alignment_state=None)
        batch = {
            "ehr_at_48": torch.zeros(2, 128),
            "ehr_at_cxr": torch.zeros(2, 128),
            "cxr": torch.zeros(2, 512),
            "cxr_age": torch.tensor([1.0, 24.0]),
            "anchor_valid": torch.ones(2),
            "ehr_quality": torch.zeros(2, 5),
            "cxr_entropy": torch.zeros(2),
        }

        output = model(batch)

        self.assertEqual(output["logits"].shape, (2,))
        self.assertIn("gamma", output)
        self.assertTrue(any("gate" in name for name, _ in model.named_parameters()))
        self.assertFalse(model.ehr_head.weight.requires_grad)
        self.assertFalse(model.cxr_head.weight.requires_grad)


if __name__ == "__main__":
    unittest.main()
