"""P3 unrestricted MLP configurations and corrected SafeTRCG comparator."""
from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from src.models.trcg_fusion import TRCGFusion


class UnrestrictedFusionMLP(nn.Module):
    """Direct MLP over EHR, CXR, and normalized image age; no gating path."""

    def __init__(
        self,
        *,
        ehr_dim: int = 128,
        cxr_dim: int = 512,
        hidden_dim: int = 256,
        fusion_dim: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if min(ehr_dim, cxr_dim, hidden_dim, fusion_dim) < 1:
            raise ValueError("fusion dimensions must be positive")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        self.ehr_dim = int(ehr_dim)
        self.cxr_dim = int(cxr_dim)
        self.mlp = nn.Sequential(
            nn.Linear(ehr_dim + cxr_dim + 1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.output = nn.Linear(fusion_dim, 1)

    def forward(
        self,
        ehr_embedding: torch.Tensor,
        cxr_embedding: torch.Tensor,
        delta_t: torch.Tensor,
    ) -> torch.Tensor:
        if ehr_embedding.ndim != 2 or ehr_embedding.shape[1] != self.ehr_dim:
            raise ValueError("EHR embedding has incorrect shape")
        if cxr_embedding.ndim != 2 or cxr_embedding.shape[1] != self.cxr_dim:
            raise ValueError("CXR embedding has incorrect shape")
        if len(ehr_embedding) != len(cxr_embedding):
            raise ValueError("EHR and CXR batch sizes differ")
        age = delta_t.reshape(-1, 1)
        if len(age) != len(ehr_embedding):
            raise ValueError("Delta_t batch size differs from embeddings")
        fused = self.mlp(torch.cat((ehr_embedding, cxr_embedding, age / 48.0), dim=1))
        return self.output(fused).reshape(-1)


class FrozenMLPFusionModel(nn.Module):
    def __init__(self, **fusion_kwargs) -> None:
        super().__init__()
        self.fusion = UnrestrictedFusionMLP(**fusion_kwargs)

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        logits = self.fusion(batch["ehr_at_48"], batch["cxr"], batch["cxr_age"])
        return {"logits": logits}


def configure_selective_encoder_layers(ehr_model: nn.Module, cxr_model: nn.Module) -> None:
    """Freeze encoders except the final EHR block/norm and CXR ResNet layer4."""
    ehr_model.requires_grad_(False)
    cxr_model.requires_grad_(False)
    try:
        ehr_layers = ehr_model.encoder.encoder.layers
        ehr_out_norm = ehr_model.encoder.out_norm
        cxr_layer4 = cxr_model.encoder.layer4
    except AttributeError as exc:
        raise TypeError("encoder architecture does not expose the expected final layers") from exc
    if len(ehr_layers) < 1:
        raise ValueError("EHR encoder has no Transformer layers")
    ehr_layers[-1].requires_grad_(True)
    ehr_out_norm.requires_grad_(True)
    cxr_layer4.requires_grad_(True)


def _freeze_batchnorm_running_statistics(module: nn.Module) -> None:
    """Keep pretrained BatchNorm statistics fixed without freezing affine gradients."""
    for child in module.modules():
        if isinstance(child, nn.modules.batchnorm._BatchNorm):
            child.eval()


class SelectiveEncoderMLPFusionModel(nn.Module):
    def __init__(
        self,
        ehr_model: nn.Module,
        cxr_model: nn.Module,
        **fusion_kwargs,
    ) -> None:
        super().__init__()
        self.ehr_model = ehr_model
        self.cxr_model = cxr_model
        configure_selective_encoder_layers(self.ehr_model, self.cxr_model)
        self.fusion = UnrestrictedFusionMLP(**fusion_kwargs)

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            # Frozen BatchNorm/dropout layers must retain inference behavior;
            # only the declared final encoder blocks enter training mode.
            self.ehr_model.eval()
            self.cxr_model.eval()
            self.ehr_model.encoder.encoder.layers[-1].train()
            self.ehr_model.encoder.out_norm.train()
            self.cxr_model.encoder.layer4.train()
            _freeze_batchnorm_running_statistics(self.cxr_model.encoder.layer4)
            self.fusion.train()
        return self

    def forward(self, batch: Mapping[str, object]) -> dict[str, torch.Tensor]:
        ehr_embedding = self.ehr_model.encoder(batch["ehr"])
        cxr_embedding = self.cxr_model.encoder(batch["image"])
        logits = self.fusion(ehr_embedding, cxr_embedding, batch["cxr_age"])
        return {"logits": logits}


class CorrectedSafeTRCG(TRCGFusion):
    """Corrected `safe_age` comparator, refit on the P3 inner-training fold."""

    def __init__(
        self,
        ehr_head_state: Mapping[str, torch.Tensor],
        cxr_head_state: Mapping[str, torch.Tensor],
        alignment_state: Mapping[str, torch.Tensor] | None,
    ) -> None:
        super().__init__(ehr_head_state, cxr_head_state, alignment_state)
        nn.init.zeros_(self.residual[-2].weight)
        nn.init.zeros_(self.residual[-2].bias)
        self.ehr_head.requires_grad_(False)
        self.cxr_head.requires_grad_(False)
        self.change.requires_grad_(False)

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        ehr_at_48 = batch["ehr_at_48"]
        ehr_at_cxr = batch["ehr_at_cxr"]
        cxr = batch["cxr"]
        age = (batch["cxr_age"].reshape(-1, 1) / 48.0).clamp(0, 1)
        anchor_valid = batch["anchor_valid"].reshape(-1, 1).float()
        entropy = batch["cxr_entropy"].reshape(-1, 1)
        ehr_projection, cxr_projection = self.projections(ehr_at_cxr, cxr)
        agreement = torch.cat((
            cxr_projection,
            ehr_projection,
            (cxr_projection - ehr_projection).abs(),
            cxr_projection * ehr_projection,
        ), dim=1)
        clinical_change = torch.zeros_like(ehr_at_48)
        ehr_reliability = torch.sigmoid(self.ehr_reliability(batch["ehr_quality"]))
        cxr_reliability = torch.sigmoid(self.cxr_reliability(torch.cat((
            age, entropy, self.image_quality(cxr),
        ), dim=1)))
        residual = self.residual(torch.cat((
            cxr, ehr_at_cxr, clinical_change, agreement,
        ), dim=1))
        gamma = torch.sigmoid(self.gate(torch.cat((
            agreement,
            clinical_change,
            age,
            ehr_reliability,
            cxr_reliability,
            anchor_valid,
        ), dim=1)))
        effective = gamma * cxr_reliability * anchor_valid
        fused = ehr_at_48 + effective * residual
        return {
            "logits": self.ehr_head(fused).reshape(-1),
            "ehr_logits": self.ehr_head(ehr_at_48).reshape(-1),
            "gamma": gamma.reshape(-1),
            "r_cxr": cxr_reliability.reshape(-1),
            "effective": effective.reshape(-1),
            "delta": residual,
        }


def safe_trcg_loss(
    output: Mapping[str, torch.Tensor],
    batch: Mapping[str, torch.Tensor],
    labels: torch.Tensor,
    pos_weight: torch.Tensor,
) -> torch.Tensor:
    mortality = F.binary_cross_entropy_with_logits(
        output["logits"], labels.float(), pos_weight=pos_weight,
    )
    with torch.no_grad():
        change = (batch["ehr_at_48"] - batch["ehr_at_cxr"]).norm(dim=-1)
        change = change / (change + 3.0)
        age = (batch["cxr_age"] / 48.0).clamp(0, 1)
        prior = age * change * batch["anchor_valid"]
    return mortality + 0.02 * (output["gamma"] * prior).mean()


def parameter_counts(model: nn.Module) -> dict[str, int]:
    return {
        "total": int(sum(parameter.numel() for parameter in model.parameters())),
        "trainable": int(sum(
            parameter.numel() for parameter in model.parameters()
            if parameter.requires_grad
        )),
    }
