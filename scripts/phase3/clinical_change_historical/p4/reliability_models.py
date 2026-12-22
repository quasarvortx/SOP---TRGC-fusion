"""P4 controlled age/change/acquisition-proxy reliability ablations.

The 8 variants share one architecture, parameter count and random initialization.
Only declared gate-context blocks are enabled/disabled; residual content is fixed.
Neither CXR entropy nor unverified quality labels enter the primary factorial.
"""
from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn

FACTORIAL_VARIANTS = {
    "null": (False, False, False),
    "a": (True, False, False),
    "c": (False, True, False),
    "q": (False, False, True),
    "ac": (True, True, False),
    "aq": (True, False, True),
    "cq": (False, True, True),
    "acq": (True, True, True),
}


class ReliabilityFusion(nn.Module):
    """Frozen EHR head + alignment-informed gated CXR residual.

    The masks control only the amount of residual correction. They never enter
    the residual-content network. The alignment projectors and EHR head come
    from the completed, verified B2 training stages and remain frozen.
    """

    def __init__(
        self,
        ehr_head: nn.Module,
        alignment: nn.Module,
        *,
        variant: str,
        clinical_dim: int = 10,
        quality_dim: int = 10,
        ehr_dim: int = 128,
        cxr_dim: int = 512,
        projection_dim: int | None = None,
        hidden_dim: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if variant not in FACTORIAL_VARIANTS:
            raise ValueError(f"Unknown P4 factorial variant: {variant}")
        if min(clinical_dim, quality_dim, ehr_dim, cxr_dim, hidden_dim) < 1:
            raise ValueError("P4 feature dimensions must be positive")
        self.variant = variant
        self.enabled = FACTORIAL_VARIANTS[variant]
        self.ehr_dim, self.cxr_dim = ehr_dim, cxr_dim
        self.clinical_dim, self.quality_dim = clinical_dim, quality_dim
        if projection_dim is None:
            alignment.eval()
            with torch.no_grad():
                try:
                    anchor_device = next(alignment.parameters()).device
                except StopIteration:
                    anchor_device = torch.device("cpu")
                projected_ehr, projected_cxr = alignment(
                    torch.zeros((1, ehr_dim), device=anchor_device),
                    torch.zeros((1, cxr_dim), device=anchor_device),
                )
            if projected_ehr.ndim != 2 or projected_ehr.shape != projected_cxr.shape:
                raise ValueError("V2 alignment must return equal-width EHR/CXR projections")
            projection_dim = int(projected_ehr.shape[1])
        if projection_dim < 1:
            raise ValueError("V2 alignment projection width is invalid")
        self.alignment_dim = projection_dim * 4
        self.ehr_head = ehr_head
        self.alignment = alignment
        self.ehr_head.requires_grad_(False).eval()
        self.alignment.requires_grad_(False).eval()
        self.age_encoder = nn.Sequential(nn.Linear(1, 16), nn.GELU())
        self.change_encoder = nn.Sequential(nn.Linear(3 * clinical_dim + 5, 32), nn.GELU())
        self.quality_encoder = nn.Sequential(nn.Linear(2 * quality_dim + 2, 16), nn.GELU())
        self.residual = nn.Sequential(
            nn.Linear(cxr_dim + ehr_dim + self.alignment_dim, hidden_dim),
            nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, ehr_dim),
        )
        self.gate = nn.Sequential(
            nn.Linear(self.alignment_dim + 5 + 1 + 16 + 32 + 16, hidden_dim),
            nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        # Start with a small correction rather than overwriting the EHR baseline.
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)
        nn.init.constant_(self.gate[-1].bias, -2.0)

    def train(self, mode: bool = True):
        super().train(mode)
        self.ehr_head.eval()
        self.alignment.eval()
        return self

    @staticmethod
    def _float(batch: Mapping[str, torch.Tensor], field: str, ndim: int) -> torch.Tensor:
        if field not in batch:
            raise KeyError(f"Missing P4 feature: {field}")
        x = batch[field].float()
        if x.ndim != ndim or not torch.isfinite(x).all():
            raise ValueError(f"P4 {field} has invalid rank or nonfinite values")
        return x

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        ehr = self._float(batch, "ehr_at_48", 2)
        ehr_at_cxr = self._float(batch, "ehr_at_cxr", 2)
        cxr = self._float(batch, "cxr", 2)
        age = self._float(batch, "cxr_age", 1).view(-1, 1)
        anchor = self._float(batch, "anchor_valid", 1).view(-1, 1)
        ehr_quality = self._float(batch, "ehr_quality", 2)
        n = len(ehr)
        if ehr.shape != (n, self.ehr_dim) or ehr_at_cxr.shape != ehr.shape:
            raise ValueError("P4 EHR representation shape mismatch")
        if cxr.shape != (n, self.cxr_dim) or age.shape != (n, 1) or ehr_quality.shape != (n, 5):
            raise ValueError("P4 CXR, age or EHR quality shape mismatch")
        if (age < 0).any() or (age > 48).any() or not torch.isin(anchor, torch.tensor([0., 1.], device=anchor.device)).all():
            raise ValueError("P4 age or anchor validity is outside declared bounds")
        with torch.no_grad():
            p_ehr, p_cxr = self.alignment(ehr_at_cxr, cxr)
        if p_ehr.shape != (n, self.alignment_dim // 4) or p_cxr.shape != p_ehr.shape:
            raise ValueError("P4 alignment projection shape mismatch")
        agreement = torch.cat((p_ehr, p_cxr, (p_ehr - p_cxr).abs(), p_ehr * p_cxr), dim=1)
        # Disabled branches are constant zero and do not get gradients.
        age_context = self.age_encoder(age / 48.0) if self.enabled[0] else age.new_zeros((n, 16))
        if self.enabled[1]:
            signed = self._float(batch, "clinical_signed_standardized", 2)
            abs_change = self._float(batch, "clinical_absolute_standardized", 2)
            pair = self._float(batch, "clinical_pair_mask", 2)
            magnitude = self._float(batch, "clinical_change_magnitude", 1).view(-1, 1)
            coverage = self._float(batch, "clinical_change_coverage", 1).view(-1, 1)
            post_obs = self._float(batch, "clinical_post_observation_count", 1).view(-1, 1)
            post_vars = self._float(batch, "clinical_post_variable_count", 1).view(-1, 1)
            available = self._float(batch, "clinical_change_available", 1).view(-1, 1)
            if any(v.shape != (n, self.clinical_dim) for v in (signed, abs_change, pair)):
                raise ValueError("P4 clinical-change dimensionality mismatch")
            binary = torch.tensor([0., 1.], device=pair.device)
            if not torch.isin(pair, binary).all() or not torch.isin(available, binary).all():
                raise ValueError("P4 clinical availability masks must be binary")
            if ((pair.sum(1, keepdim=True) > 0).float() != available).any():
                raise ValueError("P4 clinical availability inconsistent with pair mask")
            change_context = self.change_encoder(torch.cat(
                (signed * pair, abs_change * pair, pair, magnitude, coverage,
                 post_obs, post_vars, available), dim=1)) * available
        else:
            change_context = age.new_zeros((n, 32))
        if self.enabled[2]:
            proxy = self._float(batch, "quality_proxy_normalized", 2)
            proxy_mask = self._float(batch, "quality_proxy_available", 2)
            low = self._float(batch, "quality_proxy_low_reliability", 1).view(-1, 1)
            any_avail = self._float(batch, "quality_proxy_any_available", 1).view(-1, 1)
            if proxy.shape != (n, self.quality_dim) or proxy_mask.shape != proxy.shape:
                raise ValueError("P4 acquisition proxy dimensionality mismatch")
            binary = torch.tensor([0., 1.], device=proxy_mask.device)
            if (not torch.isin(proxy_mask, binary).all()
                    or not torch.isin(low, binary).all()
                    or not torch.isin(any_avail, binary).all()):
                raise ValueError("P4 quality availability flags must be binary")
            if ((proxy_mask.sum(1, keepdim=True) > 0).float() != any_avail).any():
                raise ValueError("P4 quality availability is inconsistent with proxy masks")
            if ((any_avail == 0) & (low != 0)).any():
                raise ValueError("P4 missing quality proxies cannot be marked low reliability")
            quality_context = self.quality_encoder(torch.cat(
                (proxy * proxy_mask, proxy_mask, low, any_avail), dim=1)) * any_avail
        else:
            quality_context = age.new_zeros((n, 16))
        residual = self.residual(torch.cat((cxr, ehr_at_cxr, agreement), dim=1))
        gate = torch.sigmoid(self.gate(torch.cat((agreement, ehr_quality, anchor,
                                                age_context, change_context, quality_context), dim=1)))
        effective_gate = gate * anchor
        fused = ehr + effective_gate * residual
        return {"logits": self.ehr_head(fused).reshape(-1),
                "ehr_logits": self.ehr_head(ehr).reshape(-1),
                "gamma": gate.reshape(-1), "effective": effective_gate.reshape(-1)}
