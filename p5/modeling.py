"""P5 primary-model adapters and explicitly isolated supervised losses."""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from p3.models import CorrectedSafeTRCG, FrozenMLPFusionModel
from p4.reliability_models import ReliabilityFusion


MODEL_SPECS: dict[str, dict[str, Any]] = {
    "ehr": {"family": "ehr_encoder", "loss": "fit_weighted_bce"},
    "frozen_mlp": {"family": "frozen_mlp", "loss": "fit_weighted_bce"},
    "safe_trcg": {
        "family": "safe_trcg", "loss": "fit_weighted_bce_plus_predeclared_safe_age_penalty",
    },
    "p4_null_w": {"family": "reliability_null", "loss": "fit_weighted_bce"},
    "p4_a_w": {"family": "reliability_age", "loss": "fit_weighted_bce"},
    "p5_null_u": {"family": "reliability_null", "loss": "unweighted_bce"},
}


def loss_mode(model_name: str) -> str:
    if model_name not in MODEL_SPECS:
        raise ValueError(f"Unknown P5 primary model: {model_name}")
    return str(MODEL_SPECS[model_name]["loss"])


def build_reliability_primary(
    model_name: str,
    *,
    ehr_head: nn.Module,
    alignment: nn.Module,
    seed: int,
    clinical_dim: int = 10,
    quality_dim: int = 10,
) -> ReliabilityFusion:
    if model_name not in {"p4_null_w", "p4_a_w", "p5_null_u"}:
        raise ValueError("P5 reliability builder received a non-reliability model")
    variant = "a" if model_name == "p4_a_w" else "null"
    # Reset immediately before the trainable P4 topology is initialized.  The
    # frozen upstream modules are supplied by a hash-verified P5 run.
    torch.manual_seed(int(seed))
    return ReliabilityFusion(
        ehr_head, alignment, variant=variant,
        clinical_dim=int(clinical_dim), quality_dim=int(quality_dim),
        projection_dim=128, hidden_dim=128, dropout=0.2,
    )


def build_primary_model(
    model_name: str,
    *,
    seed: int,
    dependencies: Mapping[str, Any],
) -> nn.Module:
    """Construct one declared model from already verified P5-only dependencies."""
    if model_name not in MODEL_SPECS:
        raise ValueError(f"Unknown P5 primary model: {model_name}")
    if model_name == "ehr":
        model = dependencies.get("ehr_model")
        if not isinstance(model, nn.Module):
            raise ValueError("P5 EHR model dependency is missing")
        return model
    if model_name == "frozen_mlp":
        torch.manual_seed(int(seed))
        return FrozenMLPFusionModel(hidden_dim=256, fusion_dim=128, dropout=0.2)
    if model_name == "safe_trcg":
        required = ("ehr_head_state", "cxr_head_state", "alignment_state")
        if any(name not in dependencies for name in required):
            raise ValueError("P5 SafeTRCG verified head/alignment states are missing")
        torch.manual_seed(int(seed))
        return CorrectedSafeTRCG(
            dependencies["ehr_head_state"], dependencies["cxr_head_state"],
            dependencies["alignment_state"],
        )
    head = dependencies.get("ehr_head")
    alignment = dependencies.get("alignment")
    if not isinstance(head, nn.Module) or not isinstance(alignment, nn.Module):
        raise ValueError("P5 reliability model verified EHR head/alignment are missing")
    return build_reliability_primary(
        model_name, ehr_head=head, alignment=alignment, seed=seed,
        clinical_dim=int(dependencies.get("clinical_dim", 10)),
        quality_dim=int(dependencies.get("quality_dim", 10)),
    )


def loss_sum_for_primary(
    model_name: str,
    output: Mapping[str, torch.Tensor],
    batch: Mapping[str, torch.Tensor],
    labels: torch.Tensor,
    *,
    fit_pos_weight: torch.Tensor,
) -> torch.Tensor:
    """Return a per-sample-summed objective for correct accumulation weighting."""
    mode = loss_mode(model_name)
    logits = output["logits"].float().reshape(-1)
    y = labels.float().reshape(-1)
    if logits.shape != y.shape:
        raise ValueError("P5 logits and labels are unaligned")
    if mode == "unweighted_bce":
        return F.binary_cross_entropy_with_logits(logits, y, reduction="sum")
    mortality = F.binary_cross_entropy_with_logits(
        logits, y, pos_weight=fit_pos_weight, reduction="sum",
    )
    if mode == "fit_weighted_bce":
        return mortality
    if mode != "fit_weighted_bce_plus_predeclared_safe_age_penalty":
        raise ValueError("P5 loss mode is unsupported")
    required = ("ehr_at_48", "ehr_at_cxr", "cxr_age", "anchor_valid")
    if any(name not in batch for name in required) or "gamma" not in output:
        raise ValueError("P5 SafeTRCG penalty inputs are incomplete")
    with torch.no_grad():
        change = (batch["ehr_at_48"] - batch["ehr_at_cxr"]).norm(dim=-1)
        change = change / (change + 3.0)
        age = (batch["cxr_age"].reshape(-1) / 48.0).clamp(0, 1)
        prior = age * change * batch["anchor_valid"].reshape(-1)
    return mortality + 0.02 * (output["gamma"].reshape(-1) * prior).sum()

