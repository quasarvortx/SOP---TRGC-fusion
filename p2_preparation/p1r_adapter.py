"""Lazy, read-only adapter for corrected P1R frozen features and checkpoints.

Importing this module does not import Torch, select CUDA, create directories,
or open any checkpoint. Neural-network work occurs only after an explicit call
to :func:`build_corrected_predictor`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from p2_preparation.guards import (
    EvaluationScope,
    assert_evaluation_scope,
    corrected_seed_paths,
)


INPUT_FIELDS = (
    "ehr_at_48", "ehr_at_cxr", "cxr", "cxr_age",
    "anchor_valid", "ehr_quality", "cxr_entropy",
)


@dataclass(frozen=True)
class FeatureBundle:
    features: dict[str, np.ndarray]
    stay_ids: np.ndarray
    subject_ids: np.ndarray
    labels: np.ndarray
    path: Path


def feature_cache_path(artifact_root: str | Path, seed: int, split: str) -> Path:
    if seed not in {42, 43, 44, 45, 46}:
        raise ValueError("seed must be one of 42, 43, 44, 45, 46")
    if split not in {"train", "val", "test"}:
        raise ValueError(f"unknown split: {split}")
    stage = 12 if split == "test" or seed in {45, 46} else 11
    return Path(artifact_root).expanduser().resolve() / "cache" / (
        f"trcg_stage{stage}_seed{seed}_{split}_features.npz"
    )


def load_feature_bundle(
    artifact_root: str | Path,
    *,
    seed: int,
    split: str,
    allow_retrospective_test: bool = False,
) -> FeatureBundle:
    """Load seed-matched frozen features after scope and manifest checks."""
    assert_evaluation_scope(EvaluationScope(
        split=split,
        purpose="evaluation",
        allow_retrospective_test=allow_retrospective_test,
    ))
    root = Path(artifact_root).expanduser().resolve()
    corrected_seed_paths(root, seed, require_exists=False)  # validates marker
    path = feature_cache_path(root, seed, split)
    if not path.is_file():
        raise FileNotFoundError(path)
    required = set(INPUT_FIELDS + ("stay_id", "subject_id", "label", "source_seed"))
    with np.load(path, allow_pickle=False) as source:
        missing = required - set(source.files)
        if missing:
            raise ValueError(f"feature cache missing fields: {sorted(missing)}")
        if int(np.asarray(source["source_seed"]).reshape(-1)[0]) != seed:
            raise ValueError("feature cache source_seed does not match requested seed")
        stay_ids = np.asarray(source["stay_id"]).astype(str)
        subject_ids = np.asarray(source["subject_id"]).astype(str)
        labels = np.asarray(source["label"], dtype=np.int64).reshape(-1)
        features = {key: np.asarray(source[key], dtype=np.float32).copy() for key in INPUT_FIELDS}
    n = len(stay_ids)
    if n == 0 or len(set(stay_ids)) != n:
        raise ValueError("feature cache has empty or duplicate stay IDs")
    if len(subject_ids) != n or len(labels) != n or not np.isin(labels, [0, 1]).all():
        raise ValueError("feature cache identifiers or labels are invalid")
    for key, value in features.items():
        if len(value) != n or not np.isfinite(value).all():
            raise ValueError(f"feature cache contains invalid {key}")
    if features["ehr_at_48"].shape != (n, 128):
        raise ValueError("ehr_at_48 must have shape [N, 128]")
    if features["ehr_at_cxr"].shape != (n, 128):
        raise ValueError("ehr_at_cxr must have shape [N, 128]")
    if features["cxr"].shape != (n, 512):
        raise ValueError("cxr must have shape [N, 512]")
    if features["ehr_quality"].shape != (n, 5):
        raise ValueError("ehr_quality must have shape [N, 5]")

    manifest_path = root / "cache" / "trcg_manifest.csv"
    manifest = pd.read_csv(
        manifest_path, dtype={"stay_id": str, "subject_id": str},
        usecols=["stay_id", "subject_id", "label", "split"],
    )
    manifest = manifest.loc[manifest.split == split].set_index("stay_id")
    if manifest.index.has_duplicates or set(manifest.index) != set(stay_ids):
        raise ValueError("feature cache stay IDs do not match active corrected manifest")
    aligned = manifest.loc[stay_ids]
    if not np.array_equal(aligned.subject_id.astype(str).to_numpy(), subject_ids):
        raise ValueError("feature cache subject IDs do not match active corrected manifest")
    if not np.array_equal(aligned.label.to_numpy(dtype=np.int64), labels):
        raise ValueError("feature cache labels do not match active corrected manifest")
    return FeatureBundle(features, stay_ids, subject_ids, labels, path)


def _safe_trcg_class():
    import torch
    from src.models.trcg_fusion import TRCGFusion

    class CorrectedSafeTRCG(TRCGFusion):
        def __init__(self, ehr_head, cxr_head, alignment):
            super().__init__(ehr_head, cxr_head, alignment)
            self.ehr_head.requires_grad_(False)
            self.cxr_head.requires_grad_(False)
            self.change.requires_grad_(False)

        def forward(self, batch):
            zt = batch["ehr_at_48"]
            za = batch["ehr_at_cxr"]
            zc = batch["cxr"]
            age = (batch["cxr_age"].view(-1, 1) / 48.0).clamp(0, 1)
            valid = batch["anchor_valid"].view(-1, 1).float()
            entropy = batch["cxr_entropy"].view(-1, 1)
            qe, qc = self.projections(za, zc)
            agreement = torch.cat([qc, qe, (qc - qe).abs(), qc * qe], dim=-1)
            clinical_change = torch.zeros_like(zt)
            ehr_reliability = torch.sigmoid(self.ehr_reliability(batch["ehr_quality"]))
            cxr_reliability = torch.sigmoid(self.cxr_reliability(torch.cat(
                [age, entropy, self.image_quality(zc)], dim=-1,
            )))
            delta = self.residual(torch.cat(
                [zc, za, clinical_change, agreement], dim=-1,
            ))
            gamma = torch.sigmoid(self.gate(torch.cat(
                [agreement, clinical_change, age, ehr_reliability,
                 cxr_reliability, valid], dim=-1,
            )))
            effective = gamma * cxr_reliability * valid
            fused = zt + effective * delta
            return {
                "logits": self.ehr_head(fused).squeeze(-1),
                "ehr_logits": self.ehr_head(zt).squeeze(-1),
                "effective": effective.squeeze(-1),
            }

    return CorrectedSafeTRCG


class TorchFusionPredictor:
    """Explicit frozen-model predictor; construction is the Torch import gate."""

    def __init__(self, model, *, device: str, batch_size: int, sources: Mapping[str, Path]):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.model = model
        self.device = device
        self.batch_size = batch_size
        self.sources = dict(sources)

    def predict_both(self, features: Mapping[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        import torch

        n = len(np.asarray(features["ehr_at_48"]))
        ehr_parts, fusion_parts = [], []
        self.model.eval()
        with torch.inference_mode():
            for start in range(0, n, self.batch_size):
                end = min(n, start + self.batch_size)
                batch = {
                    key: torch.as_tensor(
                        np.asarray(features[key])[start:end],
                        dtype=torch.float32,
                        device=self.device,
                    )
                    for key in INPUT_FIELDS
                }
                output = self.model(batch)
                ehr_parts.append(torch.sigmoid(output["ehr_logits"]).cpu().numpy())
                fusion_parts.append(torch.sigmoid(output["logits"]).cpu().numpy())
        return np.concatenate(ehr_parts), np.concatenate(fusion_parts)

    def __call__(self, features: Mapping[str, np.ndarray]) -> np.ndarray:
        return self.predict_both(features)[1]


def build_corrected_predictor(
    artifact_root: str | Path,
    *,
    seed: int,
    device: str,
    batch_size: int,
) -> TorchFusionPredictor:
    """Load exact corrected heads/alignment/fusion into the SafeTRCG architecture."""
    if device not in {"cpu", "cuda"}:
        raise ValueError("device must be 'cpu' or 'cuda'")
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    paths = corrected_seed_paths(artifact_root, seed, require_exists=True)
    states = {
        key: torch.load(path, map_location="cpu", weights_only=True)
        for key, path in paths.items()
    }
    fusion_settings = states["fusion"].get("settings", {})
    if fusion_settings.get("variant") != "safe_age":
        raise ValueError("fusion checkpoint is not the corrected safe_age variant")
    if int(fusion_settings.get("seed", -1)) != seed:
        raise ValueError("fusion checkpoint seed metadata mismatch")
    ehr_state = states["ehr"]["model"]
    cxr_state = states["cxr"]["model"]
    model_class = _safe_trcg_class()
    model = model_class(
        {"weight": ehr_state["head.weight"], "bias": ehr_state["head.bias"]},
        {"weight": cxr_state["head.weight"], "bias": cxr_state["head.bias"]},
        states["alignment"]["model"],
    )
    model.load_state_dict(states["fusion"]["model"], strict=True)
    model.requires_grad_(False).to(torch.device(device)).eval()
    return TorchFusionPredictor(
        model, device=device, batch_size=batch_size, sources=paths,
    )
