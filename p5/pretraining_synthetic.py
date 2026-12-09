"""Synthetic-only CPU verification of P5 production contracts.

This is intentionally not imported by the production CLI.  It uses synthetic
identifiers and temporary paths below ``p5/generated`` and cannot create an
``AuthorizedRuntime`` or an approved protocol.
"""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from p1r.ehr import VARIABLES
from p5.calibration import fit_positive_slope_platt
from p5.evaluation import EvaluationPlan, PredictionRun, sealed_evaluate_once
from p5.hashing import canonical_hash, file_sha256, ordered_string_hash
from p5.historical_outer import HistoricalOuterBundle, build_historical_outer_bundle
from p5.ledger import FoldAuthorization
from p5.modeling import build_primary_model, loss_sum_for_primary
from p5.production_artifacts import (
    CompletionContract,
    load_prediction_artifact,
    verify_stage_completion,
    write_prediction_artifact,
    write_stage_completion,
)
from p5.production_context import (
    ProductionPreflight, enrich_outer_bundle_for_context, prepare_production_context,
)
from p5.splitting import GENERATED_ROOT
from p5.training import RoleTensorDataset, TrainingContract, run_fit_monitor_training
from p5.v2_splitting import INNER_ROLE_SEED, make_v2_four_role_split
from src.models.trcg_fusion import AlignmentProjectors


MODELS = ("ehr", "frozen_mlp", "safe_trcg", "p4_null_w", "p4_a_w", "p5_null_u")


class _TinyEHR(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.head = nn.Linear(128, 1)

    def forward(self, batch):
        return {"logits": self.head(batch["ehr_at_48"]).reshape(-1)}


class _TinyAlignment(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.ehr = nn.Linear(128, 128)
        self.cxr = nn.Linear(512, 128)

    def forward(self, ehr, cxr):
        return F.normalize(self.ehr(ehr), dim=-1), F.normalize(self.cxr(cxr), dim=-1)


def _episode(index: int, *, changed: bool = False) -> pd.DataFrame:
    rows = []
    for hour, heart_rate in ((0.0, 70.0 + index % 10), (24.0, 80.0 + index % 7), (48.0, 85.0)):
        row = {name: np.nan for name in VARIABLES}
        row.update({"Hours": hour, "Heart Rate": 220.0 if changed else heart_rate})
        rows.append(row)
    return pd.DataFrame(rows)


def _synthetic_source(root: Path, count: int = 100) -> tuple[Path, Path, Path]:
    episodes, images = root / "episodes", root / "images"
    episodes.mkdir(parents=True); images.mkdir(parents=True)
    rows = []
    for index in range(count):
        # P1R's verified event builder intentionally normalizes identifiers to
        # integers, so synthetic IDs use a reserved numeric range.
        subject, stay = str(900000 + index), str(990000 + index)
        episode, image = episodes / f"{index}.csv", images / f"{index}.jpg"
        _episode(index).to_csv(episode, index=False)
        Image.fromarray(np.full((8, 8), 32 + index % 128, dtype=np.uint8)).save(image)
        rows.append({
            "subject_id": subject, "stay_id": stay, "split": "train", "label": index % 2,
            "ehr_path": str(episode.resolve()), "cxr_path": str(image.resolve()),
            "cxr_hour": 24.0, "cxr_age": 24.0, "prediction_hour": 48.0,
        })
    source = root / "trcg_manifest.csv"
    pd.DataFrame(rows).to_csv(source, index=False)
    labels = np.asarray([row["label"] for row in rows], dtype=np.int64)
    subjects = np.asarray([row["subject_id"] for row in rows])
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=12046)
    folds = np.full(count, -1, dtype=np.int64)
    for fold, (_, held) in enumerate(splitter.split(np.zeros(count), labels, groups=subjects)):
        folds[held] = fold
    evidence = []
    for fold in (0, 1):
        frame = pd.DataFrame(rows)[["subject_id", "stay_id", "label"]].copy()
        frame["role"] = np.where(folds == fold, "development", "fit")
        path = root / f"fold{fold}.csv"
        frame.to_csv(path, index=False)
        evidence.append(path)
    return source, evidence[0], evidence[1]


def _preflight(root: Path, source: Path, bundle: HistoricalOuterBundle) -> ProductionPreflight:
    marker = root / "p1r_run.json"
    marker.write_text(json.dumps({"pipeline_version": "p1r-v1", "synthetic_only": True}), encoding="utf-8")
    metadata = bundle.metadata
    return ProductionPreflight(
        artifact_root=root,
        source_manifest_path=source,
        p1r_marker_path=marker,
        source_manifest_sha256=file_sha256(source),
        p1r_marker_sha256=file_sha256(marker),
        ordered_source_rows_sha256=metadata["ordered_source_rows_sha256"],
        outer_assignment_sha256=metadata["full_outer_assignment_sha256"],
        per_fold_subject_hashes=dict(metadata["per_fold_subject_hashes"]),
        source_row_count=metadata["source_row_count"],
        subject_count=metadata["subject_count"],
        historical_equivalence=dict(metadata["historical_equivalence"]),
    )


def _features(count: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "ehr_at_48": rng.normal(size=(count, 128)).astype(np.float32),
        "ehr_at_cxr": rng.normal(size=(count, 128)).astype(np.float32),
        "cxr": rng.normal(size=(count, 512)).astype(np.float32),
        "cxr_age": np.linspace(1, 47, count, dtype=np.float32),
        "anchor_valid": np.ones(count, dtype=np.float32),
        "cxr_entropy": np.full(count, 0.5, dtype=np.float32),
        "ehr_quality": np.ones((count, 5), dtype=np.float32),
    }


def _dependencies(model_name: str):
    if model_name == "ehr":
        return {"ehr_model": _TinyEHR()}
    if model_name == "safe_trcg":
        return {
            "ehr_head_state": nn.Linear(128, 1).state_dict(),
            "cxr_head_state": nn.Linear(512, 1).state_dict(),
            "alignment_state": AlignmentProjectors().state_dict(),
        }
    if model_name in {"p4_null_w", "p4_a_w", "p5_null_u"}:
        return {"ehr_head": nn.Linear(128, 1), "alignment": _TinyAlignment(),
                "clinical_dim": 10, "quality_dim": 10}
    return {}


def _contract(model_name: str, fit_hash: str, monitor_hash: str) -> TrainingContract:
    from p5.modeling import loss_mode
    return TrainingContract(
        protocol_version="p5-clean-v4-pretraining-verified-synthetic-test",
        protocol_seal_sha256="1" * 64, ledger_sha256="2" * 64,
        split_fingerprint="3" * 64, source_code_sha256="4" * 64,
        configuration_sha256="5" * 64, upstream_hashes={"synthetic": "6" * 64},
        training_settings={"learning_rate": 1e-4, "weight_decay": 0.0, "batch_size": 2,
                           "accumulation_steps": 2, "epoch_limit": 1, "patience": 1},
        model_name=model_name, seed=42, loss_mode=loss_mode(model_name),
        preprocessing_fit_subject_hash=fit_hash, fit_subject_hash=fit_hash,
        monitor_subject_hash=monitor_hash, historical_validation_accessed=False,
        historical_test_accessed=False, outer_evaluation_accessed=False,
        authorization_status="SYNTHETIC_TEST_ONLY", synthetic_test_only=True,
    )


def run_synthetic_pretraining_verification() -> dict[str, object]:
    """Exercise production contracts on synthetic data without a production gate bypass."""
    GENERATED_ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="pretraining-synthetic-", dir=GENERATED_ROOT) as temporary:
        root = Path(temporary)
        source, p3, p4 = _synthetic_source(root)
        bundle = build_historical_outer_bundle(source, p3, p4)
        bundle = enrich_outer_bundle_for_context(bundle, source)
        authorization = FoldAuthorization(2, "2" * 64, "synthetic-test", "2026-01-01", "synthetic")
        split = make_v2_four_role_split(
            bundle, outer_fold=2, inner_seed=INNER_ROLE_SEED, authorization=authorization,
        )
        role_sets = [set(split.subjects(role)) for role in split.roles]
        assert all(not (left & right) for i, left in enumerate(role_sets) for right in role_sets[i + 1:])
        preflight = _preflight(root, source, bundle)
        first = prepare_production_context(
            split=split, bundle=bundle, preflight=preflight,
            output_root=root / "context-a", protocol_seal_sha256="1" * 64,
            configuration_sha256="5" * 64,
        )
        first_transform = (first.root / "transforms" / "ehr_preprocessor.json").read_bytes()
        for row in split.manifest.loc[split.manifest.role.ne("fit")].itertuples(index=False):
            _episode(0, changed=True).to_csv(row.ehr_path, index=False)
        second = prepare_production_context(
            split=split, bundle=bundle, preflight=preflight,
            output_root=root / "context-b", protocol_seal_sha256="1" * 64,
            configuration_sha256="5" * 64,
        )
        assert first_transform == (second.root / "transforms" / "ehr_preprocessor.json").read_bytes()

        artifact_contract = CompletionContract(
            protocol_seal_sha256="1" * 64, ledger_sha256="2" * 64,
            split_fingerprint=split.fingerprint, configuration_sha256="5" * 64,
            source_manifest_sha256=preflight.source_manifest_sha256,
            ordered_source_rows_sha256=preflight.ordered_source_rows_sha256,
            outer_assignment_sha256=preflight.outer_assignment_sha256,
            outer_fold=2, seed=42, stage="ehr_encoder", role="none",
        )
        encoder = root / "tiny-encoder.pt"
        torch.save({"synthetic_only": True, "state_dict": _TinyEHR().state_dict()}, encoder)
        encoder_marker = root / "tiny-encoder.complete.json"
        write_stage_completion(encoder_marker, payload_paths={"checkpoint": encoder}, contract=artifact_contract)
        verify_stage_completion(
            encoder_marker, payload_paths={"checkpoint": encoder}, expected_contract=artifact_contract,
        )
        representations = root / "fit-representations.npz"
        with np.load(first.cache_paths["fit"], allow_pickle=False) as cache:
            length = len(cache["label"])
            np.savez_compressed(
                representations, stay_id=cache["stay_id"], subject_id=cache["subject_id"],
                label=cache["label"], ehr_at_48=np.zeros((length, 128), np.float32),
                cxr=np.zeros((length, 512), np.float32), cxr_age=cache["cxr_age"],
            )
        representation_contract = CompletionContract(
            **{**artifact_contract.__dict__, "stage": "representations", "role": "fit"}
        )
        representation_marker = root / "fit-representations.complete.json"
        write_stage_completion(
            representation_marker, payload_paths={"cache": representations},
            contract=representation_contract,
        )
        verify_stage_completion(
            representation_marker, payload_paths={"cache": representations},
            expected_contract=representation_contract,
        )

        labels = np.asarray([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64)
        fit_hash, monitor_hash = "7" * 64, "8" * 64
        completed = {}
        for model_name in MODELS:
            torch.manual_seed(42)
            model = build_primary_model(model_name, seed=42, dependencies=_dependencies(model_name))
            contract = _contract(model_name, fit_hash, monitor_hash)
            fit = RoleTensorDataset(
                _features(len(labels), 10), labels, role="fit", subject_hash=fit_hash,
                preprocessing_fit_subject_hash=fit_hash, synthetic_only=True,
            )
            monitor = RoleTensorDataset(
                _features(len(labels), 11), labels, role="monitor", subject_hash=monitor_hash,
                preprocessing_fit_subject_hash=fit_hash, synthetic_only=True,
            )
            result = run_fit_monitor_training(
                model_name, model, DataLoader(fit, batch_size=2, shuffle=False),
                DataLoader(monitor, batch_size=2, shuffle=False), contract=contract,
                run_root=root / "models" / model_name, device=torch.device("cpu"),
                learning_rate=1e-4, weight_decay=0.0, accumulation_steps=2,
                epoch_limit=1, patience=1, resume=False,
            )
            completed[model_name] = result
        resume = run_fit_monitor_training(
            "p5_null_u", build_primary_model("p5_null_u", seed=42, dependencies=_dependencies("p5_null_u")),
            DataLoader(RoleTensorDataset(_features(8, 10), labels, role="fit", subject_hash=fit_hash,
                                         preprocessing_fit_subject_hash=fit_hash, synthetic_only=True), batch_size=2),
            DataLoader(RoleTensorDataset(_features(8, 11), labels, role="monitor", subject_hash=monitor_hash,
                                         preprocessing_fit_subject_hash=fit_hash, synthetic_only=True), batch_size=2),
            contract=_contract("p5_null_u", fit_hash, monitor_hash),
            run_root=root / "models" / "p5_null_u", device=torch.device("cpu"),
            learning_rate=1e-4, weight_decay=0.0, accumulation_steps=2,
            epoch_limit=1, patience=1, resume=True,
        )

        output = {"logits": torch.zeros(2)}
        batch = {"ehr_at_48": torch.zeros((2, 128)), "ehr_at_cxr": torch.zeros((2, 128)),
                 "cxr_age": torch.zeros(2), "anchor_valid": torch.ones(2)}
        weighted = loss_sum_for_primary(
            "p4_null_w", output, batch, torch.tensor([0.0, 1.0]), fit_pos_weight=torch.tensor(3.0),
        )
        unweighted = loss_sum_for_primary(
            "p5_null_u", output, batch, torch.tensor([0.0, 1.0]), fit_pos_weight=torch.tensor(3.0),
        )
        assert float(weighted) != float(unweighted)

        cal_logits = np.asarray([-3.0, -1.0, 1.0, 3.0])
        cal_labels = np.asarray([0, 0, 1, 1])
        cal_subjects = np.asarray([f"syn-cal-{i}" for i in range(4)])
        cal_stays = np.asarray([f"syn-cal-stay-{i}" for i in range(4)])
        calibrator = fit_positive_slope_platt(
            cal_logits, cal_labels, cal_subjects, cal_stays, roles=["calibration"] * 4,
            expected_calibration_subject_hash=ordered_string_hash(cal_subjects),
            forbidden_subject_ids=["syn-fit", "syn-monitor", "syn-outer"],
            raw_checkpoint_sha256=file_sha256(root / "models" / "p5_null_u" / "best.pt"),
            role_manifest_sha256=canonical_hash({"role": "calibration", "synthetic": True}),
            split_fingerprint=split.fingerprint, configuration_sha256="5" * 64,
            code_sha256="4" * 64,
        )
        prediction = root / "outer.npz"; prediction_marker = root / "outer.complete.json"
        prediction_contract = CompletionContract(
            **{**artifact_contract.__dict__, "stage": "outer_predictions",
               "role": "outer_evaluation", "model": "p5_null_u"}
        )
        write_prediction_artifact(
            prediction, prediction_marker,
            arrays={"stay_id": cal_stays, "subject_id": cal_subjects, "label": cal_labels,
                    "raw_probability": 1.0 / (1.0 + np.exp(-cal_logits)),
                    "calibrated_probability": calibrator.predict_proba(cal_logits)},
            contract=prediction_contract,
            raw_checkpoint_sha256=file_sha256(root / "models" / "p5_null_u" / "best.pt"),
            calibrator_sha256="9" * 64,
        )
        loaded = load_prediction_artifact(
            prediction, prediction_marker, expected_contract=prediction_contract,
        )
        assert len(loaded.labels) == 4

        plan = EvaluationPlan.create_for_test(
            folds=(2,), seeds=(42,), models=MODELS,
            split_hashes={2: split.fingerprint}, configuration_sha256="5" * 64,
            protocol_seal_sha256="1" * 64, bootstrap_replicates=10,
            bootstrap_seed=4242, output_root=root / "embargoed-evaluation",
        )
        runs = [PredictionRun.create(
            fold=2, seed=42, model=model, stays=cal_stays, subjects=cal_subjects,
            labels=cal_labels, raw_probabilities=np.asarray([0.1, 0.2, 0.8, 0.9]),
            calibrated_probabilities=np.asarray([0.1, 0.2, 0.8, 0.9]),
            split_fingerprint=split.fingerprint, configuration_sha256="5" * 64,
            protocol_seal_sha256="1" * 64, raw_checkpoint_sha256="8" * 64,
            calibrator_sha256="9" * 64,
        ) for model in MODELS[:-1]]
        try:
            sealed_evaluate_once(plan, runs)
        except ValueError as error:
            assert "declared runs" in str(error)
        else:
            raise AssertionError("partial synthetic schedule unexpectedly released evaluation")
        assert not plan.output_root.exists()

        return {
            "status": "complete", "device": "cpu", "synthetic_only": True,
            "production_authorization_granted": False,
            "four_roles_verified": True, "fit_only_preprocessing_verified": True,
            "encoder_representation_workflow_verified": True,
            "six_model_adapters_verified": set(completed) == set(MODELS),
            "weighted_unweighted_loss_isolated": True,
            "monitor_only_selection_verified": all(item["status"] == "complete" for item in completed.values()),
            "calibration_only_verified": calibrator.optimization["converged"],
            "completion_resume_verified": resume["status"] == "complete",
            "production_prediction_loading_verified": True,
            "complete_schedule_embargo_verified": True,
            "patient_identifiers_returned": False,
        }
