"""Small CPU-only end-to-end verification for P5 Phase 2A interfaces."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from p5.calibration import fit_or_resume_calibrator, fit_positive_slope_platt
from p5.evaluation import EvaluationPlan, PredictionRun, sealed_evaluate_once
from p5.hashing import canonical_hash, file_sha256, ordered_string_hash
from p5.splitting import GENERATED_ROOT
from p5.training import RoleTensorDataset, TrainingContract, run_fit_monitor_training


class _SyntheticLogitModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(1, 1)

    def forward(self, batch):
        return {"logits": self.linear(batch["x"]).reshape(-1)}


def _logits(model: nn.Module, values: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.inference_mode():
        return model({"x": torch.as_tensor(values, dtype=torch.float32)})["logits"].numpy()


def run_synthetic_phase2a_dry_run() -> dict[str, object]:
    """Exercise fit, monitor selection, calibration, and sealed evaluation."""
    GENERATED_ROOT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    fit_hash, monitor_hash = "7" * 64, "8" * 64
    settings = {
        "learning_rate": 0.03, "weight_decay": 0.0, "batch_size": 2,
        "accumulation_steps": 2, "epoch_limit": 2, "patience": 2,
    }
    contract = TrainingContract(
        protocol_version="p5-clean-v1-phase2a-synthetic-test",
        protocol_seal_sha256="1" * 64, ledger_sha256="2" * 64,
        split_fingerprint="3" * 64, source_code_sha256="4" * 64,
        configuration_sha256="5" * 64,
        upstream_hashes={"synthetic_representations": "6" * 64},
        training_settings=settings, model_name="p5_null_u", seed=42,
        loss_mode="unweighted_bce", preprocessing_fit_subject_hash=fit_hash,
        fit_subject_hash=fit_hash, monitor_subject_hash=monitor_hash,
        historical_validation_accessed=False, historical_test_accessed=False,
        outer_evaluation_accessed=False,
        authorization_status="SYNTHETIC_TEST_ONLY", synthetic_test_only=True,
    )
    fit = RoleTensorDataset(
        {"x": [[-2.0], [-1.0], [1.0], [2.0]]}, [0, 0, 1, 1],
        role="fit", subject_hash=fit_hash, preprocessing_fit_subject_hash=fit_hash,
        synthetic_only=True,
    )
    monitor = RoleTensorDataset(
        {"x": [[-1.8], [-0.8], [0.8], [1.8]]}, [0, 0, 1, 1],
        role="monitor", subject_hash=monitor_hash,
        preprocessing_fit_subject_hash=fit_hash,
        synthetic_only=True,
    )
    model = _SyntheticLogitModel()
    with TemporaryDirectory(dir=GENERATED_ROOT) as temporary:
        root = Path(temporary)
        training = run_fit_monitor_training(
            "p5_null_u", model,
            DataLoader(fit, batch_size=2, shuffle=False),
            DataLoader(monitor, batch_size=2, shuffle=False),
            contract=contract, run_root=root / "training", device=torch.device("cpu"),
            learning_rate=0.03, weight_decay=0.0, accumulation_steps=2,
            epoch_limit=2, patience=2, resume=False,
        )
        best_path = root / "training" / "best.pt"
        best = torch.load(best_path, map_location="cpu", weights_only=False)
        model.load_state_dict(best["model"], strict=True)

        calibration_x = np.asarray([[-2.2], [-0.6], [0.6], [2.2]])
        calibration_y = np.asarray([0, 0, 1, 1])
        calibration_subjects = np.asarray([f"synthetic-cal-s{i}" for i in range(4)])
        calibration_stays = np.asarray([f"synthetic-cal-v{i}" for i in range(4)])
        calibration_logits = _logits(model, calibration_x)
        calibrator = fit_positive_slope_platt(
            calibration_logits, calibration_y, calibration_subjects, calibration_stays,
            roles=["calibration"] * 4,
            expected_calibration_subject_hash=ordered_string_hash(calibration_subjects),
            forbidden_subject_ids=["synthetic-fit", "synthetic-monitor", "synthetic-eval"],
            raw_checkpoint_sha256=file_sha256(best_path),
            role_manifest_sha256=canonical_hash({"role": "calibration", "synthetic": True}),
            split_fingerprint=contract.split_fingerprint,
            configuration_sha256=contract.configuration_sha256,
            code_sha256=contract.source_code_sha256,
        )
        calibrator_path = root / "calibrator.json"
        fit_or_resume_calibrator(calibrator_path, calibrator=calibrator, resume=False)

        evaluation_x = np.asarray([[-2.5], [-0.4], [0.4], [2.5]])
        evaluation_y = np.asarray([0, 0, 1, 1])
        stays = np.asarray([f"synthetic-eval-v{i}" for i in range(4)])
        subjects = np.asarray([f"synthetic-eval-s{i}" for i in range(4)])
        raw_logits = _logits(model, evaluation_x)
        raw = 1.0 / (1.0 + np.exp(-raw_logits))
        calibrated = calibrator.predict_proba(raw_logits)
        baseline = np.asarray([0.25, 0.40, 0.60, 0.75])
        plan = EvaluationPlan.create_for_test(
            folds=(2,), seeds=(42,), models=("ehr", "p5_null_u"),
            split_hashes={2: contract.split_fingerprint},
            configuration_sha256=contract.configuration_sha256,
            protocol_seal_sha256=contract.protocol_seal_sha256,
            bootstrap_replicates=20, bootstrap_seed=4242,
            output_root=root / "sealed_evaluation",
        )
        common = {
            "fold": 2, "seed": 42, "stays": stays, "subjects": subjects,
            "labels": evaluation_y, "split_fingerprint": contract.split_fingerprint,
            "configuration_sha256": contract.configuration_sha256,
            "protocol_seal_sha256": contract.protocol_seal_sha256,
            "raw_checkpoint_sha256": file_sha256(best_path),
            "calibrator_sha256": file_sha256(calibrator_path),
        }
        runs = [
            PredictionRun.create(
                model="ehr", raw_probabilities=baseline,
                calibrated_probabilities=baseline, **common,
            ),
            PredictionRun.create(
                model="p5_null_u", raw_probabilities=raw,
                calibrated_probabilities=calibrated, **common,
            ),
        ]
        evaluation = sealed_evaluate_once(plan, runs)
        return {
            "status": "complete",
            "device": "cpu",
            "synthetic_only": True,
            "training_status": training["status"],
            "calibration_converged": calibrator.optimization["converged"],
            "evaluation_status": evaluation["status"],
            "models": list(plan.models),
            "patient_identifiers_returned": False,
        }

