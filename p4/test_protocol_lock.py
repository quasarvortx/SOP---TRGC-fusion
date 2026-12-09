from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from p4.protocol_lock import (
    PENDING,
    approve_protocol_manifest,
    build_draft_protocol_manifest,
    initial_trainable_state_sha256,
    validate_protocol_manifest,
)
from p4.reliability_models import FACTORIAL_VARIANTS, ReliabilityFusion


class DummyAlignment(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.ehr = nn.Linear(128, 128)
        self.cxr = nn.Linear(512, 128)

    def forward(self, ehr, cxr):
        return self.ehr(ehr), self.cxr(cxr)


def training() -> dict[str, object]:
    return {
        "learning_rate": 3e-5,
        "batch_size": 128,
        "accumulation_steps": 1,
        "epoch_limit": 30,
        "patience": 6,
        "weight_decay": 1e-4,
        "dropout": 0.2,
        "hidden_dim": 128,
    }


def draft() -> dict[str, object]:
    return build_draft_protocol_manifest(
        p4_protocol_version="synthetic-v2",
        clinical_feature_version="synthetic-clinical-v1",
        clinical_variable_names=("heart_rate", "temperature"),
        quality_feature_version="synthetic-quality-v1",
        selected_outer_folds=(1, 2),
        selected_seeds=(42, 84),
        split_fingerprint="split-hash",
        context_transform_hash="context-hash",
        resolved_config_hash="config-hash",
        source_hashes={"manifest": "source-hash"},
        upstream_hashes={"ehr": "ehr-hash", "cxr": "cxr-hash", "alignment": "align-hash"},
        initialization_seed=42,
        initial_state_sha256="initial-hash",
        training=training(),
        stage_c_code_sha256="code-hash",
    )


def approved() -> dict[str, object]:
    return approve_protocol_manifest(
        draft(), approved_by="synthetic-test", approval_reference="synthetic-approval",
        approved_at="2026-11-05T00:00:00Z",
    )


def runtime() -> dict[str, object]:
    return {
        "p4_protocol_version": "synthetic-v2",
        "clinical_feature_version": "synthetic-clinical-v1",
        "clinical_variable_names": ["heart_rate", "temperature"],
        "quality_feature_version": "synthetic-quality-v1",
        "outer_fold": 1,
        "seed": 42,
        "split_fingerprint": "split-hash",
        "context_transform_hash": "context-hash",
        "resolved_config_hash": "config-hash",
        "source_hashes": {"manifest": "source-hash"},
        "upstream_hashes": {"ehr": "ehr-hash", "cxr": "cxr-hash", "alignment": "align-hash"},
        "initialization_seed": 42,
        "initial_state_sha256": "initial-hash",
        "training": training(),
        "stage_c_code_sha256": "code-hash",
    }


class ProtocolLockTests(unittest.TestCase):
    def test_pending_manifest_is_hash_valid_but_training_rejects_it(self):
        manifest = draft()
        self.assertEqual(manifest["approval"]["status"], PENDING)
        with self.assertRaisesRegex(ValueError, "PENDING|approved"):
            validate_protocol_manifest(manifest, runtime())

    def test_manifest_hash_tamper_is_rejected(self):
        manifest = approved()
        manifest["training"]["learning_rate"] = 9e-4
        with self.assertRaisesRegex(ValueError, "hash"):
            validate_protocol_manifest(manifest, runtime())

    def test_runtime_seed_and_hyperparameter_mismatch_are_rejected(self):
        manifest = approved()
        validate_protocol_manifest(manifest, runtime())
        changed_seed = copy.deepcopy(runtime())
        changed_seed["seed"] = 84
        with self.assertRaisesRegex(ValueError, "initialization|seed"):
            validate_protocol_manifest(manifest, changed_seed)
        changed_lr = copy.deepcopy(runtime())
        changed_lr["training"]["learning_rate"] = 9e-4
        with self.assertRaisesRegex(ValueError, "training"):
            validate_protocol_manifest(manifest, changed_lr)

    def test_all_variants_have_matching_initial_trainable_hash(self):
        hashes = set()
        for variant in FACTORIAL_VARIANTS:
            torch.manual_seed(42)
            model = ReliabilityFusion(nn.Linear(128, 1), DummyAlignment(), variant=variant)
            hashes.add(initial_trainable_state_sha256(model))
        self.assertEqual(len(hashes), 1)

    def test_resume_checkpoint_requires_same_protocol_fingerprint(self):
        from p4.v2_artifacts import (
            StagePaths,
            restore_resume_checkpoint,
            save_resume_checkpoint,
        )
        from p4.v2_protocol import checkpoint_provenance
        from p4.test_stage_b2 import make_protocol

        protocol = make_protocol()
        provenance = checkpoint_provenance(
            protocol,
            component="p4_factorial_null",
            fitted_subject_ids=protocol.subjects("fit"),
            label_trained_subject_ids=protocol.subjects("fit"),
            selection_subject_ids=protocol.subjects("monitor"),
            initialization={
                "kind": "p3_clean_v2_alignment",
                "uses_development_labels": False,
                "patient_overlap": "none",
            },
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = StagePaths(
                root=root, last=root / "last.pt", last_sidecar=root / "last.provenance.json",
                best=root / "best.pt", complete=root / "complete.json",
                history=root / "history.json", warnings=root / "warnings.log",
            )
            source = nn.Linear(2, 1)
            optimizer = torch.optim.AdamW(source.parameters())
            settings = {"protocol_lock_sha256": approved()["manifest_sha256"]}
            state = {"epoch_next": 2, "best_epoch": 1, "history": []}
            save_resume_checkpoint(
                paths, model=source, optimizer=optimizer, scaler=None,
                settings=settings, provenance=provenance, training_state=state,
                include_cuda=False,
            )
            restored_model = nn.Linear(2, 1)
            restored_optimizer = torch.optim.AdamW(restored_model.parameters())
            restored = restore_resume_checkpoint(
                paths, model=restored_model, optimizer=restored_optimizer, scaler=None,
                expected_settings=settings, expected_provenance=provenance,
                protocol=protocol, component="p4_factorial_null", supervised=True,
                device=torch.device("cpu"),
            )
            self.assertEqual(restored["epoch_next"], 2)
            incompatible = {"protocol_lock_sha256": "different-lock"}
            with self.assertRaisesRegex(ValueError, "settings|provenance"):
                restore_resume_checkpoint(
                    paths, model=restored_model, optimizer=restored_optimizer, scaler=None,
                    expected_settings=incompatible, expected_provenance=provenance,
                    protocol=protocol, component="p4_factorial_null", supervised=True,
                    device=torch.device("cpu"),
                )


if __name__ == "__main__":
    unittest.main()
