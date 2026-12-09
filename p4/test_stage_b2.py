import copy
import json
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from p4.test_v2_protocol import synthetic_manifest


def make_protocol():
    from p4.v2_protocol import make_v2_split

    return make_v2_split(
        synthetic_manifest(), seed=42, split_seed=12046,
        outer_folds=5, outer_fold=1, monitor_folds=4, monitor_fold=0,
    )


def make_context(root: Path, allowed: Path):
    return SimpleNamespace(
        root=root,
        allowed_root=allowed,
        protocol=make_protocol(),
        transform_hash="c" * 64,
        metadata={"resolved_config_hash": "d" * 64},
    )


def valid_provenance(protocol, component="ehr_encoder", *, supervised=True):
    from p4.v2_protocol import checkpoint_provenance

    return checkpoint_provenance(
        protocol,
        component=component,
        fitted_subject_ids=protocol.subjects("fit"),
        label_trained_subject_ids=protocol.subjects("fit") if supervised else [],
        selection_subject_ids=protocol.subjects("monitor"),
        initialization={"kind": "random", "uses_development_labels": False,
                        "patient_overlap": "none"},
    )


class FakeScaler:
    def __init__(self, value=0):
        self.value = value

    def state_dict(self):
        return {"value": self.value}

    def load_state_dict(self, state):
        self.value = state["value"]


class V2ArtifactTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir="p4")
        self.allowed = Path(self.temporary.name)
        self.root = self.allowed / "generated" / "run"
        self.root.mkdir(parents=True)
        self.context = make_context(self.root, self.allowed)

    def tearDown(self):
        self.temporary.cleanup()

    def test_resume_restores_model_optimizer_scaler_early_stop_and_rng(self):
        from p4.v2_artifacts import restore_resume_checkpoint, save_resume_checkpoint, stage_paths

        random.seed(11); np.random.seed(11); torch.manual_seed(11)
        model = nn.Linear(2, 1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        scaler = FakeScaler(17)
        settings = {"seed": 42, "epochs": 5, "device": "cpu"}
        provenance = valid_provenance(self.context.protocol)
        paths = stage_paths(self.context, "ehr_encoder")
        training_state = {
            "epoch_next": 3, "bad_epochs": 2, "best_monitor_auprc": 0.4,
            "best_monitor_auroc": 0.7, "best_epoch": 2,
            "history": [{"epoch": 1}],
        }
        saved_weight = model.weight.detach().clone()
        save_resume_checkpoint(
            paths, model=model, optimizer=optimizer, scaler=scaler,
            settings=settings, provenance=provenance, training_state=training_state,
            include_cuda=False,
        )
        expected_python = random.random()
        expected_numpy = float(np.random.random())
        expected_torch = float(torch.rand(()))
        with torch.no_grad():
            model.weight.add_(10)
        scaler.value = -1
        random.seed(99); np.random.seed(99); torch.manual_seed(99)
        restored = restore_resume_checkpoint(
            paths, model=model, optimizer=optimizer, scaler=scaler,
            expected_settings=settings, expected_provenance=provenance,
            protocol=self.context.protocol, component="ehr_encoder", supervised=True,
            device=torch.device("cpu"),
        )
        torch.testing.assert_close(model.weight, saved_weight)
        self.assertEqual(scaler.value, 17)
        self.assertEqual(restored, training_state)
        self.assertEqual(random.random(), expected_python)
        self.assertEqual(float(np.random.random()), expected_numpy)
        self.assertEqual(float(torch.rand(())), expected_torch)

    def test_bad_provenance_and_hash_are_rejected_before_state_mutation(self):
        from p4.v2_artifacts import restore_resume_checkpoint, save_resume_checkpoint, stage_paths

        source = nn.Linear(2, 1)
        target = nn.Linear(2, 1)
        original = target.weight.detach().clone()
        optimizer = torch.optim.SGD(target.parameters(), lr=0.1)
        settings = {"seed": 42}
        provenance = valid_provenance(self.context.protocol)
        paths = stage_paths(self.context, "ehr_encoder")
        save_resume_checkpoint(
            paths, model=source, optimizer=torch.optim.SGD(source.parameters(), lr=0.1),
            scaler=None, settings=settings, provenance=provenance,
            training_state={"epoch_next": 2}, include_cuda=False,
        )
        bad = copy.deepcopy(provenance)
        bad["protocol_version"] = "p3-clean-v1"
        with self.assertRaisesRegex(ValueError, "V1|protocol"):
            restore_resume_checkpoint(
                paths, model=target, optimizer=optimizer, scaler=None,
                expected_settings=settings, expected_provenance=bad,
                protocol=self.context.protocol, component="ehr_encoder", supervised=True,
                device=torch.device("cpu"),
            )
        torch.testing.assert_close(target.weight, original)

        paths.last.write_bytes(paths.last.read_bytes() + b"tamper")
        with self.assertRaisesRegex(ValueError, "hash"):
            restore_resume_checkpoint(
                paths, model=target, optimizer=optimizer, scaler=None,
                expected_settings=settings, expected_provenance=provenance,
                protocol=self.context.protocol, component="ehr_encoder", supervised=True,
                device=torch.device("cpu"),
            )
        torch.testing.assert_close(target.weight, original)

    def test_completed_checkpoint_requires_marker_hash_and_v2_provenance(self):
        from p4.v2_artifacts import (
            load_completed_checkpoint,
            save_best_checkpoint,
            stage_paths,
            write_stage_completion,
        )

        source = nn.Linear(2, 1)
        target = nn.Linear(2, 1)
        original = target.weight.detach().clone()
        settings = {"seed": 42, "component": "ehr_encoder"}
        provenance = valid_provenance(self.context.protocol)
        paths = stage_paths(self.context, "ehr_encoder")
        save_best_checkpoint(
            paths, model=source, epoch=2, monitor={"auprc": 0.5},
            settings=settings, provenance=provenance,
        )
        with self.assertRaisesRegex(FileNotFoundError, "complete"):
            load_completed_checkpoint(
                self.context, component="ehr_encoder", model=target, supervised=True,
            )
        torch.testing.assert_close(target.weight, original)
        write_stage_completion(
            paths, context=self.context, best_epoch=2, settings=settings,
            provenance=provenance,
        )
        loaded = load_completed_checkpoint(
            self.context, component="ehr_encoder", model=target, supervised=True,
        )
        torch.testing.assert_close(target.weight, source.weight)
        self.assertEqual(loaded["epoch"], 2)

        marker = json.loads(paths.complete.read_text("utf-8"))
        marker["best_checkpoint_sha256"] = "0" * 64
        paths.complete.write_text(json.dumps(marker), encoding="utf-8")
        with torch.no_grad():
            target.weight.zero_()
        unchanged = target.weight.detach().clone()
        with self.assertRaisesRegex(ValueError, "hash"):
            load_completed_checkpoint(
                self.context, component="ehr_encoder", model=target, supervised=True,
            )
        torch.testing.assert_close(target.weight, unchanged)

    def test_complete_stage_is_immutable_and_warning_log_is_persistent(self):
        from p4.v2_artifacts import (
            append_determinism_warnings,
            guard_resumable_stage,
            stage_paths,
        )

        paths = stage_paths(self.context, "ehr_encoder")
        with self.assertRaises(FileNotFoundError):
            guard_resumable_stage(paths, resume=True)
        paths.last.parent.mkdir(parents=True)
        paths.last.touch()
        with self.assertRaises(FileExistsError):
            guard_resumable_stage(paths, resume=False)
        paths.last_sidecar.touch()
        guard_resumable_stage(paths, resume=True)
        paths.complete.write_text("{}", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            guard_resumable_stage(paths, resume=True)
        append_determinism_warnings(paths, ["operation has no deterministic implementation"])
        text = paths.warnings.read_text("utf-8")
        self.assertIn("not bitwise-exact", text)
        self.assertIn("no deterministic implementation", text)


class V2EncoderTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir="p4")
        self.allowed = Path(self.temporary.name)
        self.root = self.allowed / "generated" / "run"
        self.root.mkdir(parents=True)
        self.context = make_context(self.root, self.allowed)

    def tearDown(self):
        self.temporary.cleanup()

    def test_model_construction_is_seeded_before_random_initialization(self):
        from p4.v2_pipeline import construct_seeded_model

        first = construct_seeded_model(
            seed=42, device=torch.device("cpu"), factory=lambda: nn.Linear(3, 2),
        )
        torch.rand(17)
        second = construct_seeded_model(
            seed=42, device=torch.device("cpu"), factory=lambda: nn.Linear(3, 2),
        )
        for name, value in first.state_dict().items():
            torch.testing.assert_close(value, second.state_dict()[name], rtol=0, atol=0)

    def test_accumulation_handles_partial_group_and_nonnegative_bce(self):
        from p4.v2_pipeline import accumulated_binary_epoch

        torch.manual_seed(4)
        x = torch.randn(5, 2)
        y = torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0])
        loader = DataLoader(TensorDataset(x, y), batch_size=1, shuffle=False)
        model = nn.Linear(2, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        steps = 0
        original_step = optimizer.step

        def counted_step(*args, **kwargs):
            nonlocal steps
            steps += 1
            return original_step(*args, **kwargs)

        optimizer.step = counted_step
        loss = accumulated_binary_epoch(
            model, loader, optimizer, device=torch.device("cpu"),
            pos_weight=torch.tensor(1.0), accumulation_steps=2,
            forward=lambda batch: model(batch[0]).reshape(-1), scaler=None,
            freeze_batchnorm=False,
        )
        self.assertEqual(steps, 3)
        self.assertTrue(np.isfinite(loss))
        self.assertGreaterEqual(loss, 0.0)

    def test_batchnorm_stats_stay_frozen_after_training_mode_reset_with_affine_gradients(self):
        from p4.v2_pipeline import accumulated_binary_epoch, set_training_mode

        model = nn.Sequential(
            nn.Conv2d(1, 2, 1), nn.BatchNorm2d(2), nn.Flatten(), nn.Linear(8, 1),
        )
        batchnorm = model[1]
        original_mean = batchnorm.running_mean.detach().clone()
        original_weight = batchnorm.weight.detach().clone()
        model.train()
        self.assertTrue(batchnorm.training)
        set_training_mode(model, freeze_batchnorm=True)
        self.assertFalse(batchnorm.training)
        self.assertTrue(batchnorm.weight.requires_grad)
        x = torch.randn(3, 1, 2, 2)
        y = torch.tensor([0.0, 1.0, 0.0])
        loader = DataLoader(TensorDataset(x, y), batch_size=1, shuffle=False)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
        accumulated_binary_epoch(
            model, loader, optimizer, device=torch.device("cpu"),
            pos_weight=torch.tensor(1.0), accumulation_steps=2,
            forward=lambda batch: model(batch[0]).reshape(-1), scaler=None,
            freeze_batchnorm=True,
        )
        self.assertFalse(batchnorm.training)
        torch.testing.assert_close(batchnorm.running_mean, original_mean)
        self.assertFalse(torch.equal(batchnorm.weight.detach(), original_weight))

    def test_encoder_provenance_is_fit_trained_monitor_selected_and_initialization_guarded(self):
        from p4.v2_pipeline import build_encoder_provenance
        from p4.v2_protocol import IMAGENET_RESNET34_URL

        random_init = {"kind": "random", "uses_development_labels": False,
                       "patient_overlap": "none"}
        provenance = build_encoder_provenance(
            self.context, component="ehr_encoder", initialization=random_init,
        )
        self.assertEqual(set(provenance["label_trained_subject_ids"]),
                         set(self.context.protocol.subjects("fit")))
        self.assertEqual(set(provenance["selection_subject_ids"]),
                         set(self.context.protocol.subjects("monitor")))
        self.assertFalse(set(provenance["fitted_subject_ids"]) &
                         set(self.context.protocol.subjects("development")))
        with self.assertRaisesRegex(ValueError, "random"):
            build_encoder_provenance(
                self.context, component="ehr_encoder",
                initialization={"kind": "p3-clean-v1", "uses_development_labels": False,
                                "patient_overlap": "none"},
            )
        imagenet = {
            "kind": "imagenet_resnet34", "uses_development_labels": False,
            "patient_overlap": "none", "source_sha256": "b627a593" + "0" * 56,
            "source_url": IMAGENET_RESNET34_URL,
        }
        cxr = build_encoder_provenance(
            self.context, component="cxr_encoder", initialization=imagenet,
        )
        self.assertEqual(cxr["initialization"]["kind"], "imagenet_resnet34")

    def test_tiny_cpu_encoder_stage_writes_monitor_selected_complete_artifacts(self):
        from p4.v2_artifacts import load_completed_checkpoint, stage_paths
        from p4.v2_pipeline import run_supervised_encoder_training

        torch.manual_seed(7)
        fit = TensorDataset(
            torch.randn(8, 3), torch.tensor([0., 1., 0., 1., 0., 1., 0., 1.]),
        )
        monitor = TensorDataset(
            torch.randn(4, 3), torch.tensor([0., 1., 0., 1.]),
        )
        model = nn.Linear(3, 1)
        result = run_supervised_encoder_training(
            self.context, component="ehr_encoder", model=model,
            fit_loader=DataLoader(fit, batch_size=2, shuffle=False),
            monitor_loader=DataLoader(monitor, batch_size=2, shuffle=False),
            fit_labels=np.asarray([0, 1, 0, 1, 0, 1, 0, 1]),
            initialization={"kind": "random", "uses_development_labels": False,
                            "patient_overlap": "none"},
            forward=lambda batch, active_model, device: active_model(batch[0].to(device)).reshape(-1),
            device=torch.device("cpu"), seed=42, epochs=2, patience=2,
            accumulation_steps=2, learning_rate=0.01, resume=False,
            use_amp=False, freeze_batchnorm=False,
        )
        self.assertIn(result["best_epoch"], {1, 2})
        paths = stage_paths(self.context, "ehr_encoder")
        self.assertTrue(paths.complete.is_file())
        history = json.loads(paths.history.read_text("utf-8"))["history"]
        self.assertTrue(all("monitor_auprc" in row for row in history))
        self.assertTrue(all("development" not in key for row in history for key in row))
        target = nn.Linear(3, 1)
        loaded = load_completed_checkpoint(
            self.context, component="ehr_encoder", model=target, supervised=True,
        )
        self.assertEqual(loaded["settings"]["resolved_config_hash"], "d" * 64)
        self.assertIn("environment", loaded["settings"])
        provenance = loaded["provenance"]
        self.assertEqual(set(provenance["label_trained_subject_ids"]),
                         set(self.context.protocol.subjects("fit")))
        self.assertEqual(set(provenance["selection_subject_ids"]),
                         set(self.context.protocol.subjects("monitor")))


class FakeEHREncoder(nn.Module):
    def forward(self, batch, return_sequence=False):
        sequence = torch.zeros(len(batch["lengths"]), batch["times"].shape[1], 128)
        sequence[..., 0] = batch["times"]
        final = sequence[torch.arange(len(batch["lengths"])), batch["lengths"] - 1]
        return (final, sequence) if return_sequence else final


class FakeEHRMortality(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = FakeEHREncoder()
        self.head = nn.Linear(128, 1)


class FakeCXRBackbone(nn.Module):
    def forward(self, images):
        output = torch.zeros(len(images), 512, device=images.device)
        output[:, :images.shape[1]] = images
        return output


class FakeCXRMortality(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = FakeCXRBackbone()
        self.head = nn.Linear(512, 1)


def representation_arrays_for_context(context, role="fit"):
    frame = context.protocol.manifest.loc[context.protocol.manifest.role.eq(role)].reset_index(drop=True)
    n = len(frame)
    arrays = {
        "stay_id": frame.stay_id.astype(str).to_numpy(dtype=str),
        "subject_id": frame.subject_id.astype(str).to_numpy(dtype=str),
        "label": frame.label.to_numpy(dtype=np.int64),
        "ehr_at_48": np.zeros((n, 128), np.float32),
        "ehr_at_cxr": np.zeros((n, 128), np.float32),
        "cxr": np.zeros((n, 512), np.float32),
        "cxr_hour": frame.cxr_hour.to_numpy(np.float32),
        "cxr_age": frame.cxr_age.to_numpy(np.float32),
        "anchor_valid": np.ones(n, np.float32),
        "ehr_quality": np.zeros((n, 5), np.float32),
        "cxr_prediction_entropy": np.full(n, 0.5, np.float32),
        "clinical_pair_mask": np.zeros((n, 10), np.float32),
        "clinical_pre_values": np.zeros((n, 10), np.float32),
        "clinical_post_values": np.zeros((n, 10), np.float32),
        "clinical_pre_available": np.zeros((n, 10), np.float32),
        "clinical_post_available": np.zeros((n, 10), np.float32),
        "clinical_signed_raw": np.zeros((n, 10), np.float32),
        "clinical_signed_standardized": np.zeros((n, 10), np.float32),
        "clinical_absolute_standardized": np.zeros((n, 10), np.float32),
        "clinical_change_magnitude": np.zeros(n, np.float32),
        "clinical_change_coverage": np.zeros(n, np.float32),
        "clinical_post_observation_count": np.zeros(n, np.float32),
        "clinical_post_variable_count": np.zeros(n, np.float32),
        "clinical_change_available": np.zeros(n, np.float32),
        "quality_proxy_raw": np.zeros((n, 10), np.float32),
        "quality_proxy_normalized": np.zeros((n, 10), np.float32),
        "quality_proxy_available": np.ones((n, 10), np.float32),
        "quality_proxy_low_reliability": np.zeros(n, np.float32),
        "quality_proxy_any_available": np.ones(n, np.float32),
    }
    return arrays


class V2RepresentationTests(unittest.TestCase):
    def setUp(self):
        from p4.context_pipeline import CONTEXT_FEATURE_VERSIONS

        self.temporary = tempfile.TemporaryDirectory(dir="p4")
        self.allowed = Path(self.temporary.name)
        self.root = self.allowed / "generated" / "run"
        self.root.mkdir(parents=True)
        self.context = make_context(self.root, self.allowed)
        self.context.feature_versions = dict(CONTEXT_FEATURE_VERSIONS)
        self.context.cache_paths = {}
        for role in ("fit", "monitor", "development"):
            path = self.root / "context" / f"{role}_context.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(f"synthetic-{role}".encode())
            self.context.cache_paths[role] = path
        self._complete_encoder("ehr_encoder")
        self._complete_encoder("cxr_encoder")

    def tearDown(self):
        self.temporary.cleanup()

    def _complete_encoder(self, component):
        from p4.v2_artifacts import save_best_checkpoint, stage_paths, write_stage_completion

        model = nn.Linear(2, 1)
        paths = stage_paths(self.context, component)
        provenance = valid_provenance(self.context.protocol, component)
        settings = {"component": component, "seed": 42}
        save_best_checkpoint(
            paths, model=model, epoch=1, monitor={"auprc": 0.5},
            settings=settings, provenance=provenance,
        )
        write_stage_completion(
            paths, context=self.context, best_epoch=1,
            settings=settings, provenance=provenance,
        )

    def test_extracts_anchor_entropy_and_passes_through_b1_reliability_features(self):
        from p4.v2_pipeline import extract_representation_arrays

        ehr = {
            "times": torch.tensor([[1., 24., 48.], [30., 40., 0.]]),
            "lengths": torch.tensor([3, 2]),
            "values": torch.zeros(2, 3, 17),
            "categories": torch.zeros(2, 3, 17, dtype=torch.long),
            "mask": torch.ones(2, 3, 17),
            "delta": torch.zeros(2, 3, 17),
        }
        images = torch.tensor([[1., 2., 3.], [4., 5., 6.]])
        ages = torch.tensor([24., 24.])
        labels = torch.tensor([0., 1.])
        batch = (ehr, images, ages, labels, ["a", "b"], ["p1", "p2"])
        b1 = {
            "stay_id": np.asarray(["a", "b"]), "subject_id": np.asarray(["p1", "p2"]),
            "label": np.asarray([0, 1]), "cxr_hour": np.asarray([24., 24.], np.float32),
            "cxr_age": np.asarray([24., 24.], np.float32),
            "clinical_pair_mask": np.arange(20, dtype=np.float32).reshape(2, 10),
            "clinical_pre_values": np.zeros((2, 10), np.float32),
            "clinical_post_values": np.zeros((2, 10), np.float32),
            "clinical_pre_available": np.ones((2, 10), np.float32),
            "clinical_post_available": np.ones((2, 10), np.float32),
            "clinical_signed_raw": np.zeros((2, 10), np.float32),
            "clinical_signed_standardized": np.zeros((2, 10), np.float32),
            "clinical_absolute_standardized": np.zeros((2, 10), np.float32),
            "clinical_change_magnitude": np.asarray([1., 2.], np.float32),
            "clinical_change_coverage": np.asarray([.1, .2], np.float32),
            "clinical_post_observation_count": np.asarray([1., 2.], np.float32),
            "clinical_post_variable_count": np.asarray([1., 2.], np.float32),
            "clinical_change_available": np.asarray([1., 1.], np.float32),
            "quality_proxy_raw": np.ones((2, 10), np.float32),
            "quality_proxy_normalized": np.ones((2, 10), np.float32),
            "quality_proxy_available": np.ones((2, 10), np.float32),
            "quality_proxy_low_reliability": np.asarray([0., 1.], np.float32),
            "quality_proxy_any_available": np.asarray([1., 1.], np.float32),
        }
        arrays = extract_representation_arrays(
            ehr_model=FakeEHRMortality(), cxr_model=FakeCXRMortality(),
            loader=[batch], b1_arrays=b1, device=torch.device("cpu"),
        )
        self.assertEqual(arrays["ehr_at_48"].shape, (2, 128))
        self.assertEqual(arrays["cxr"].shape, (2, 512))
        np.testing.assert_array_equal(arrays["anchor_valid"], np.asarray([1., 0.], np.float32))
        self.assertIn("cxr_prediction_entropy", arrays)
        self.assertNotIn("cxr_entropy", arrays)
        np.testing.assert_array_equal(arrays["clinical_pair_mask"], b1["clinical_pair_mask"])
        np.testing.assert_array_equal(arrays["quality_proxy_normalized"], b1["quality_proxy_normalized"])

    def test_representation_cache_round_trip_binds_encoder_and_b1_hashes(self):
        from p4.v2_pipeline import load_representation_cache, save_representation_cache

        arrays = representation_arrays_for_context(self.context, "fit")
        path = save_representation_cache(self.context, role="fit", arrays=arrays)
        loaded = load_representation_cache(self.context, role="fit")
        self.assertEqual(path, self.root / "b2" / "representations" / "fit.npz")
        for name in arrays:
            np.testing.assert_array_equal(loaded[name], arrays[name])
        sidecar = json.loads(path.with_suffix(".complete.json").read_text("utf-8"))
        self.assertIn("ehr_checkpoint_sha256", sidecar)
        self.assertIn("cxr_checkpoint_sha256", sidecar)
        self.assertIn("b1_context_sha256", sidecar)
        self.assertEqual(sidecar["context_resolved_config_hash"], "d" * 64)
        self.assertIn("environment", sidecar)
        self.assertFalse(sidecar["prediction_entropy_is_quality_proxy"])
        sidecar["context_resolved_config_hash"] = "changed"
        path.with_suffix(".complete.json").write_text(json.dumps(sidecar), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "configuration"):
            load_representation_cache(self.context, role="fit")

    def test_wrong_order_labels_v1_encoder_or_cache_tamper_are_rejected(self):
        from p4.v2_pipeline import load_representation_cache, save_representation_cache

        arrays = representation_arrays_for_context(self.context, "fit")
        wrong = {name: value.copy() for name, value in arrays.items()}
        wrong["stay_id"] = wrong["stay_id"][::-1]
        with self.assertRaisesRegex(ValueError, "stay order"):
            save_representation_cache(self.context, role="fit", arrays=wrong)
        path = save_representation_cache(self.context, role="fit", arrays=arrays)
        with np.load(path, allow_pickle=False) as source:
            changed = {name: source[name].copy() for name in source.files}
        changed["label"][0] = 1 - changed["label"][0]
        np.savez_compressed(path, **changed)
        with self.assertRaisesRegex(ValueError, "hash"):
            load_representation_cache(self.context, role="fit")

        # A V1 encoder marker/checkpoint cannot be consumed by representation caching.
        from p4.v2_artifacts import stage_paths
        marker_path = stage_paths(self.context, "ehr_encoder").complete
        marker = json.loads(marker_path.read_text("utf-8"))
        marker["protocol_version"] = "p3-clean-v1"
        marker_path.write_text(json.dumps(marker), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "incompatible|V1"):
            save_representation_cache(
                self.context, role="monitor",
                arrays=representation_arrays_for_context(self.context, "monitor"),
            )


class V2AlignmentTests(unittest.TestCase):
    def setUp(self):
        from p4.context_pipeline import CONTEXT_FEATURE_VERSIONS
        from p4.v2_artifacts import save_best_checkpoint, stage_paths, write_stage_completion

        self.temporary = tempfile.TemporaryDirectory(dir="p4")
        self.allowed = Path(self.temporary.name)
        self.root = self.allowed / "generated" / "run"
        self.root.mkdir(parents=True)
        self.context = make_context(self.root, self.allowed)
        self.context.feature_versions = dict(CONTEXT_FEATURE_VERSIONS)
        self.context.cache_paths = {}
        for role in ("fit", "monitor", "development"):
            path = self.root / "context" / f"{role}_context.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(f"synthetic-{role}".encode())
            self.context.cache_paths[role] = path
        for component in ("ehr_encoder", "cxr_encoder"):
            paths = stage_paths(self.context, component)
            provenance = valid_provenance(self.context.protocol, component)
            settings = {"component": component, "seed": 42}
            save_best_checkpoint(
                paths, model=nn.Linear(2, 1), epoch=1,
                monitor={"auprc": 0.5}, settings=settings, provenance=provenance,
            )
            write_stage_completion(
                paths, context=self.context, best_epoch=1,
                settings=settings, provenance=provenance,
            )

    def tearDown(self):
        self.temporary.cleanup()

    def _save_roles(self, roles=("fit", "monitor", "development")):
        from p4.v2_pipeline import save_representation_cache

        for role in roles:
            arrays = representation_arrays_for_context(self.context, role)
            row_count = len(arrays["label"])
            arrays["ehr_at_cxr"][:, 0] = np.linspace(0.0, 1.0, row_count)
            arrays["cxr"][:, 0] = np.linspace(1.0, 0.0, row_count)
            save_representation_cache(self.context, role=role, arrays=arrays)

    def test_alignment_batch_plan_prevents_zero_batches(self):
        from p4.v2_pipeline import alignment_batch_plan

        batch_size, drop_last = alignment_batch_plan(
            valid_anchor_count=3, requested_batch_size=128,
        )
        loader = DataLoader(TensorDataset(torch.zeros(3, 2)), batch_size=batch_size,
                            drop_last=drop_last)
        self.assertEqual(batch_size, 3)
        self.assertTrue(drop_last)
        self.assertEqual(len(loader), 1)
        with self.assertRaisesRegex(ValueError, "too few"):
            alignment_batch_plan(valid_anchor_count=1, requested_batch_size=128)

    def test_alignment_requires_all_completed_representation_roles(self):
        from p4.v2_pipeline import run_temporal_alignment

        self._save_roles(("fit", "monitor"))
        with self.assertRaisesRegex(FileNotFoundError, "development"):
            run_temporal_alignment(
                self.context, device=torch.device("cpu"), seed=42,
                epochs=1, patience=1, batch_size=128, learning_rate=1e-3,
                resume=False,
            )

    def test_tiny_alignment_is_fit_trained_and_monitor_selected(self):
        from p4.v2_artifacts import read_completed_checkpoint, stage_paths
        from p4.v2_pipeline import run_temporal_alignment

        self._save_roles()
        result = run_temporal_alignment(
            self.context, device=torch.device("cpu"), seed=42,
            epochs=2, patience=2, batch_size=128, learning_rate=1e-3,
            resume=False,
        )
        self.assertIn(result["best_epoch"], {1, 2})
        paths = stage_paths(self.context, "temporal_alignment")
        history = json.loads(paths.history.read_text("utf-8"))["history"]
        self.assertTrue(all("monitor_loss" in row for row in history))
        checkpoint = read_completed_checkpoint(
            self.context, component="temporal_alignment", supervised=False,
        )
        self.assertEqual(checkpoint["settings"]["resolved_config_hash"], "d" * 64)
        self.assertIn("environment", checkpoint["settings"])
        provenance = checkpoint["provenance"]
        self.assertEqual(set(provenance["fitted_subject_ids"]),
                         set(self.context.protocol.subjects("fit")))
        self.assertEqual(provenance["label_trained_subject_ids"], [])
        self.assertEqual(set(provenance["selection_subject_ids"]),
                         set(self.context.protocol.subjects("monitor")))
        self.assertFalse(set(provenance["fitted_subject_ids"]) &
                         set(self.context.protocol.subjects("development")))
        self.assertEqual(set(provenance["encoder_checkpoint_hashes"]), {"ehr", "cxr"})

        representation_marker = self.root / "b2" / "representations" / "fit.complete.json"
        original_marker = representation_marker.read_text(encoding="utf-8")
        changed_marker = json.loads(original_marker)
        changed_marker["unexpected_change"] = True
        representation_marker.write_text(json.dumps(changed_marker), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "representation.*hash"):
            read_completed_checkpoint(
                self.context, component="temporal_alignment", supervised=False,
            )
        representation_marker.write_text(original_marker, encoding="utf-8")

        cxr_best = stage_paths(self.context, "cxr_encoder").best
        cxr_best.write_bytes(cxr_best.read_bytes() + b"tamper")
        with self.assertRaisesRegex(ValueError, "encoder.*hash"):
            read_completed_checkpoint(
                self.context, component="temporal_alignment", supervised=False,
            )


class V2DataAndCLITests(unittest.TestCase):
    def test_actual_encoder_architectures_construct_and_backpropagate_on_cpu(self):
        from src.models.trcg_encoders import CXRMortality, EHRMortality
        from p4.v2_pipeline import set_training_mode

        ehr = EHRMortality({})
        ehr_batch = {
            "times": torch.tensor([[1.0, 2.0]]),
            "values": torch.zeros(1, 2, 17),
            "categories": torch.zeros(1, 2, 17, dtype=torch.long),
            "mask": torch.ones(1, 2, 17),
            "delta": torch.zeros(1, 2, 17),
            "lengths": torch.tensor([2]),
        }
        ehr(ehr_batch).sum().backward()
        self.assertIsNotNone(ehr.head.weight.grad)

        cxr = CXRMortality(None)
        set_training_mode(cxr, freeze_batchnorm=True)
        cxr(torch.zeros(1, 3, 64, 64)).sum().backward()
        self.assertIsNotNone(cxr.head.weight.grad)
        self.assertTrue(all(
            not module.training for module in cxr.modules()
            if isinstance(module, nn.modules.batchnorm._BatchNorm)
        ))

    def test_b1_ehr_dataset_and_collate_preserve_order_and_lengths(self):
        from p4.v2_pipeline import B1EHRDataset, b1_ehr_collate

        arrays = {
            "ehr_times": np.asarray([[1.0, 2.0, 0.0], [3.0, 0.0, 0.0]], np.float32),
            "ehr_values": np.zeros((2, 3, 17), np.float32),
            "ehr_categories": np.zeros((2, 3, 17), np.int64),
            "ehr_mask": np.ones((2, 3, 17), np.float32),
            "ehr_delta": np.zeros((2, 3, 17), np.float32),
            "ehr_lengths": np.asarray([2, 1], np.int64),
            "label": np.asarray([0, 1], np.int64),
            "stay_id": np.asarray(["s1", "s2"]),
        }
        dataset = B1EHRDataset(arrays)
        ehr, labels, stays = b1_ehr_collate([dataset[0], dataset[1]])
        self.assertEqual(stays, ["s1", "s2"])
        self.assertEqual(ehr["times"].shape, (2, 2))
        self.assertEqual(ehr["lengths"].tolist(), [2, 1])
        self.assertEqual(labels.tolist(), [0.0, 1.0])
        self.assertEqual(float(ehr["times"][0, 1]), 2.0)

    def test_cli_defaults_are_memory_safe_and_roles_exclude_test(self):
        from p4.v2_pipeline import parse_arguments

        args = parse_arguments([
            "train-encoder", "--context-root", "p4/generated/example",
            "--artifact-root", "p1r/example", "--model", "cxr",
        ])
        self.assertEqual(args.batch_size, 1)
        self.assertEqual(args.accumulation_steps, 8)
        self.assertTrue(args.freeze_batchnorm)
        self.assertFalse(args.no_amp)
        cache_args = parse_arguments([
            "cache-representations", "--context-root", "p4/generated/example",
            "--artifact-root", "p1r/example", "--role", "fit",
        ])
        self.assertEqual(cache_args.seed, 42)
        with self.assertRaises(SystemExit):
            parse_arguments([
                "train-encoder", "--context-root", "p4/generated/example",
                "--artifact-root", "p1r/example", "--model", "cxr",
                "--no-freeze-batchnorm",
            ])
        with self.assertRaises(SystemExit):
            parse_arguments([
                "cache-representations", "--context-root", "p4/generated/example",
                "--artifact-root", "p1r/example", "--role", "test",
            ])

    def test_encoder_runner_advances_epoch_sampler_for_resume_stability(self):
        from p3.datasets import EpochRandomSampler
        from p4.v2_pipeline import run_supervised_encoder_training

        temporary = tempfile.TemporaryDirectory(dir="p4")
        self.addCleanup(temporary.cleanup)
        allowed = Path(temporary.name)
        root = allowed / "generated" / "run"
        root.mkdir(parents=True)
        context = make_context(root, allowed)
        fit = TensorDataset(
            torch.randn(8, 3), torch.tensor([0., 1., 0., 1., 0., 1., 0., 1.]),
        )
        sampler = EpochRandomSampler(fit, seed=42)
        monitor = TensorDataset(torch.randn(4, 3), torch.tensor([0., 1., 0., 1.]))
        run_supervised_encoder_training(
            context, component="ehr_encoder", model=nn.Linear(3, 1),
            fit_loader=DataLoader(fit, batch_size=2, sampler=sampler),
            monitor_loader=DataLoader(monitor, batch_size=2),
            fit_labels=np.asarray([0, 1, 0, 1, 0, 1, 0, 1]),
            initialization={"kind": "random", "uses_development_labels": False,
                            "patient_overlap": "none"},
            forward=lambda batch, model, device: model(batch[0].to(device)).reshape(-1),
            device=torch.device("cpu"), seed=42, epochs=2, patience=2,
            accumulation_steps=1, learning_rate=0.01, resume=False,
            use_amp=False, freeze_batchnorm=False,
        )
        self.assertEqual(sampler.epoch, 2)

    def test_verify_context_cli_smoke_uses_completed_b1_contract(self):
        from p4.test_stage_b1 import create_corrected_artifact, run_prepare
        from p4.v2_pipeline import main

        temporary = tempfile.TemporaryDirectory(dir="p4")
        self.addCleanup(temporary.cleanup)
        allowed = Path(temporary.name)
        artifact = allowed / "corrected"
        create_corrected_artifact(artifact)
        context_root = run_prepare(artifact, allowed, "b2-cli-smoke")
        result = main([
            "verify-completion", "--context-root", str(context_root),
            "--artifact-root", str(artifact), "--stage", "context",
        ], allowed_root=allowed)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["verified"], ["context"])


if __name__ == "__main__":
    unittest.main()
