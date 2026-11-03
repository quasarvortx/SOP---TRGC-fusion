import json
import tempfile
import unittest
from pathlib import Path


class EvaluationScopeTests(unittest.TestCase):
    def test_historical_test_requires_explicit_retrospective_evaluation_authorization(self):
        from p2_preparation.guards import EvaluationScope, assert_evaluation_scope

        assert_evaluation_scope(EvaluationScope(split="val", purpose="development"))
        with self.assertRaisesRegex(PermissionError, "explicitly authorized"):
            assert_evaluation_scope(EvaluationScope(split="test", purpose="evaluation"))

        assert_evaluation_scope(EvaluationScope(
            split="test", purpose="evaluation", allow_retrospective_test=True,
        ))

    def test_historical_test_is_never_allowed_for_tuning(self):
        from p2_preparation.guards import EvaluationScope, assert_evaluation_scope

        for purpose in ("development", "threshold_selection", "group_selection", "calibration"):
            with self.subTest(purpose=purpose):
                with self.assertRaisesRegex(PermissionError, "must not be used"):
                    assert_evaluation_scope(EvaluationScope(
                        split="test", purpose=purpose, allow_retrospective_test=True,
                    ))


class CorrectedArtifactLayoutTests(unittest.TestCase):
    def test_seed42_paths_require_p1r_marker_and_resolve_exact_corrected_names(self):
        from p2_preparation.guards import corrected_seed_paths

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "checkpoints").mkdir()
            marker = {
                "pipeline_version": "p1r-v1",
                "historical_artifacts_reused": False,
                "historical_test_for_development": False,
            }
            (root / "p1r_run.json").write_text(json.dumps(marker), encoding="utf-8")
            names = {
                "ehr": "trcg_stage2_ehr_seed42_best.pt",
                "cxr": "trcg_stage2_cxr_seed42_best.pt",
                "alignment": "trcg_stage3_align_seed42_best.pt",
                "fusion": "trcg_stage11_safe_age_seed42_best.pt",
            }
            for name in names.values():
                (root / "checkpoints" / name).touch()

            paths = corrected_seed_paths(root, 42, require_exists=True)
            self.assertEqual({key: value.name for key, value in paths.items()}, names)
            self.assertTrue(all(root.resolve() in value.resolve().parents for value in paths.values()))

    def test_marker_that_permits_historical_reuse_is_rejected(self):
        from p2_preparation.guards import corrected_seed_paths

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "p1r_run.json").write_text(json.dumps({
                "pipeline_version": "p1r-v1",
                "historical_artifacts_reused": True,
                "historical_test_for_development": False,
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "historical artifact reuse"):
                corrected_seed_paths(root, 42)


if __name__ == "__main__":
    unittest.main()
