import tempfile
import unittest
from pathlib import Path

import pandas as pd


class ReadOnlyCLITests(unittest.TestCase):
    def test_test_named_prediction_file_cannot_be_declared_as_validation(self):
        from p2_preparation.cli import main

        with self.assertRaisesRegex(PermissionError, "test-named"):
            main([
                "analyze", "--predictions", "retrospective_test_predictions.csv",
                "--split", "val", "--threshold", "0.5",
                "--threshold-source", "development", "--threshold-method", "locked",
                "--output-dir", "p2_preparation/never-created-mislabeled",
            ])

    def test_shuffle_command_denies_test_before_loading_model_or_features(self):
        from p2_preparation.cli import main

        with self.assertRaisesRegex(PermissionError, "explicitly authorized"):
            main([
                "shuffle-seed", "--artifact-root", "does-not-exist",
                "--seed", "42", "--split", "test", "--repeats", "2",
                "--output-dir", "p2_preparation/never-created-shuffle",
            ])

    def test_unauthorized_test_scope_is_rejected_before_input_access(self):
        from p2_preparation.cli import main

        with self.assertRaisesRegex(PermissionError, "explicitly authorized"):
            main([
                "analyze", "--predictions", "definitely-does-not-exist.csv",
                "--split", "test", "--threshold", "0.5",
                "--threshold-source", "development", "--threshold-method", "locked",
                "--output-dir", "p2_preparation/never-created",
            ])

    def test_output_outside_p2_preparation_is_rejected_before_input_access(self):
        from p2_preparation.cli import main

        with tempfile.TemporaryDirectory() as outside:
            with self.assertRaisesRegex(ValueError, "p2_preparation"):
                main([
                    "analyze", "--predictions", "definitely-does-not-exist.csv",
                    "--split", "val", "--threshold", "0.5",
                    "--threshold-source", "development", "--threshold-method", "locked",
                    "--output-dir", outside,
                ])

    def test_synthetic_analysis_writes_new_outputs_and_refuses_overwrite(self):
        from p2_preparation.cli import main

        package_root = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory(dir=package_root) as tmp:
            tmp_path = Path(tmp)
            predictions = tmp_path / "synthetic.csv"
            output = tmp_path / "output"
            pd.DataFrame({
                "stay_id": ["s1", "s2", "s3", "s4", "s5", "s6"],
                "subject_id": ["p1", "p1", "p2", "p3", "p4", "p5"],
                "label": [0, 0, 0, 1, 1, 1],
                "ehr_probability": [0.4, 0.6, 0.5, 0.4, 0.6, 0.55],
                "fused_probability": [0.1, 0.2, 0.15, 0.8, 0.9, 0.85],
                "cxr_age": [2.0, 8.0, 16.0, 20.0, 30.0, 40.0],
            }).to_csv(predictions, index=False)
            args = [
                "analyze", "--predictions", str(predictions),
                "--fusion-column", "fused_probability", "--split", "val",
                "--threshold", "0.5", "--threshold-source", "development",
                "--threshold-method", "locked synthetic", "--bootstrap", "20",
                "--group-variable", "cxr_age", "--group-name", "cxr_age_group",
                "--group-edges", "0", "12", "24", "48.0001",
                "--group-labels", "0-12h", "12-24h", "24-48h",
                "--group-source", "fixed_protocol",
                "--group-method", "predefined clinical image-age bands",
                "--subgroup-min-n", "2",
                "--output-dir", str(output),
            ]
            self.assertEqual(main(args), 0)
            self.assertTrue((output / "paired_analysis.json").is_file())
            self.assertTrue((output / "error_correction_rows.csv").is_file())
            self.assertTrue((output / "subgroup_analysis.json").is_file())
            with self.assertRaisesRegex(FileExistsError, "refusing to overwrite"):
                main(args)


if __name__ == "__main__":
    unittest.main()
