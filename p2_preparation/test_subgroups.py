import unittest

import numpy as np
import pandas as pd


class LockedGroupTests(unittest.TestCase):
    def test_development_locked_risk_groups_are_applied_without_refitting(self):
        from p2_preparation.subgroups import LockedGroupSpec, assign_locked_groups

        spec = LockedGroupSpec(
            name="ehr_risk",
            variable="ehr_probability",
            edges=(0.0, 0.25, 0.75, 1.000001),
            labels=("low", "middle", "high"),
            source_split="development",
            selection_method="development tertile cut points",
        )
        groups = assign_locked_groups(
            np.array([0.1, 0.5, 0.9]), spec, evaluation_split="test",
        )
        self.assertEqual(groups.astype(str).tolist(), ["low", "middle", "high"])

    def test_evaluation_derived_group_edges_are_rejected(self):
        from p2_preparation.subgroups import LockedGroupSpec, assign_locked_groups

        spec = LockedGroupSpec(
            name="bad", variable="ehr_probability", edges=(0.0, 0.5, 1.1),
            labels=("low", "high"), source_split="test",
            selection_method="evaluation quantiles",
        )
        with self.assertRaisesRegex(ValueError, "group"):
            assign_locked_groups(np.array([0.1, 0.9]), spec, evaluation_split="test")

        disguised = LockedGroupSpec(
            name="bad", variable="ehr_probability", edges=(0.0, 0.5, 1.1),
            labels=("low", "high"), source_split="historical_test_fold",
            selection_method="evaluation quantiles",
        )
        with self.assertRaisesRegex(ValueError, "group"):
            assign_locked_groups(np.array([0.1, 0.9]), disguised, evaluation_split="val")


class SubgroupAnalysisTests(unittest.TestCase):
    def test_counts_prevalence_metrics_uncertainty_and_limited_groups_are_reported(self):
        from p2_preparation.subgroups import subgroup_analysis

        frame = pd.DataFrame({
            "stay_id": [f"s{i}" for i in range(8)],
            "subject_id": [f"p{i}" for i in range(8)],
            "label": [0, 0, 1, 1, 1, 0, 0, 0],
            "ehr_probability": [0.4, 0.6, 0.4, 0.6, 0.4, 0.2, 0.3, 0.4],
            "fusion_probability": [0.1, 0.2, 0.8, 0.9, 0.8, 0.1, 0.2, 0.3],
            "group": ["adequate"] * 4 + ["small"] + ["one_class"] * 3,
        })
        rows = subgroup_analysis(
            frame,
            group_column="group",
            predefined_levels=("adequate", "small", "one_class", "empty"),
            min_n=3,
            bootstrap_replicates=40,
            seed=4,
        )
        by_group = {row["group"]: row for row in rows}

        self.assertEqual(by_group["adequate"]["status"], "ok")
        self.assertEqual(by_group["adequate"]["n"], 4)
        self.assertEqual(by_group["adequate"]["mortality_prevalence"], 0.5)
        self.assertGreater(by_group["adequate"]["improvement"]["auroc"], 0)
        self.assertIsNotNone(by_group["adequate"]["uncertainty"])
        self.assertEqual(by_group["small"]["status"], "small")
        self.assertEqual(by_group["one_class"]["status"], "one_class")
        self.assertIsNone(by_group["one_class"]["ehr_metrics"]["auroc"])
        self.assertEqual(by_group["empty"]["status"], "empty")
        self.assertEqual(by_group["empty"]["n"], 0)
        self.assertIsNone(by_group["empty"]["mortality_prevalence"])


if __name__ == "__main__":
    unittest.main()
