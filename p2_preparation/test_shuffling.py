import unittest

import numpy as np


class CXRPermutationTests(unittest.TestCase):
    def setUp(self):
        self.subjects = np.array(["A", "A", "B", "C", "D", "E"])
        self.ages = np.array([1.0, 2.0, 10.0, 11.0, 20.0, 21.0])

    def test_random_permutation_is_one_to_one_and_never_uses_same_subject(self):
        from p2_preparation.shuffling import make_cxr_permutation

        donor = make_cxr_permutation(self.subjects, mode="random", seed=17)
        np.testing.assert_array_equal(np.sort(donor), np.arange(len(self.subjects)))
        self.assertFalse(np.any(self.subjects == self.subjects[donor]))

    def test_repeated_permutations_are_reproducible(self):
        from p2_preparation.shuffling import repeated_cxr_permutations

        first = repeated_cxr_permutations(
            self.subjects, repeats=5, mode="random", base_seed=20261103,
        )
        second = repeated_cxr_permutations(
            self.subjects, repeats=5, mode="random", base_seed=20261103,
        )
        self.assertEqual(len(first), 5)
        for a, b in zip(first, second, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_age_matched_permutation_avoids_cyclic_wraparound_outliers(self):
        from p2_preparation.shuffling import make_cxr_permutation

        subjects = np.array(list("ABCDEF"))
        ages = np.array([0.0, 1.0, 2.0, 47.0, 48.0, 49.0])
        donor = make_cxr_permutation(
            subjects, mode="image_age_matched", seed=3, image_ages=ages,
        )
        mismatch = np.abs(ages - ages[donor])

        self.assertFalse(np.any(subjects == subjects[donor]))
        np.testing.assert_array_equal(np.sort(donor), np.arange(len(subjects)))
        self.assertEqual(float(mismatch.sum()), 8.0)
        self.assertLessEqual(float(mismatch.max()), 2.0)

    def test_age_matched_permutation_is_globally_optimal_with_repeated_subjects(self):
        from p2_preparation.shuffling import make_cxr_permutation

        subjects = np.array(["A", "A", "B", "B", "C", "D"])
        ages = np.array([0.0, 2.0, 1.0, 3.0, 47.0, 48.0])
        donor = make_cxr_permutation(
            subjects, mode="image_age_matched", seed=91, image_ages=ages,
        )

        # Every age is distinct, so six one-hour matches are the literal lower
        # bound for a subject-safe assignment, and this fixture attains it.
        self.assertEqual(float(np.abs(ages - ages[donor]).sum()), 6.0)
        np.testing.assert_array_equal(np.sort(donor), np.arange(len(subjects)))
        self.assertFalse(np.any(subjects == subjects[donor]))

    def test_age_matched_permutation_is_reproducible(self):
        from p2_preparation.shuffling import make_cxr_permutation

        first = make_cxr_permutation(
            self.subjects, mode="image_age_matched", seed=101, image_ages=self.ages,
        )
        second = make_cxr_permutation(
            self.subjects, mode="image_age_matched", seed=101, image_ages=self.ages,
        )
        np.testing.assert_array_equal(first, second)

    def test_impossible_subject_derangement_is_rejected(self):
        from p2_preparation.shuffling import make_cxr_permutation

        with self.assertRaisesRegex(ValueError, "no subject-safe permutation"):
            make_cxr_permutation(np.array(["A", "A", "B"]), mode="random", seed=1)


class CXRSubstitutionTests(unittest.TestCase):
    def test_final_prediction_fields_are_rejected_instead_of_shuffled(self):
        from p2_preparation.shuffling import substitute_cxr_inputs

        with self.assertRaisesRegex(ValueError, "final predictions"):
            substitute_cxr_inputs(
                {
                    "cxr": np.array([[1.0], [2.0]]),
                    "cxr_entropy": np.array([0.1, 0.2]),
                    "fused_probability": np.array([0.3, 0.4]),
                },
                np.array([1, 0]),
                np.array(["A", "B"]),
                np.array(["s1", "s2"]),
            )

    def test_only_cxr_derived_inputs_move_and_recipient_delta_t_is_preserved(self):
        from p2_preparation.shuffling import substitute_cxr_inputs

        subjects = np.array(["A", "B", "C"])
        stays = np.array(["s1", "s2", "s3"])
        donor = np.array([1, 2, 0])
        features = {
            "ehr_at_48": np.array([[1.0], [2.0], [3.0]]),
            "ehr_at_cxr": np.array([[4.0], [5.0], [6.0]]),
            "cxr": np.array([[10.0], [20.0], [30.0]]),
            "cxr_entropy": np.array([0.1, 0.2, 0.3]),
            "cxr_age": np.array([47.0, 24.0, 1.0]),
            "anchor_valid": np.ones(3),
            "ehr_quality": np.arange(6).reshape(3, 2),
            "label": np.array([0, 1, 0]),
        }
        result = substitute_cxr_inputs(features, donor, subjects, stays)

        np.testing.assert_array_equal(result.features["cxr"].reshape(-1), [20.0, 30.0, 10.0])
        np.testing.assert_array_equal(result.features["cxr_entropy"], [0.2, 0.3, 0.1])
        for key in ("ehr_at_48", "ehr_at_cxr", "cxr_age", "anchor_valid", "ehr_quality", "label"):
            np.testing.assert_array_equal(result.features[key], features[key])
        np.testing.assert_array_equal(result.donor_stay_id, ["s2", "s3", "s1"])
        np.testing.assert_array_equal(result.donor_subject_id, ["B", "C", "A"])
        self.assertFalse(np.any(subjects == result.donor_subject_id))


class CXRShuffleEvaluationTests(unittest.TestCase):
    def test_each_permutation_recomputes_inputs_and_calls_fusion_prediction(self):
        from p2_preparation.shuffling import evaluate_cxr_shuffling

        subjects = np.array(["A", "B", "C", "D"])
        stays = np.array(["s1", "s2", "s3", "s4"])
        labels = np.array([0, 1, 0, 1])
        raw_cxr = np.array([[10.0], [20.0], [30.0], [40.0]])
        features = {
            "ehr_at_48": np.array([[0.1], [0.2], [0.3], [0.4]]),
            "ehr_at_cxr": np.zeros((4, 1)),
            "cxr": raw_cxr.copy(),
            "cxr_entropy": np.array([0.1, 0.2, 0.3, 0.4]),
            "cxr_age": np.array([48.0, 24.0, 12.0, 1.0]),
            "anchor_valid": np.ones(4),
            "ehr_quality": np.zeros((4, 1)),
        }
        recompute_calls = []
        ages_seen = []

        def recompute(donor_index):
            recompute_calls.append(donor_index.copy())
            return {
                "cxr": raw_cxr[donor_index],
                "cxr_entropy": raw_cxr[donor_index, 0] / 100.0,
            }

        def predict(batch):
            ages_seen.append(batch["cxr_age"].copy())
            return np.clip(batch["ehr_at_48"][:, 0] + batch["cxr"][:, 0] / 100.0, 0, 1)

        observed = predict(features)
        result = evaluate_cxr_shuffling(
            features,
            subject_ids=subjects,
            stay_ids=stays,
            labels=labels,
            predict_fusion=predict,
            repeats=2,
            modes=("random",),
            base_seed=99,
            image_ages=features["cxr_age"],
            recompute_cxr=recompute,
            observed_probability=observed,
        )

        self.assertEqual(len(recompute_calls), 2)
        self.assertEqual(len(ages_seen), 3)  # matched plus two permuted predictions
        for observed_age in ages_seen:
            np.testing.assert_array_equal(observed_age, features["cxr_age"])
        self.assertEqual(len(result.trials), 2)
        self.assertEqual(len(result.assignments), 8)
        self.assertTrue((result.assignments.recipient_subject_id != result.assignments.donor_subject_id).all())
        self.assertEqual(result.assignments.label.tolist(), labels.tolist() * 2)

    def test_age_mismatch_summary_matches_assignment_rows(self):
        from p2_preparation.shuffling import evaluate_cxr_shuffling

        subjects = np.array(list("ABCDEF"))
        stays = np.array([f"s{i}" for i in range(6)])
        ages = np.array([0.0, 1.0, 2.0, 47.0, 48.0, 49.0])
        labels = np.array([0, 1, 0, 1, 0, 1])
        features = {
            "ehr_at_48": np.zeros((6, 1)),
            "ehr_at_cxr": np.zeros((6, 1)),
            "cxr": np.arange(6, dtype=float).reshape(-1, 1),
            "cxr_entropy": np.zeros(6),
            "cxr_age": ages.copy(),
            "anchor_valid": np.ones(6),
            "ehr_quality": np.zeros((6, 1)),
        }

        result = evaluate_cxr_shuffling(
            features,
            subject_ids=subjects,
            stay_ids=stays,
            labels=labels,
            predict_fusion=lambda batch: np.linspace(0.1, 0.9, 6),
            repeats=1,
            modes=("image_age_matched",),
            base_seed=7,
            image_ages=ages,
        )

        mismatch = result.assignments["absolute_image_age_mismatch_hours"].to_numpy()
        trial = result.trials.iloc[0]
        np.testing.assert_allclose(mismatch, np.abs(
            result.assignments["recipient_cxr_age"].to_numpy()
            - result.assignments["donor_original_cxr_age"].to_numpy()
        ))
        self.assertEqual(trial["image_age_mismatch_mean_hours"], float(mismatch.mean()))
        self.assertEqual(trial["image_age_mismatch_max_hours"], float(mismatch.max()))
        self.assertEqual(trial["image_age_mismatch_p50_hours"], float(np.percentile(mismatch, 50)))
        self.assertEqual(trial["image_age_mismatch_p90_hours"], float(np.percentile(mismatch, 90)))
        self.assertEqual(trial["image_age_mismatch_p95_hours"], float(np.percentile(mismatch, 95)))
        self.assertEqual(trial["image_age_mismatch_p99_hours"], float(np.percentile(mismatch, 99)))


if __name__ == "__main__":
    unittest.main()
