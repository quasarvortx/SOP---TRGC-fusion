import unittest

import numpy as np


class QualityProxyTests(unittest.TestCase):
    def test_original_dimensions_and_deterministic_statistics(self):
        from p4.cxr_quality import compute_quality_proxies

        image = np.tile(np.arange(12, dtype=np.uint8) * 20, (8, 1))
        first = compute_quality_proxies(image)
        second = compute_quality_proxies(image.copy())
        self.assertEqual(first.raw["rows"], 8.0)
        self.assertEqual(first.raw["columns"], 12.0)
        self.assertEqual(first.raw["shorter_side"], 8.0)
        np.testing.assert_array_equal(first.values, second.values)
        np.testing.assert_array_equal(first.availability, np.ones_like(first.availability))

    def test_sharp_checkerboard_has_more_gradient_energy_than_flat_image(self):
        from p4.cxr_quality import compute_quality_proxies

        flat = np.full((16, 16), 128, dtype=np.uint8)
        checker = ((np.indices((16, 16)).sum(axis=0) % 2) * 255).astype(np.uint8)
        flat_feature = compute_quality_proxies(flat)
        checker_feature = compute_quality_proxies(checker)
        self.assertGreater(checker_feature.raw["gradient_energy"], flat_feature.raw["gradient_energy"])
        self.assertGreater(checker_feature.raw["histogram_entropy"], flat_feature.raw["histogram_entropy"])
        self.assertEqual(checker_feature.raw["near_black_fraction"], 0.5)
        self.assertEqual(checker_feature.raw["near_white_fraction"], 0.5)

    def test_missing_image_preserves_unavailable_mask(self):
        from p4.cxr_quality import missing_quality_proxies

        feature = missing_quality_proxies()
        np.testing.assert_array_equal(feature.values, np.zeros_like(feature.values))
        np.testing.assert_array_equal(feature.availability, np.zeros_like(feature.availability))

    def test_dark_uint8_pixels_keep_uint8_scale(self):
        from p4.cxr_quality import compute_quality_proxies

        feature = compute_quality_proxies(np.array([[0, 1], [0, 1]], dtype=np.uint8))
        self.assertLess(feature.raw["p99_p1_range"], 0.01)
        self.assertEqual(feature.raw["near_black_fraction"], 1.0)


class QualityNormalizationTests(unittest.TestCase):
    def test_only_fit_roles_affect_normalization_and_thresholds(self):
        from p4.cxr_quality import compute_quality_proxies, fit_quality_normalizer

        fit_a = compute_quality_proxies(np.tile(np.arange(8, dtype=np.uint8) * 20, (8, 1)))
        fit_b = compute_quality_proxies(np.tile(np.arange(10, dtype=np.uint8) * 20, (10, 1)))
        monitor = compute_quality_proxies(np.zeros((32, 32), dtype=np.uint8))
        development = compute_quality_proxies(np.full((64, 64), 255, dtype=np.uint8))
        roles = ["fit", "fit", "monitor", "development"]
        first = fit_quality_normalizer([fit_a, fit_b, monitor, development], roles)

        changed_monitor = compute_quality_proxies(np.full((4, 4), 127, dtype=np.uint8))
        changed_development = compute_quality_proxies(np.eye(5, dtype=np.uint8) * 255)
        second = fit_quality_normalizer(
            [fit_a, fit_b, changed_monitor, changed_development], roles,
        )
        self.assertEqual(first, second)
        self.assertEqual(first["fit_roles"], ["fit"])
        self.assertNotIn("cxr_entropy", first["proxy_names"])


if __name__ == "__main__":
    unittest.main()
