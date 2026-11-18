"""Проверки метрик по аналитическим распределениям и геометрии приёмника."""

import unittest

import numpy as np

from src.metrics import beam_centroid, collected_power


class BeamMetricsTests(unittest.TestCase):
    def setUp(self):
        x = np.linspace(-3e-3, 3e-3, 601)
        self.X, self.Y = np.meshgrid(x, x)

    def test_shifted_gaussian_centroid_is_independent_of_amplitude(self):
        xc, yc, w = 0.3e-3, -0.2e-3, 0.5e-3
        profile = np.exp(-2 * ((self.X - xc)**2 + (self.Y - yc)**2) / w**2)
        for scale in (0.1, 1.0, 10.0):
            with self.subTest(scale=scale):
                result = beam_centroid(scale * profile, self.X, self.Y)
                np.testing.assert_allclose(result, (xc, yc), atol=1e-15)

    def test_gaussian_collected_power_matches_radial_integral(self):
        w, radius = 0.5e-3, 0.5e-3
        expected = 1 - np.exp(-2 * radius**2 / w**2)
        # Граница круглой бинарной маски даёт погрешность квадратуры.
        errors = []
        for size in (301, 1201):
            x = np.linspace(-3e-3, 3e-3, size)
            X, Y = np.meshgrid(x, x)
            profile = np.exp(-2 * (X**2 + Y**2) / w**2)
            errors.append(abs(collected_power(profile, X, Y, radius) - expected))
        self.assertLess(errors[-1], 5e-4)
        self.assertLess(errors[-1], errors[0])

    def test_receiver_stays_at_origin_and_large_circle_collects_everything(self):
        profile = np.zeros_like(self.X)
        profile[300, 400] = 1
        self.assertEqual(collected_power(profile, self.X, self.Y, 0.5e-3), 0)
        self.assertEqual(collected_power(profile, self.X, self.Y, 10e-3), 1)
        self.assertGreater(beam_centroid(profile, self.X, self.Y)[0], 0.5e-3)

    def test_invalid_intensity_and_radius_are_rejected(self):
        for profile in (np.zeros((2, 2)), -np.ones((2, 2)), [[np.nan]], [[1j]], [1, 2]):
            X, Y = np.zeros(np.shape(profile)), np.zeros(np.shape(profile))
            for metric in (beam_centroid, lambda I, X, Y: collected_power(I, X, Y, 1)):
                with self.subTest(profile=profile), self.assertRaises(ValueError):
                    metric(profile, X, Y)
        for radius in (0, -1, np.inf, np.nan):
            with self.subTest(radius=radius), self.assertRaises(ValueError):
                collected_power([[1]], [[0]], [[0]], radius)


if __name__ == "__main__":
    unittest.main()
