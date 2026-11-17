"""Проверки профиля гауссова пучка и интенсивности комплексного поля."""

import unittest

import numpy as np

from src.config import BEAM_WAIST, NUM_POINTS, X_MAX, X_MIN
from src.gaussian_beam import gaussian_beam, intensity


class GaussianBeamTests(unittest.TestCase):
    def test_center_preserves_complex_amplitude(self):
        self.assertEqual(gaussian_beam(0.0, u0=2 + 3j), 2 + 3j)

    def test_waist_radius_has_expected_intensity(self):
        w0 = 1e-3
        field = gaussian_beam([-w0, 0.0, w0], w0=w0, u0=2j)
        np.testing.assert_allclose(field, [2j / np.e, 2j, 2j / np.e])
        np.testing.assert_allclose(intensity(field), [4 / np.e**2, 4, 4 / np.e**2])

    def test_default_profile_is_complex_and_symmetric(self):
        x = np.linspace(X_MIN, X_MAX, NUM_POINTS)
        field = gaussian_beam(x)
        self.assertEqual(field.shape, x.shape)
        self.assertTrue(np.iscomplexobj(field))
        np.testing.assert_allclose(field, field[::-1])
        self.assertAlmostEqual(gaussian_beam(BEAM_WAIST).real, 1 / np.e)

    def test_intensity_of_complex_field(self):
        field = [3 + 4j, -2j, 0]
        np.testing.assert_allclose(intensity(field), [25, 4, 0])
        self.assertEqual(intensity(3 + 4j), 25)

    def test_intensity_is_independent_of_global_phase(self):
        x = [-BEAM_WAIST, 0, BEAM_WAIST]
        reference = intensity(gaussian_beam(x, u0=2))
        phased = intensity(gaussian_beam(x, u0=2 * np.exp(0.7j)))
        np.testing.assert_allclose(phased, reference)

    def test_invalid_waist_is_rejected(self):
        for w0 in (0, -1e-3, np.inf, np.nan):
            with self.subTest(w0=w0), self.assertRaises(ValueError):
                gaussian_beam(0, w0=w0)


if __name__ == "__main__":
    unittest.main()
