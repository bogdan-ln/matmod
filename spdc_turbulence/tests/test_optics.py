"""Физические проверки тонкой линзы и фокусировки гауссова пучка."""

import unittest

import numpy as np

from src.config import BEAM_WAIST, NUM_POINTS, WAVELENGTH, X_MAX, X_MIN
from src.gaussian_beam import gaussian_beam, intensity
from src.optics import thin_lens
from src.propagation import propagate


class ThinLensTests(unittest.TestCase):
    def setUp(self):
        self.x = np.linspace(X_MIN, X_MAX, NUM_POINTS)
        self.dx = self.x[1] - self.x[0]
        self.field = gaussian_beam(self.x, u0=1 + 0.5j)

    def test_lens_preserves_intensity_and_input_field(self):
        original_field = self.field.copy()
        for f in (0.3, -0.3):
            with self.subTest(f=f):
                result = thin_lens(self.field, self.x, WAVELENGTH, f)
                np.testing.assert_allclose(intensity(result), intensity(self.field), atol=1e-15)
                np.testing.assert_array_equal(self.field, original_field)

    def test_propagation_matches_analytic_gaussian_focusing(self):
        rayleigh_range = np.pi * BEAM_WAIST**2 / WAVELENGTH
        initial_power = intensity(self.field).sum() * self.dx
        for f in (0.3, -0.3):
            after_lens = thin_lens(self.field, self.x, WAVELENGTH, f)
            for z in (0.0, 0.15, 0.27, 0.30, 0.45, 0.60):
                with self.subTest(f=f, z=z):
                    result = propagate(after_lens, self.dx, WAVELENGTH, z)
                    profile = intensity(result)
                    width = BEAM_WAIST * np.sqrt((1 - z / f)**2 + (z / rayleigh_range)**2)
                    expected = 1.25 * BEAM_WAIST / width * np.exp(-2 * (self.x / width)**2)
                    np.testing.assert_allclose(profile, expected, rtol=1e-8, atol=1e-9)
                    self.assertAlmostEqual(profile.sum() * self.dx / initial_power, 1.0, places=12)

    def test_invalid_inputs_are_rejected(self):
        for field, x in (([], []), (1.0, 0.0), ([[1, 2]], [[0, 1]]), ([1], [0, 1]), ([np.nan], [0]), ([1], [np.inf])):
            with self.subTest(field=field, x=x), self.assertRaises(ValueError):
                thin_lens(field, x, WAVELENGTH, 0.3)
        for name, values in (("wavelength", (0, -1, np.inf, np.nan)), ("f", (0, np.inf, np.nan))):
            for value in values:
                params = {"wavelength": WAVELENGTH, "f": 0.3}
                params[name] = value
                with self.subTest(parameter=name, value=value), self.assertRaises(ValueError):
                    thin_lens(self.field, self.x, **params)


if __name__ == "__main__":
    unittest.main()
