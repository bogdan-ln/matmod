"""Физические проверки распространения поля через FFT."""

import unittest

import numpy as np

from src.config import BEAM_WAIST, NUM_POINTS, WAVELENGTH, X_MAX, X_MIN
from src.gaussian_beam import gaussian_beam, intensity
from src.propagation import propagate


class PropagationTests(unittest.TestCase):
    def setUp(self):
        self.x = np.linspace(X_MIN, X_MAX, NUM_POINTS)
        self.dx = self.x[1] - self.x[0]
        self.field = gaussian_beam(self.x, u0=1 + 0.5j)

    def test_zero_distance_preserves_complex_field(self):
        result = propagate(self.field, self.dx, WAVELENGTH, 0)
        self.assertEqual(result.shape, self.field.shape)
        self.assertTrue(np.iscomplexobj(result))
        np.testing.assert_allclose(result, self.field, atol=1e-14)

    def test_power_is_conserved(self):
        initial_power = intensity(self.field).sum() * self.dx
        for z in (0.5, 1.0, 2.0):
            with self.subTest(z=z):
                result = propagate(self.field, self.dx, WAVELENGTH, z)
                power = intensity(result).sum() * self.dx
                self.assertAlmostEqual(power / initial_power, 1.0, places=12)

    def test_negative_distance_reverses_propagation(self):
        forward = propagate(self.field, self.dx, WAVELENGTH, 2.0)
        backward = propagate(forward, self.dx, WAVELENGTH, -2.0)
        np.testing.assert_allclose(backward, self.field, atol=1e-14)

    def test_fourier_mode_has_expected_phase(self):
        # Целое число периодов исключает разрыв на границе FFT-сетки.
        n = 128
        mode = -3
        dx = 1e-5
        z = 0.5
        field = np.exp(2j * np.pi * mode * np.arange(n) / n)
        frequency = mode / (n * dx)
        expected = field * np.exp(-1j * np.pi * WAVELENGTH * z * frequency**2)
        result = propagate(field, dx, WAVELENGTH, z)
        np.testing.assert_allclose(result, expected, atol=1e-12)

    def test_gaussian_matches_analytic_complex_solution(self):
        # Широкая сетка исключает влияние периодических копий пучка.
        x = np.linspace(-10e-3, 10e-3, 4096, endpoint=False)
        dx = x[1] - x[0]
        u0 = 1 + 0.5j
        field = gaussian_beam(x, w0=BEAM_WAIST, u0=u0)
        rayleigh_range = np.pi * BEAM_WAIST**2 / WAVELENGTH
        for z in (0.5, 1.0, 2.0):
            with self.subTest(z=z):
                q = 1 + 1j * z / rayleigh_range
                expected = u0 / np.sqrt(q) * np.exp(-x**2 / (BEAM_WAIST**2 * q))
                result = propagate(field, dx, WAVELENGTH, z)
                np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-12)

    def test_invalid_inputs_are_rejected(self):
        for field in ([], 1.0, [[1, 2]], [np.nan], [np.inf]):
            with self.subTest(field=field), self.assertRaises(ValueError):
                propagate(field, self.dx, WAVELENGTH, 1.0)
        for name in ("dx", "wavelength", "z"):
            invalid_values = (np.inf, np.nan) if name == "z" else (0, -1, np.inf, np.nan)
            for value in invalid_values:
                params = {"dx": self.dx, "wavelength": WAVELENGTH, "z": 1.0}
                params[name] = value
                with self.subTest(parameter=name, value=value), self.assertRaises(ValueError):
                    propagate(self.field, **params)


if __name__ == "__main__":
    unittest.main()
