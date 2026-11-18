"""Физические проверки двумерного поля, FFT-распространения и линзы."""

import unittest

import numpy as np

from src.config import BEAM_WAIST, WAVELENGTH
from src.gaussian_beam import gaussian_beam, gaussian_field_2d, intensity
from src.optics import thin_lens
from src.propagation import propagate_2d


class GaussianField2DTests(unittest.TestCase):
    def test_field_is_separable_and_has_correct_waist(self):
        x = np.array([-BEAM_WAIST, 0, BEAM_WAIST])
        y = np.array([-BEAM_WAIST, 0])
        X, Y = np.meshgrid(x, y)
        field = gaussian_field_2d(X, Y, BEAM_WAIST)
        expected = gaussian_beam(y)[:, None] * gaussian_beam(x)[None, :]
        self.assertEqual(field.shape, (2, 3))
        self.assertTrue(np.iscomplexobj(field))
        np.testing.assert_allclose(field, expected)
        self.assertEqual(field[1, 1], 1 + 0j)
        self.assertAlmostEqual(intensity(field)[1, 2], np.exp(-2))
        self.assertAlmostEqual(intensity(field)[0, 1], np.exp(-2))

    def test_invalid_parameters_are_rejected(self):
        for w0 in (0, -1e-3, np.inf, np.nan):
            with self.subTest(w0=w0), self.assertRaises(ValueError):
                gaussian_field_2d([[0]], [[0]], w0)
        invalid_coordinates = (
            ([], []), ([[]], [[]]), ([0], [0]),
            ([[0]], [[0, 1]]), ([[np.nan]], [[0]]), ([[0]], [[np.inf]]),
        )
        for X, Y in invalid_coordinates:
            with self.subTest(X=X, Y=Y), self.assertRaises(ValueError):
                gaussian_field_2d(X, Y, BEAM_WAIST)


class Propagation2DTests(unittest.TestCase):
    def test_gaussian_matches_analytic_complex_solution(self):
        # Разные размеры осей также проверяют порядок частот kx и ky.
        dx = 1e-4
        x = (np.arange(192) - 96) * dx
        y = (np.arange(128) - 64) * dx
        X, Y = np.meshgrid(x, y)
        amplitude = 1 + 0.5j
        field = amplitude * gaussian_field_2d(X, Y, BEAM_WAIST)
        rayleigh_range = np.pi * BEAM_WAIST**2 / WAVELENGTH
        for z in (0.0, 0.5, 1.0, 2.0):
            with self.subTest(z=z):
                q = 1 + 1j * z / rayleigh_range
                expected = amplitude / q * np.exp(
                    -(X**2 + Y**2) / (BEAM_WAIST**2 * q)
                )
                result = propagate_2d(field, dx, WAVELENGTH, z)
                self.assertEqual(result.shape, field.shape)
                self.assertTrue(np.iscomplexobj(result))
                np.testing.assert_allclose(result, expected, rtol=1e-9, atol=1e-11)

    def test_power_and_reverse_propagation_for_arbitrary_field(self):
        rng = np.random.default_rng(42)
        field = rng.normal(size=(48, 64)) + 1j * rng.normal(size=(48, 64))
        original = field.copy()
        dx = 20e-6
        for z in (0.0, 0.5, 2.0):
            with self.subTest(z=z):
                forward = propagate_2d(field, dx, WAVELENGTH, z)
                backward = propagate_2d(forward, dx, WAVELENGTH, -z)
                np.testing.assert_allclose(backward, field, atol=1e-12)
                power_ratio = intensity(forward).sum() / intensity(field).sum()
                self.assertAlmostEqual(power_ratio, 1.0, places=12)
                np.testing.assert_array_equal(field, original)

    def test_fourier_mode_has_expected_phase_on_rectangular_grid(self):
        ny, nx = 48, 64
        mx, my = 3, -5
        dx = 50e-6
        z = 0.2
        column, row = np.meshgrid(np.arange(nx), np.arange(ny))
        field = np.exp(2j * np.pi * (mx * column / nx + my * row / ny))
        fx, fy = mx / (nx * dx), my / (ny * dx)
        expected = field * np.exp(-1j * np.pi * WAVELENGTH * z * (fx**2 + fy**2))
        result = propagate_2d(field, dx, WAVELENGTH, z)
        np.testing.assert_allclose(result, expected, atol=1e-12)

    def test_invalid_inputs_are_rejected(self):
        invalid_fields = ([], [[]], 1.0, [1, 2], [[[1]]], [[np.nan]], [[np.inf]])
        for field in invalid_fields:
            with self.subTest(field=field), self.assertRaises(ValueError):
                propagate_2d(field, 1e-5, WAVELENGTH, 1.0)
        for name in ("dx", "wavelength", "z"):
            values = (np.inf, np.nan) if name == "z" else (0, -1, np.inf, np.nan)
            for value in values:
                params = {"dx": 1e-5, "wavelength": WAVELENGTH, "z": 1.0}
                params[name] = value
                with self.subTest(parameter=name, value=value), self.assertRaises(ValueError):
                    propagate_2d([[1, 2], [3, 4]], **params)


class ThinLens2DTests(unittest.TestCase):
    def setUp(self):
        x = np.linspace(-5e-3, 5e-3, 256, endpoint=False)
        self.dx = x[1] - x[0]
        self.X, self.Y = np.meshgrid(x, x)
        self.field = gaussian_field_2d(self.X, self.Y, BEAM_WAIST)

    def test_lens_preserves_pointwise_intensity_and_input(self):
        original = self.field.copy()
        for f in (0.3, -0.3):
            with self.subTest(f=f):
                result = thin_lens(self.field, self.X, WAVELENGTH, f, y=self.Y)
                np.testing.assert_allclose(intensity(result), intensity(self.field), atol=1e-15)
                np.testing.assert_array_equal(self.field, original)

    def test_complex_focusing_and_waist_near_274_mm(self):
        f = 0.3
        k = 2 * np.pi / WAVELENGTH
        rayleigh_range = np.pi * BEAM_WAIST**2 / WAVELENGTH
        focus = f / (1 + (f / rayleigh_range)**2)
        self.assertAlmostEqual(focus * 1e3, 274, delta=0.5)
        after_lens = thin_lens(self.field, self.X, WAVELENGTH, f, y=self.Y)
        radial_squared = self.X**2 + self.Y**2
        a = 1 / BEAM_WAIST**2 + 1j * k / (2 * f)
        initial_power = intensity(self.field).sum()
        measured_radii = {}
        for z in (0.0, 0.15, focus - 0.01, focus, focus + 0.01, 0.30, 0.60):
            with self.subTest(z=z):
                q = 1 + 2j * a * z / k
                expected = np.exp(-a * radial_squared / q) / q
                result = propagate_2d(after_lens, self.dx, WAVELENGTH, z)
                np.testing.assert_allclose(result, expected, rtol=1e-8, atol=1e-10)
                profile = intensity(result)
                self.assertAlmostEqual(profile.sum() / initial_power, 1.0, places=12)
                measured_radii[z] = np.sqrt(
                    2 * (profile * radial_squared).sum() / profile.sum()
                )
        expected_waist = BEAM_WAIST * f / np.sqrt(f**2 + rayleigh_range**2)
        self.assertAlmostEqual(measured_radii[focus], expected_waist, places=12)
        self.assertLess(measured_radii[focus], measured_radii[focus - 0.01])
        self.assertLess(measured_radii[focus], measured_radii[focus + 0.01])

    def test_invalid_coordinate_grids_are_rejected(self):
        for y in ([0], [[0]], np.full_like(self.Y, np.nan)):
            with self.subTest(shape=np.shape(y)), self.assertRaises(ValueError):
                thin_lens(self.field, self.X, WAVELENGTH, 0.3, y=y)
        with self.assertRaises(ValueError):
            thin_lens(self.field, self.X, WAVELENGTH, 0.3)


if __name__ == "__main__":
    unittest.main()
