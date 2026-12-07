"""Проверки низких частот и структурных функций фазовых экранов."""

import unittest

import numpy as np

from src.turbulence import (
    kolmogorov_structure_function, phase_psd, phase_screen,
    phase_structure_function, von_karman_structure_function,
)


class StructureFunctionTests(unittest.TestCase):
    def test_kolmogorov_psd_and_piston_on_fft_grid(self):
        n, dx, r0 = 65, 1e-4, 1e-3
        frequencies = np.array([0., 10., 20., 100.])
        with np.errstate(divide="raise", invalid="raise"):
            density = phase_psd(frequencies**2, r0, None)
            screen = phase_screen(n, dx, r0, None, seed=7)
        self.assertEqual(density[0], 0.)
        np.testing.assert_allclose(density[1:], 0.023 * r0**(-5/3) * frequencies[1:]**(-11/3))
        # При одном seed и без субгармоник сравниваем с пределом большого L0.
        np.testing.assert_allclose(screen, phase_screen(n, dx, r0, 1e6, seed=7), atol=1e-12)
        self.assertAlmostEqual(screen.mean(), 0., places=12)

    def test_kolmogorov_increments_follow_five_thirds_law(self):
        n, dx, r0 = 96, 1e-4, 1e-3
        shifts = np.array([3, 5, 9])
        estimates = []
        for seed in range(128):
            screen = phase_screen(n, dx, r0, None, seed=seed, subharmonics=3)
            estimates.append(phase_structure_function(screen, shifts))
        reference = 6.88 * (shifts * dx / r0)**(5 / 3)
        np.testing.assert_allclose(kolmogorov_structure_function(shifts * dx, r0), reference)
        np.testing.assert_allclose(np.mean(estimates, axis=0), reference, rtol=0.10)
        scaled = phase_screen(n, dx, 2 * r0, None, seed=seed, subharmonics=3)
        np.testing.assert_allclose(scaled, screen * 2**(-5 / 6), atol=1e-12)
        self.assertAlmostEqual(scaled.mean(), 0., places=12)

    def test_linear_phase_has_expected_structure_without_boundary_wrap(self):
        X, Y = np.meshgrid(np.arange(32), np.arange(32))
        phase = 2 * X + 3 * Y
        shifts = np.array([1, 3, 8])
        np.testing.assert_allclose(phase_structure_function(phase, shifts), (2**2 + 3**2) / 2 * shifts**2)

    def test_von_karman_zero_saturation_and_kolmogorov_limit(self):
        r0, L0 = 1e-3, 50e-3
        result = von_karman_structure_function([0, 1.0], r0, L0)
        self.assertEqual(result[0], 0)
        expected_saturation = 2 * (6 * np.pi / 5) * 0.023 * (L0 / r0)**(5 / 3)
        self.assertAlmostEqual(result[1], expected_saturation, places=10)
        rho = np.array([0.1e-3, 0.5e-3, 1e-3])
        limit = von_karman_structure_function(rho, r0, 1e3)
        np.testing.assert_allclose(limit, 6.88 * (rho / r0)**(5 / 3), rtol=0.02)

    def test_subharmonics_improve_ensemble_structure_on_beam_scales(self):
        N, dx, r0, L0 = 128, 10e-3 / 128, 1e-3, 50e-3
        shifts = np.array([4, 8, 12])
        basic, corrected = [], []
        for seed in range(128):
            basic.append(phase_structure_function(phase_screen(N, dx, r0, L0, seed=seed), shifts))
            corrected.append(phase_structure_function(
                phase_screen(N, dx, r0, L0, seed=seed, subharmonics=3), shifts,
            ))
        reference = von_karman_structure_function(shifts * dx, r0, L0)
        basic_error = np.mean(np.abs(np.mean(basic, axis=0) / reference - 1))
        corrected_error = np.mean(np.abs(np.mean(corrected, axis=0) / reference - 1))
        self.assertLess(corrected_error, basic_error)
        self.assertLess(corrected_error, 0.15)

    def test_subharmonics_are_reproducible_real_and_keep_tilt(self):
        first = phase_screen(65, 1e-4, 1e-3, 50e-3, seed=42, subharmonics=3)
        second = phase_screen(65, 1e-4, 1e-3, 50e-3, seed=42, subharmonics=3)
        np.testing.assert_array_equal(first, second)
        self.assertTrue(np.isrealobj(first))
        self.assertAlmostEqual(first.mean(), 0, places=12)
        self.assertGreater(np.mean(np.diff(first, axis=1))**2 + np.mean(np.diff(first, axis=0))**2, 0)
        for levels in (-1, 1.5, True):
            with self.subTest(levels=levels), self.assertRaises(ValueError):
                phase_screen(32, 1e-4, 1e-3, 50e-3, subharmonics=levels)


if __name__ == "__main__":
    unittest.main()
