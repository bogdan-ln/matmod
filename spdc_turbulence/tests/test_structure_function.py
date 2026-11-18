"""Проверки низких частот и структурной функции с конечным внешним масштабом."""

import unittest

import numpy as np

from src.turbulence import phase_screen, phase_structure_function, von_karman_structure_function


class StructureFunctionTests(unittest.TestCase):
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
