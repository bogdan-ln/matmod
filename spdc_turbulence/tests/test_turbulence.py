"""Спектральная нормировка экранов и физические свойства фазового преобразования."""

import unittest

import numpy as np

from src.config import BEAM_WAIST, WAVELENGTH
from src.gaussian_beam import gaussian_field_2d, intensity
from src.propagation import propagate_2d
from src.turbulence import apply_phase_screen, phase_screen


class PhaseScreenTests(unittest.TestCase):
    def test_real_zero_mean_screen_is_reproducible(self):
        first = phase_screen(128, 10e-3 / 128, 1e-3, 50e-3, seed=42)
        second = phase_screen(128, 10e-3 / 128, 1e-3, 50e-3, seed=42)
        other = phase_screen(128, 10e-3 / 128, 1e-3, 50e-3, seed=43)
        self.assertEqual(first.shape, (128, 128))
        self.assertTrue(np.isrealobj(first))
        self.assertTrue(np.all(np.isfinite(first)))
        self.assertAlmostEqual(first.mean(), 0, places=13)
        self.assertGreater(first.std(), 0)
        np.testing.assert_array_equal(first, second)
        self.assertFalse(np.allclose(first, other))

    def test_odd_grid_and_global_rng_are_supported(self):
        before = np.random.get_state()
        result = phase_screen(65, 10e-3 / 65, 1e-3, 50e-3, seed=7)
        after = np.random.get_state()
        self.assertEqual(result.shape, (65, 65))
        self.assertAlmostEqual(result.mean(), 0, places=13)
        self.assertEqual(before[0], after[0])
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])

    def test_phase_amplitude_scales_with_fried_radius(self):
        reference = phase_screen(64, 10e-3 / 64, 1e-3, 50e-3, seed=42)
        for r0 in (5e-3, 0.25e-3):
            with self.subTest(r0=r0):
                result = phase_screen(64, 10e-3 / 64, r0, 50e-3, seed=42)
                expected = reference * (1e-3 / r0)**(5 / 6)
                np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)

    def test_ensemble_periodogram_matches_von_karman_psd(self):
        # Независимые экраны проверяют амплитуду и форму PSD, включая df².
        # Ожидание для коэффициента ряда: E[|FFT(phi)/N²|²] = PSD * df².
        r0, L0 = 1e-3, 50e-3
        for N in (32, 65):
            dx = 10e-3 / N
            delta_f = 1 / (N * dx)
            fx, fy = np.meshgrid(np.fft.fftfreq(N, d=dx), np.fft.fftfreq(N, d=dx))
            radius = np.hypot(fx, fy)
            expected = (
                0.023 * r0**(-5 / 3)
                * (radius**2 + 1 / L0**2)**(-11 / 6) * delta_f**2
            )
            averaged_power = np.zeros((N, N))
            for seed in range(64):
                phase = phase_screen(N, dx, r0, L0, seed=seed)
                averaged_power += np.abs(np.fft.fft2(phase) / N**2)**2 / 64
            for low, high in ((0, 2), (2, 5), (5, N)):
                mask = (radius > low * delta_f) & (radius <= high * delta_f)
                ratio = np.mean(averaged_power[mask] / expected[mask])
                with self.subTest(N=N, band=(low, high)):
                    self.assertAlmostEqual(ratio, 1.0, delta=0.15)

    def test_phase_is_spatially_correlated(self):
        phase = phase_screen(128, 10e-3 / 128, 1e-3, 50e-3, seed=42)
        for axis in (0, 1):
            neighbor_difference = np.mean((phase - np.roll(phase, 1, axis=axis))**2)
            distant_difference = np.mean((phase - np.roll(phase, 32, axis=axis))**2)
            self.assertLess(neighbor_difference, 0.1 * distant_difference)

    def test_invalid_parameters_are_rejected(self):
        for N in (0, 1, -1, 32.0, True, np.nan):
            with self.subTest(N=N), self.assertRaises(ValueError):
                phase_screen(N, 1e-5, 1e-3, 50e-3)
        for name in ("dx", "r0", "L0"):
            for value in (0, -1, np.inf, np.nan):
                params = {"N": 32, "dx": 1e-5, "r0": 1e-3, "L0": 50e-3}
                params[name] = value
                with self.subTest(parameter=name, value=value), self.assertRaises(ValueError):
                    phase_screen(**params)


class ApplyPhaseScreenTests(unittest.TestCase):
    def test_intensity_input_arrays_and_propagated_power_are_preserved(self):
        N = 128
        dx = 10e-3 / N
        x = (np.arange(N) - N // 2) * dx
        X, Y = np.meshgrid(x, x)
        field = (1 + 0.5j) * gaussian_field_2d(X, Y, BEAM_WAIST)
        original = field.copy()
        initial_intensity = intensity(field)
        for r0 in (5e-3, 1e-3, 0.25e-3):
            with self.subTest(r0=r0):
                phase = phase_screen(N, dx, r0, 50e-3, seed=42)
                original_phase = phase.copy()
                result = apply_phase_screen(field, phase)
                np.testing.assert_allclose(intensity(result), initial_intensity, atol=1e-15)
                np.testing.assert_array_equal(field, original)
                np.testing.assert_array_equal(phase, original_phase)
                restored = apply_phase_screen(result, -phase)
                np.testing.assert_allclose(restored, field, atol=1e-15)
                propagated = propagate_2d(result, dx, WAVELENGTH, 0.5)
                power_ratio = intensity(propagated).sum() / initial_intensity.sum()
                self.assertAlmostEqual(power_ratio, 1.0, places=12)

    def test_constant_phase_does_not_change_propagated_intensity(self):
        rng = np.random.default_rng(42)
        field = rng.normal(size=(32, 48)) + 1j * rng.normal(size=(32, 48))
        phased = apply_phase_screen(field, np.full(field.shape, 1.7))
        reference = propagate_2d(field, 20e-6, WAVELENGTH, 0.5)
        result = propagate_2d(phased, 20e-6, WAVELENGTH, 0.5)
        np.testing.assert_allclose(intensity(result), intensity(reference), rtol=1e-12, atol=1e-12)

    def test_invalid_fields_and_phases_are_rejected(self):
        invalid_pairs = (
            ([], []), ([[]], [[]]), (1.0, 0.0), ([1, 2], [0, 0]),
            ([[1]], [[0, 1]]), ([[np.nan]], [[0]]), ([[1]], [[np.inf]]),
            ([[1]], [[1j]]),
        )
        for field, phase in invalid_pairs:
            with self.subTest(field=field, phase=phase), self.assertRaises(ValueError):
                apply_phase_screen(field, phase)


if __name__ == "__main__":
    unittest.main()
