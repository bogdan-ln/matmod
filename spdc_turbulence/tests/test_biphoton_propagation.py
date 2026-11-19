import unittest

import numpy as np

from src.biphoton_propagation import (
    apply_common_lens, apply_common_screen, position_amplitude, propagate_biphoton,
)
from src.entanglement import schmidt_number
from src.optics import thin_lens
from src.propagation import propagate
from src.spdc_turbulence import coincidence_metrics


class BiphotonPropagationTests(unittest.TestCase):
    def test_centered_fft_returns_origin_for_flat_spectrum(self):
        for n in (7, 8):
            psi = position_amplitude(np.ones((n, n)) / n)
            expected = np.zeros_like(psi)
            expected[n // 2, n // 2] = 1.
            np.testing.assert_allclose(psi, expected, atol=1e-14)

    def test_optical_path_factors_into_two_distinct_single_photon_fields(self):
        n, dx, wavelength = 18, 10e-6, 810e-9
        x = (np.arange(n) - n // 2) * dx
        rng = np.random.default_rng(9)
        signal, idler = rng.normal(size=(2, n)) + 1j * rng.normal(size=(2, n))
        phase = rng.normal(size=n)

        def one_photon(field):
            incident = propagate(field, dx, wavelength, 0.015)
            at_lens = propagate(incident * np.exp(1j * phase), dx, wavelength, 0.01)
            return propagate(thin_lens(at_lens, x, wavelength, 0.05), dx, wavelength, 0.05)

        source = np.outer(idler, signal)
        incident = propagate_biphoton(source, dx, wavelength, 0.015)
        screened = apply_common_screen(incident, phase)
        after = propagate_biphoton(screened, dx, wavelength, 0.01)
        output = propagate_biphoton(apply_common_lens(after, x, wavelength, 0.05),
                                    dx, wavelength, 0.05)
        np.testing.assert_allclose(output, np.outer(one_photon(idler), one_photon(signal)), atol=1e-13)

    def test_focal_spot_preserves_sign_and_photon_axes(self):
        n, wavelength, focal = 32, 810e-9, .05
        dx = np.sqrt(wavelength * focal / n)
        x = (np.arange(n) - n // 2) * dx
        spectrum = np.zeros((n, n), dtype=complex)
        spectrum[n // 2 - 3, n // 2 + 5] = 1j
        source = position_amplitude(spectrum)
        phase = np.exp(2j * np.pi * (-3 * x[:, None] + 5 * x[None, :]) / (n * dx))
        np.testing.assert_allclose(source, 1j * phase / n, atol=1e-14)
        lens = apply_common_lens(source, x, wavelength, focal)
        detected = propagate_biphoton(lens, dx, wavelength, focal)
        np.testing.assert_allclose(abs(detected)**2, abs(spectrum)**2, atol=1e-14)

    def test_shared_screen_keeps_intensity_and_schmidt_number(self):
        psi = np.array([[1, 3j], [3j, -1]], dtype=complex)
        phase = np.array([0.4, -1.1])
        after = apply_common_screen(psi, phase)
        expected = np.array([[0.8, -0.7], [-0.7, -2.2]])
        np.testing.assert_allclose(after, psi * np.exp(1j * expected))
        np.testing.assert_allclose(abs(after)**2, abs(psi)**2)
        self.assertAlmostEqual(schmidt_number(after), schmidt_number(psi))

    def test_metrics_condition_on_idler_and_center_the_moments(self):
        x = np.array([-1., 0., 1.])
        p = np.array([[2., 0., 0.], [0., 1., 3.], [0., 0., 2.]]) / 8
        profile, width, rho = coincidence_metrics(p, x)
        np.testing.assert_allclose(profile, [0, .25, .75])
        self.assertAlmostEqual(width, np.sqrt(3) / 4)
        self.assertAlmostEqual(rho, 0.5 / np.sqrt(0.5 * (7 / 8 - (3 / 8)**2)))
