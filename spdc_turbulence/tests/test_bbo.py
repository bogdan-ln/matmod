import unittest

import numpy as np
from scipy.integrate import quad

from src.bbo import n_effective, n_extraordinary, n_ordinary, phase_matching_angle
from src.spdc import biphoton_amplitude_bbo, phase_mismatch


class BBOTests(unittest.TestCase):
    def test_sellmeier_and_collinear_matching(self):
        pump = 405e-9
        np.testing.assert_allclose(
            [n_ordinary(pump), n_extraordinary(pump), n_ordinary(2 * pump)],
            [1.6919, 1.5671, 1.6603], rtol=0, atol=5e-5,
        )
        self.assertAlmostEqual(n_effective(pump, 0), n_ordinary(pump))
        self.assertAlmostEqual(n_effective(pump, np.pi / 2), n_extraordinary(pump))
        theta = phase_matching_angle(pump)
        self.assertAlmostEqual(np.degrees(theta), 28.8, delta=0.05)
        kp = 2 * np.pi * n_effective(pump, theta) / pump
        k = 2 * np.pi * n_ordinary(2 * pump) / (2 * pump)
        self.assertLess(abs(phase_mismatch(0., 0., kp, k, k)), 1e-6)

    def test_matched_paraxial_mismatch_depends_on_difference(self):
        qs, qi = np.meshgrid([-2000., 0., 6000.], [-9000., 0., 6000.])
        k = 1.3e7
        np.testing.assert_allclose(phase_mismatch(qs, qi, 2 * k, k, k),
                                   (qs - qi)**2 / (4 * k), atol=1e-14)
        self.assertEqual(phase_mismatch(0., 0., 2 * k + 125, k, k), 125)

    def test_normalized_amplitude_matches_integrated_crystal_phase(self):
        # Сетка охватывает центр, первый нуль и боковой лепесток sinc.
        k, L, wp = 1.3e7, 0.005, 0.0005
        first_zero = np.sqrt(2 * np.pi * k / L)
        q = np.array([0., first_zero, 1.2 * first_zero])
        qs, qi = np.meshgrid(q, -q)
        psi = biphoton_amplitude_bbo(qs, qi, wp, L, 2*k, k, k)
        self.assertAlmostEqual(np.sum(np.abs(psi)**2), 1.)
        for i, s in np.ndindex(psi.shape):
            mismatch = (qs[i, s] - qi[i, s])**2 / (4 * k)
            real = quad(lambda z: np.cos(z * mismatch), 0, L)[0]
            imag = quad(lambda z: np.sin(z * mismatch), 0, L)[0]
            pump = np.exp(-(wp * (qs[i, s] + qi[i, s]))**2 / 4)
            self.assertAlmostEqual(psi[i, s] / psi[0, 0], pump * complex(real, imag) / L)
