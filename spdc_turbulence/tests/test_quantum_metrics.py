import unittest

import numpy as np
from scipy.constants import hbar

from src.biphoton_propagation import position_amplitude
from src.quantum_metrics import (
    analyze_pure_state, distribution_metrics, joint_probability, momentum_amplitude,
)


class QuantumMetricsTests(unittest.TestCase):
    def test_weighted_inference_ignores_impossible_idler_bins(self):
        signal, idler = np.array([0., 2., 4.]), np.array([-1., 0., 1., 2.])
        p = np.array([[0, 0, 0], [0, 3, 0], [2, 0, 2], [1, 0, 0]])
        stats = distribution_metrics(p, signal, idler)
        np.testing.assert_allclose(stats.marginal_s, [3/8, 3/8, 2/8])
        np.testing.assert_allclose(stats.marginal_i, [0, 3/8, 4/8, 1/8])
        self.assertTrue(np.isnan(stats.conditional_s_given_i[0]).all())
        np.testing.assert_allclose(stats.conditional_s_given_i[2], [.5, 0, .5])
        np.testing.assert_allclose(stats.conditional_variance, [np.nan, 0, 4, 0])
        self.assertAlmostEqual(stats.inference_variance, 2.)
        i, s = np.indices(p.shape)
        samples_s, samples_i = np.repeat(signal[s].ravel(), p.ravel()), np.repeat(idler[i].ravel(), p.ravel())
        self.assertAlmostEqual(stats.pearson, np.corrcoef(samples_s, samples_i)[0, 1])

    def test_complex_fft_inverts_stage9_on_even_and_odd_axes(self):
        rng = np.random.default_rng(7)
        psi = rng.normal(size=(7, 12)) + 1j * rng.normal(size=(7, 12))
        spectrum = momentum_amplitude(psi)
        np.testing.assert_allclose(position_amplitude(spectrum), psi, atol=2e-14)
        self.assertAlmostEqual(np.linalg.norm(spectrum), np.linalg.norm(psi))

    def test_gaussian_product_saturates_reid_bound_and_correlated_pair_violates_it(self):
        x = (np.arange(160) - 80) * .15e-3
        xs, xi = np.meshgrid(x, x)
        for sp, sm in ((1e-3, 1e-3), (2e-3, .5e-3)):
            psi = np.exp(-((xs + xi) / sp)**2 / 4 - ((xs - xi) / sm)**2 / 4)
            a = analyze_pure_state(psi, x)
            expected_k = (sp / sm + sm / sp) / 2
            self.assertAlmostEqual(a.schmidt_number, expected_k, places=9)
            self.assertAlmostEqual(a.epr_ratio, 1 / expected_k**2, places=9)
            self.assertAlmostEqual(a.momentum.pearson, -a.position.pearson, places=9)
            self.assertAlmostEqual(a.inference_variance_p / hbar**2 / a.momentum.inference_variance, 1.)

    def test_incoherent_average_is_taken_in_each_basis(self):
        x = np.arange(8)
        signal = np.ones(8)
        shifted = signal * np.exp(2j * np.pi * x / 8)
        a, b = np.outer(signal, signal), np.outer(signal, shifted)
        np.testing.assert_allclose(joint_probability(a), joint_probability(b))
        pa, pb = [joint_probability(momentum_amplitude(psi)) for psi in (a, b)]
        mixture = (pa + pb) / 2
        np.testing.assert_allclose(mixture[4, [4, 5]], [.5, .5])
        self.assertGreater(np.max(np.abs(pa - mixture)), .49)

    def test_local_phase_changes_witness_while_preserving_schmidt_number(self):
        x = (np.arange(128) - 64) / 8
        xs, xi = np.meshgrid(x, x)
        psi = np.exp(-((xs + xi) / 2)**2 / 4 - ((xs - xi) / .5)**2 / 4)
        screened = psi * np.exp(1j * (xs**2 + xi**2))
        b = analyze_pure_state(psi, x)
        a = analyze_pure_state(screened, x)
        np.testing.assert_allclose(joint_probability(psi), joint_probability(screened), atol=1e-14)
        self.assertAlmostEqual(a.schmidt_number, b.schmidt_number)
        self.assertGreater(a.epr_ratio, b.epr_ratio * 2)

    def test_invalid_masses_and_undefined_correlation(self):
        self.assertTrue(np.isnan(distribution_metrics([[0, 1], [0, 0]], [0, 1]).pearson))
        for p in ([[0]], [[-1]], [[np.nan]], [[1j]]):
            with self.assertRaises(ValueError):
                distribution_metrics(p, [0])
        with self.assertRaises(ValueError):
            joint_probability(np.zeros((2, 2)))
