import unittest

import numpy as np

from experiments.step12_parameter_sweep import (
    ScanningReceivers,
    Settings,
    epr_estimates,
    image_plane_variance,
    quantum_sample,
)
from src.quantum_metrics import distribution_metrics, momentum_amplitude
from src.statistics import bootstrap_weights, fedorov_statistics, inference_moments, inference_variance


class SweepTests(unittest.TestCase):
    def test_kolmogorov_sweep_and_common_screen(self):
        cfg = Settings(outer_scale_m=None)
        setup = cfg.setup(64)
        np.testing.assert_array_equal(cfg.screen(setup, 0), np.zeros((64, 64)))
        screen = cfg.screen(setup, 1)
        seed = np.random.SeedSequence([cfg.seed, 1])
        np.testing.assert_array_equal(screen, setup.screen_map(seed))
        self.assertFalse(np.allclose(screen, Settings().screen(setup, 1)))

    def test_ensemble_inference_variance_and_paired_bootstrap(self):
        x = np.arange(-3, 4, dtype=float)
        rng = np.random.default_rng(3)
        ps = rng.uniform(size=(5, 7, 7))
        ps /= ps.sum(axis=(1, 2), keepdims=True)
        moments = np.mean([inference_moments(p, x) for p in ps], axis=0)
        self.assertAlmostEqual(
            inference_variance(moments), distribution_metrics(ps.mean(axis=0), x).inference_variance
        )
        # Changing the screen weights changes each width, but both scans
        # share the same shape within every realization.
        scans = np.stack([ps[:, 3], 0.17 * ps[:, 3]], axis=1)
        weights = bootstrap_weights(5, 100, 18)
        np.testing.assert_allclose(fedorov_statistics(x, scans, weights)[2:], 1.0)
        self.assertGreater(np.max(weights.std(axis=0)), 0.0)

    def test_measurement_map_and_absolute_coincidence(self):
        cfg = Settings(na=0.01, fiber_grid=64, scan_limit_m=50e-6, detector_a=0.6, detector_b=0.4)
        model = cfg.collection()
        centers = np.linspace(-cfg.scan_limit_m, cfg.scan_limit_m, 5)
        receivers = ScanningReceivers(model, cfg, centers)
        phase = np.sin(model.screen_x[:, None] / 35e-6) + np.cos(model.screen_x[None, :] / 70e-6)
        fiber, ideal, m = receivers.measure(phase)
        p = model.centered(cfg.na, phase)[-1]
        self.assertAlmostEqual(m[2, 2], 0.5 * 0.6 * 0.4 * p)
        np.testing.assert_allclose(m[2], fiber[1])
        np.testing.assert_allclose(m, m.T, atol=1e-15)
        self.assertLessEqual(ideal[1].max(), ideal[0].max())

    def test_screen_image_and_fourier_planes_for_reid_witness(self):
        cfg = Settings()
        s = cfg.setup(128)
        line = cfg.screen(s, 1)[len(s.x) // 2]
        modulated = s.modulate(line, 1.2)
        var_x = distribution_metrics(abs(modulated) ** 2, s.x).inference_variance
        var_q = distribution_metrics(abs(momentum_amplitude(modulated)) ** 2, s.q).inference_variance
        moments, _ = quantum_sample(s, line, 1.2)
        near = image_plane_variance(s)
        self.assertAlmostEqual(near / var_x, 1.0)
        self.assertAlmostEqual(epr_estimates(moments, s, near)[0] / (4 * var_x * var_q), 1.0)

    def test_telescope_and_detuned_source(self):
        cfg = Settings(theta_deg=28.82, na=0.01)
        model = cfg.collection(n=96, scale=1.5)
        s = model.setup
        np.testing.assert_allclose(model.screen_x, 1.5 * s.x)
        np.testing.assert_allclose(model.x, s.x * cfg.relay_f2_m / cfg.relay_f1_m / 1.5)
        self.assertAlmostEqual(s.theta, np.radians(28.82))
        n = len(s.x)
        mid = n // 2
        cut = model.source[mid * n : (mid + 1) * n, mid * n : (mid + 1) * n].toarray()
        keep = abs(s.q[:, None] + s.q) < 6 / s.waist
        np.testing.assert_allclose(
            (cut / cut[mid, mid])[keep], (s.psi_q / s.psi_q[mid, mid])[keep], rtol=1e-10
        )
        np.testing.assert_allclose(Settings(r0_m=[None, 0.002, 0.001]).strengths(0.001), [0, 0.5, 1])
