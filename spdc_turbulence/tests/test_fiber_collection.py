import unittest

import numpy as np
from scipy.special import jv, kve

from experiments.step11_fiber_collection import CircularCollection
from src.fiber_coupling import aperture_weights, disk_weights, joint_collection, pair_overlaps, registration
from src.fiber_modes import StepIndexFiber, guided_modes, guided_roots
from src.optics import thin_lens
from src.propagation import propagate_2d


class FiberCollectionTests(unittest.TestCase):
    def test_lp_cutoffs_boundary_matching_and_degeneracies(self):
        for na, count in ((.010, 1), (.017, 3), (.025, 6), (.032, 10)):
            fiber = StepIndexFiber(25e-6, na, 810e-9)
            roots = guided_roots(fiber.v)
            self.assertEqual(sum(1 if ell == 0 else 2 for ell, _, _ in roots), count)
            self.assertAlmostEqual(np.sin(fiber.acceptance_angle), na)
            for ell, u, w in roots:
                self.assertAlmostEqual(u**2 + w**2, fiber.v**2)
                self.assertAlmostEqual(u*jv(ell-1, u)/jv(ell, u), -w*kve(ell-1, w)/kve(ell, w), places=9)
        x = (np.arange(128)-64)*2e-6
        modes = guided_modes(fiber, x)
        np.testing.assert_allclose(modes.T @ modes, np.eye(count), atol=1e-13)

    def test_overlaps_include_both_conjugates_and_incoherent_mode_sum(self):
        rng = np.random.default_rng(11)
        a, b = [np.linalg.qr(rng.normal(size=(n,n)) + 1j*rng.normal(size=(n,n)))[0]
                for n in (5, 4)]
        psi = (np.outer(b[:, 0], a[:, 0]) - np.outer(b[:, 1], a[:, 1]))/np.sqrt(2)
        c = pair_overlaps(psi, a[:, :2], b[:, :2])
        np.testing.assert_allclose(c, np.diag([1., -1.])/np.sqrt(2), atol=1e-14)
        self.assertAlmostEqual(joint_collection(psi, a[:, :1], b[:, :1]), .5)
        self.assertAlmostEqual(joint_collection(psi, a, b), 1.)
        single_click, coincidence = registration(1., 1., 1.)
        self.assertAlmostEqual(single_click, .75)
        self.assertAlmostEqual(coincidence, .5)

    def test_fractional_apertures_and_disk_area(self):
        x = np.arange(-40., 41.)
        np.testing.assert_allclose(aperture_weights(x, [.3], 2.1).sum(), 4.2)
        prev = np.zeros((len(x), len(x)))
        for r in (0, 1.75, 3.25, 7.5):
            weights = disk_weights(x, r, (.21, -.37))
            self.assertTrue((weights >= prev-1e-14).all())
            self.assertAlmostEqual(weights.sum(), np.pi*r*r, delta=.005)
            prev = weights

    def test_adjoint_mode_matches_explicit_forward_propagation(self):
        n = 64
        model = CircularCollection(n, .25, 25e-6, [.01])
        setup = model.setup
        rng = np.random.default_rng(1)
        # Однофотонная проверка знаков фаз на несепарабельном 2D-экране.
        spectrum = rng.normal(size=(n,n)) + 1j*rng.normal(size=(n,n))
        spectrum /= np.linalg.norm(spectrum)
        phase = rng.normal(size=(n,n))
        wave = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(spectrum), norm="ortho"))
        wave = propagate_2d(wave, setup.dx, setup.wavelength, setup.to_screen) * np.exp(1j*phase)
        wave = propagate_2d(wave, setup.dx, setup.wavelength, setup.to_lens)
        X, Y = np.meshgrid(setup.x, setup.x)
        wave = thin_lens(wave, X, setup.wavelength, setup.focal, y=Y)
        wave = propagate_2d(wave, setup.dx, setup.wavelength, setup.focal)
        measured = np.vdot(model.modes[.01][:,0], wave.ravel())
        back = model.backwards(model.incident[.01], phase)
        self.assertAlmostEqual(abs(measured), abs(np.vdot(back[:,0], spectrum.ravel())), places=12)
        # Сечение источника q_Ay = q_By = 0 воспроизводит комплексную модель этапа 8.
        iy = n//2
        cut = model.source[iy*n:(iy+1)*n, iy*n:(iy+1)*n].toarray()
        valid = abs(setup.q[:,None] + setup.q) < 6/setup.waist
        np.testing.assert_allclose((cut/cut[iy,iy])[valid],
                                   (setup.psi_q/setup.psi_q[iy,iy])[valid], atol=1e-12)
