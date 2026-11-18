import unittest

import numpy as np

from src.entanglement import schmidt_number
from src.spdc import biphoton_amplitude


class BiphotonTests(unittest.TestCase):
    def test_anticorrelated_pure_state(self):
        q = np.linspace(-50_000, 50_000, 256)
        qs, qi = np.meshgrid(q, q)
        psi = biphoton_amplitude(qs, qi, 2000, 30_000)
        probability = np.abs(psi)**2
        self.assertAlmostEqual(probability.sum(), 1)
        # Дисперсии двух главных направлений чувствительны к знаку корреляции.
        for coordinate, width in ((qs + qi, 2000), (qs - qi, 30_000)):
            variance = np.sum(probability * coordinate**2)
            self.assertAlmostEqual(np.sqrt(variance) / width, 1, delta=0.01)
        self.assertAlmostEqual(schmidt_number(psi), (15 + 1 / 15) / 2, delta=0.03)

    def test_equal_widths_give_product_state(self):
        q = np.linspace(-10_000, 10_000, 100)
        qs, qi = np.meshgrid(q, q)
        self.assertAlmostEqual(schmidt_number(biphoton_amplitude(qs, qi, 2000, 2000)), 1)

    def test_phases_affect_entanglement_even_with_identical_probabilities(self):
        product = np.ones((2, 2), dtype=complex)
        entangled = np.array([[1, 1j], [1j, 1]])
        self.assertAlmostEqual(schmidt_number(product), 1)
        self.assertAlmostEqual(schmidt_number(3j * entangled), 2)
        with self.assertRaises(ValueError):
            schmidt_number(np.zeros_like(product))
