import math
import unittest
from drift import histogram_fractions, histogram_total_variation


class DriftTests(unittest.TestCase):
    def test_same_distribution(self):
        self.assertEqual(histogram_total_variation([0, 1], [0, 1, 0, 1], [.5]), 0)

    def test_disjoint(self):
        self.assertEqual(histogram_total_variation([0, 0], [1, 1], [.5]), 1)

    def test_partial(self):
        self.assertAlmostEqual(histogram_total_variation([0, 0, 1, 1], [0, 1, 1, 1], [.5]), .25)

    def test_edges_and_tails(self):
        self.assertEqual(histogram_fractions([-1, 0, 1, 2], [0, 1]), [.25, .25, .5])

    def test_symmetric_and_iterable_edges(self):
        a, b = [0, 0, 1], [0, 1, 1]
        self.assertEqual(histogram_total_variation(a, b, iter([.5])),
                         histogram_total_variation(b, a, [.5]))

    def test_invalid(self):
        for values, edges in [([], [0]), ([1], []), ([1], [0, 0]), ([1], [1, 0]),
                              ([math.nan], [0]), ([1], [math.inf])]:
            with self.assertRaises(ValueError):
                histogram_fractions(values, edges)
