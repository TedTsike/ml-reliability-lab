import math
import unittest
from probability_metrics import brier_score, binary_log_loss


class ProbabilityTests(unittest.TestCase):
    def test_perfect(self):
        self.assertEqual(brier_score([0, 1], [0, 1]), 0)
        self.assertEqual(binary_log_loss([0, 1], [0, 1]), 0)

    def test_half(self):
        self.assertEqual(brier_score([0, 1], [.5, .5]), .25)
        self.assertAlmostEqual(binary_log_loss([0, 1], [.5, .5]), math.log(2))

    def test_confident_wrong(self):
        self.assertEqual(brier_score([0, 1], [1, 0]), 1)
        self.assertAlmostEqual(binary_log_loss([0, 1], [1, 0], .01), -math.log(.01))

    def test_invalid(self):
        for y, p in [([], []), ([0], [0, 1]), ([2], [.5]), ([0], [-1]),
                     ([0], [math.nan]), ([0], [math.inf]), ([1], [1.1])]:
            with self.assertRaises(ValueError):
                brier_score(y, p)
            with self.assertRaises(ValueError):
                binary_log_loss(y, p)
        for eps in (0, .5, math.nan):
            with self.assertRaises(ValueError):
                binary_log_loss([1], [.5], eps)
