import unittest
from paired_bootstrap import paired_group_bootstrap


class BootstrapTests(unittest.TestCase):
    def test_constant_difference(self):
        r = paired_group_bootstrap([2, 3, 4], [1, 2, 3], ["a", "a", "b"], n_resamples=100)
        self.assertEqual((r.mean_difference, r.lower, r.upper), (1, 1, 1))
        self.assertEqual(r.groups, 2)

    def test_group_weighted_draws(self):
        r = paired_group_bootstrap([0, 0, 3], [0, 0, 0], ["a", "a", "b"], n_resamples=500)
        self.assertEqual(r.mean_difference, 1)
        self.assertAlmostEqual(r.lower, 0)
        self.assertAlmostEqual(r.upper, 3)

    def test_reproducible_and_reverse(self):
        a, b, g = [0, .5, 1], [1, 0, .5], ["a", "b", "b"]
        r = paired_group_bootstrap(a, b, g, seed=41, n_resamples=300)
        self.assertEqual(r, paired_group_bootstrap(a, b, g, seed=41, n_resamples=300))
        rev = paired_group_bootstrap(b, a, g, seed=41, n_resamples=300)
        self.assertAlmostEqual(r.lower, -rev.upper)
        self.assertAlmostEqual(r.upper, -rev.lower)

    def test_invalid(self):
        for a, b, g in [([], [], []), ([1], [1], ["a"]),
                         ([1, 2], [1], ["a", "b"]),
                         ([1, float("nan")], [0, 0], ["a", "b"])]:
            with self.assertRaises(ValueError):
                paired_group_bootstrap(a, b, g)
        for kwargs in ({"confidence": 1}, {"n_resamples": 1}, {"seed": None}):
            with self.assertRaises(ValueError):
                paired_group_bootstrap([1, 2], [0, 0], ["a", "b"], **kwargs)
