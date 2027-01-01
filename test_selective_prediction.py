import unittest
from selective_prediction import risk_coverage


class SelectiveTests(unittest.TestCase):
    def test_known_tradeoff(self):
        full, part, none = risk_coverage([0, 1, 0], [.1, .8, .6], [.5, .8, 1])
        self.assertEqual(full.coverage, 1)
        self.assertAlmostEqual(full.risk, 1 / 3)
        self.assertAlmostEqual(part.coverage, 2 / 3)
        self.assertEqual(part.risk, 0)
        self.assertEqual(none.coverage, 0)
        self.assertIsNone(none.risk)

    def test_confidence_not_correctness(self):
        r = risk_coverage([0, 1], [1, 0], [1])[0]
        self.assertEqual(r.risk, 1)
        self.assertEqual(r.coverage, 1)

    def test_boundary_and_ties(self):
        r = risk_coverage([1, 0], [.5, .5], [.5])[0]
        self.assertEqual(r.errors, 1)

    def test_invalid(self):
        for levels in ([], [.49], [1.01], [float("nan")]):
            with self.assertRaises(ValueError):
                risk_coverage([1], [.7], levels)
