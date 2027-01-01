import unittest
from thresholds import threshold_report


class ThresholdTests(unittest.TestCase):
    def test_confusion_counts_and_rates(self):
        r = threshold_report([0, 0, 1, 1], [.1, .7, .6, .9], [.5])[0]
        self.assertEqual((r.tp, r.fp, r.tn, r.fn), (2, 1, 1, 0))
        self.assertAlmostEqual(r.precision, 2 / 3)
        self.assertEqual(r.recall, 1)
        self.assertEqual(r.specificity, .5)
        self.assertEqual(r.f1, .8)
        self.assertEqual(r.accuracy, .75)
        self.assertEqual(r.balanced_accuracy, .75)

    def test_boundary_and_order(self):
        hi, lo = threshold_report([0, 1], [0, .5], [.5, 0])
        self.assertEqual((hi.tp, hi.tn), (1, 1))
        self.assertEqual((lo.tp, lo.fp), (1, 1))

    def test_undefined_metrics(self):
        r = threshold_report([0, 0], [.1, .2], [.5])[0]
        self.assertIsNone(r.precision)
        self.assertIsNone(r.recall)
        self.assertIsNone(r.f1)
        self.assertIsNone(r.balanced_accuracy)
        self.assertEqual(r.specificity, 1)

    def test_invalid(self):
        for values in ([], [-.1], [1.1], [float("nan")]):
            with self.assertRaises(ValueError):
                threshold_report([0, 1], [.2, .8], values)
        with self.assertRaises(ValueError):
            threshold_report([0], [.2, .8], [.5])
