import unittest
from calibration import reliability_bins, expected_calibration_error


class CalibrationTests(unittest.TestCase):
    def test_perfect(self):
        self.assertEqual(expected_calibration_error([0, 1], [0, 1], 2), 0)

    def test_known_error(self):
        self.assertAlmostEqual(expected_calibration_error([0, 1], [.2, .8], 2), .2)

    def test_boundaries(self):
        bins = reliability_bins([0, 1, 1], [0, .5, 1], 2)
        self.assertEqual([b.count for b in bins], [1, 2])
        self.assertEqual(bins[1].mean_probability, .75)
        self.assertEqual(bins[1].observed_fraction, 1)

    def test_empty_bins(self):
        bins = reliability_bins([1], [1], 4)
        self.assertEqual([b.count for b in bins], [0, 0, 0, 1])
        self.assertIsNone(bins[0].observed_fraction)

    def test_invalid_bins(self):
        for value in (0, -1, 2.5, True, 1001):
            with self.assertRaises(ValueError):
                reliability_bins([1], [.9], value)

    def test_weighting(self):
        # Three predictions in the lower bin, one in the upper bin.
        self.assertAlmostEqual(expected_calibration_error([0, 0, 0, 1], [.2, .2, .2, .6], 2), .25)
