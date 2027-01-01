import unittest
from subgroup_metrics import subgroup_report


class SubgroupTests(unittest.TestCase):
    def test_aggregate_can_hide_failure(self):
        a, b = subgroup_report([0, 1, 0, 1], [.1, .9, .9, .1], ["A", "A", "B", "B"])
        self.assertEqual((a.group, a.support, a.positives, a.accuracy), ("A", 2, 1, 1))
        self.assertEqual((b.group, b.support, b.positives, b.accuracy), ("B", 2, 1, 0))
        self.assertAlmostEqual(a.brier, .01)
        self.assertAlmostEqual(b.brier, .81)

    def test_single_class(self):
        a, b = subgroup_report([0, 1], [.1, .9], ["only-neg", "only-pos"])
        self.assertIsNone(a.recall)
        self.assertIsNone(a.precision)
        self.assertEqual(b.recall, 1)

    def test_group_order_and_threshold(self):
        b, a = subgroup_report([0, 1, 1], [.5, .5, .5], iter(["B", "A", "B"]), .6)
        self.assertEqual((b.group, a.group), ("B", "A"))
        self.assertEqual(b.accuracy, .5)
        self.assertEqual(a.accuracy, 0)

    def test_invalid(self):
        for groups in ([], ["x", "y"], [None], [" "]):
            with self.assertRaises(ValueError):
                subgroup_report([1], [.5], groups)
