import math
import unittest
from split_checks import validate_chronological_split, validate_group_disjoint


class SplitTests(unittest.TestCase):
    def test_ordered(self):
        validate_chronological_split([("b", 2), ("a", 1)], [("c", 3)])
        validate_chronological_split([("a", 1), ("b", 1)], [("c", 2)])

    def test_boundary(self):
        for start in (1, 2):
            with self.assertRaisesRegex(ValueError, "strictly"):
                validate_chronological_split([("a", 2)], [("b", start)])

    def test_overlap_and_duplicates(self):
        for train, test in [
            ([("a", 1)], [("a", 2)]),
            ([("a", 1), ("a", 2)], [("b", 3)]),
            ([("a", 1)], [("b", 2), ("b", 3)]),
        ]:
            with self.assertRaises(ValueError):
                validate_chronological_split(train, test)

    def test_empty_missing_nonfinite(self):
        for train in ([], [(None, 1)], [("a", math.nan)], [("a", math.inf)]):
            with self.assertRaises(ValueError):
                validate_chronological_split(train, [("b", 3)])

    def test_group_disjoint(self):
        validate_group_disjoint(["machine-A", "machine-A"], ["machine-B"])
        for left, right in [(["a"], ["a"]), ([], ["b"]), ([None], ["b"])]:
            with self.assertRaises(ValueError):
                validate_group_disjoint(left, right)
