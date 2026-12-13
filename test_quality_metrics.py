import unittest

from quality_metrics import split_counts


class Counts(unittest.TestCase):
    def test_boundaries(self):
        for tokens, think, expected in [
            ([], True, (0, 0)), ([10, 2, 11, 3, 4], True, (3, 2)),
            ([10, 2], True, (2, 0)), ([3, 4], False, (0, 2)),
        ]:
            self.assertEqual(split_counts(tokens, {"think_end": 11}, think), expected)
