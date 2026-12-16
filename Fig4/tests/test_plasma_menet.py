"""Small-sample inference checks for the plasma/MEnet analysis."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from assess_plasma_menet import exact_pair


class ExactRankTests(unittest.TestCase):
    def test_perfect_five_case_correlation_is_not_zero_p(self):
        result = exact_pair([1, 2, 3, 4, 5], [10, 20, 30, 40, 50])
        self.assertAlmostEqual(result[0], 1)
        self.assertAlmostEqual(result[1], 2 / 120)
        self.assertEqual(len(result[4]), 120)

    def test_negative_perfect_correlation_uses_two_tails(self):
        result = exact_pair([1, 2, 3, 4, 5], [50, 40, 30, 20, 10])
        self.assertAlmostEqual(result[0], -1)
        self.assertAlmostEqual(result[1], 2 / 120)
        self.assertAlmostEqual(result[2], -1)
        self.assertAlmostEqual(result[3], -1)

    def test_one_adjacent_swap_has_exact_small_sample_p(self):
        result = exact_pair([1, 2, 3, 4, 5], [1, 2, 3, 5, 4])
        self.assertAlmostEqual(result[0], .9)
        self.assertAlmostEqual(result[1], 10 / 120)

    def test_uninformative_or_missing_data_are_not_significant(self):
        for values in [[1, 1, 1, 1, 1], [1, 2, np.nan, 4, 5]]:
            with self.assertRaises(ValueError):
                exact_pair(values, [1, 2, 3, 4, 5])


if __name__ == "__main__":
    unittest.main()
