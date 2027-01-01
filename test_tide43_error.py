"""E43 offline checks of the small-margin audit and continuous mixture upper bounds."""
from fractions import Fraction
from itertools import product
import unittest

import numpy as np

from analysis.tide43_error import ceilings, choose, decompose, gaps, margin_groups
from analysis.tide43_error_path import best_count


class ErrorAuditTests(unittest.TestCase):
    def test_ties_and_margin_bins(self) -> None:
        rows = np.zeros((1, 3, 100), dtype=np.int64)
        points = np.arange(16)[::-1][None]
        rows[0, 0, points[0, 1:4]] = (49999, 50000, 200000)
        delta = gaps(rows, points)[:, 0]/1.e6
        np.testing.assert_array_equal(margin_groups(delta)[:, 0, :3], np.eye(3))
        np.testing.assert_array_equal(choose(delta, points), delta >= 0)
        np.testing.assert_array_equal(choose(-delta, points), delta <= 0)

    def test_mixture_identity(self) -> None:
        p = np.array([[.2, .4, .4], [.1, .5, .4]])
        r = np.array([[.1, .4, .3], [.2, .5, .4]])
        np.testing.assert_allclose(decompose(p, r), [.13, .03, .1], atol=1.e-15)
        np.testing.assert_allclose(decompose(p[::-1], r[::-1]), [-.13, -.03, -.1], atol=1.e-15)

    def test_oracle_nesting(self) -> None:
        h = np.array([[[1, 1], [0, 1], [0, 0]], [[1, 0], [1, 0], [1, 1]]], dtype=bool)
        bounds = ceilings(h, np.ones((2, 1)))
        self.assertEqual(bounds['menu']['right'], 5)
        self.assertEqual(bounds['pair']['right'], 6)

    def test_isolated_exact_tie(self) -> None:
        # The only way to get both right is at a shared threshold.
        left = np.array([-2.e-12, 0.])
        self.assertEqual(best_count(left, left[::-1], np.ones(2, bool), np.ones(2, bool)), 2)
        self.assertEqual(best_count(-left, -left[::-1], np.zeros(2, bool), np.zeros(2, bool)), 2)

    def test_near_crossings_not_merged(self) -> None:
        # Binary -3e-12 lies strictly below -3 * Fraction(1e-12).
        left = np.array([-3.e-12, 1.e-12])
        self.assertLess(Fraction(float(left[0])), -3*Fraction(1.e-12))
        self.assertEqual(best_count(left, left[::-1], np.ones(2, bool), np.ones(2, bool)), 1)

    def test_all_small_menus(self) -> None:
        # Independent direct evaluation at all possible boundary and interior regions.
        unit = Fraction(1.e-12)
        probes = [Fraction(x, 6) for x in range(7)] + [Fraction(x, 4) for x in range(5)]
        # Entries are {-2,0,2} times eps. Thresholds can only occur at .25,.5,.75.
        for ab in product((-2, 0, 2), repeat=4):
            a = np.array([float(x*unit) for x in ab[:2]])
            b = np.array([float(x*unit) for x in ab[2:]])
            outcomes = [[(1-p)*ab[j]+p*ab[j+2] for j in range(2)] for p in probes]
            for bits in product((False, True), repeat=4):
                expected = max(sum((bits[j] if abs(x) <= 1 else x > 0) == bits[j+2]
                                   for j, x in enumerate(row)) for row in outcomes)
                actual = best_count(a, b, np.array(bits[:2]), np.array(bits[2:]))
                self.assertEqual(actual, expected)


if __name__ == '__main__':
    unittest.main()
