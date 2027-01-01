"""Offline checks of the orthogonal write and modular-arithmetic capacity audit."""
from fractions import Fraction
from itertools import permutations
import math
import unittest

import numpy as np

from analysis import bridge_capacity_audit as audit


class CapacityAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.result = audit.audit()

    def test_integer_roots_and_equivalence_classes(self) -> None:
        rows = self.result["rings"]
        for name, d, count in (("base", 6, 729), ("pi_over_12", 12, 4096),
                               ("pi_over_8", 24, 4096)):
            row = rows[name]
            self.assertEqual((row["annihilator_degree"], row["states"]), (d, count))
            self.assertEqual(row["distances"]["exact_zero_differences"], 728 if d == 6 else 0)
            e = np.exp(1j * audit.angles(audit.OFFSETS[name]))
            np.testing.assert_allclose(e**d, -1, atol=3e-14, rtol=0)

    def test_row_orthogonality_and_noninjective_real_space(self) -> None:
        for t in audit.OFFSETS.values():
            m = audit.write_matrix(t)
            self.assertEqual(m.shape, (6, 12))
            self.assertEqual(np.linalg.matrix_rank(m), 6)
            if t in (0, 2):
                np.testing.assert_allclose(m @ m.T, 2*np.eye(6), atol=2e-14, rtol=0)

    def test_minimum_separation(self) -> None:
        sqrt = math.sqrt
        expected = (3, 27-12*sqrt(2)-4*sqrt(6),
                    18-6*sqrt(2)-7*sqrt(2-sqrt(2))-2*sqrt(2+sqrt(2)))
        for name, value in zip(audit.OFFSETS, expected):
            row = self.result["rings"][name]["distances"]
            self.assertLess(row["minimum_upper"], row["other_vectors_lower"])
            self.assertAlmostEqual(row["min_distinct_state_distance"]**2*.75, value, places=12)
            self.assertGreater(row["minimizing_differences"], 0)

    def test_fp16_metrics(self) -> None:
        for name, row in self.result["rings"].items():
            for mode in audit.MODES:
                m = row["fp16"][mode]
                self.assertEqual(m["nearest_exact_state_errors"], 0)
                self.assertLess(m["max_final_l2"], row["distances"]["min_distinct_state_distance"]/2)
                if name != "base":
                    self.assertEqual(m["distinct_half_states"], 4096)

    def test_order_information_is_lost(self) -> None:
        # 0+1-2 and 0-1+2 have equal endpoints and counts and outputs 4 and 1.
        _, cells = list(audit.dynamic_counts(0, 2))[-1]
        self.assertEqual(cells[8**1 + 8**5 + 8**6, 2], [0, 1, 0, 0, 1])

    def test_precedence(self) -> None:
        s, term = 0, 1
        for op, x in ((1, 3), (2, 2), (0, 4)):
            s, term = audit.step(s, term, op, x)
        self.assertEqual((s+term) % 5, (1-3*2+4) % 5)

    def test_grouped_bayes_counts(self) -> None:
        expected = (75, 865, 9920, 114638, 1370115, 17114275)
        for m, (row, correct) in enumerate(zip(self.result["ma"], expected), 1):
            self.assertEqual(row["correct"], correct)
            self.assertEqual(Fraction(row["exact"]), Fraction(correct, 5 * 15**m))
            if m <= 4:
                self.assertTrue(row["direct_match"])
            else:
                self.assertIsNone(row["direct_match"])

    def test_conditional_reset(self) -> None:
        self.assertEqual(self.result["ma_reset_probability"], "32/30375")
        # Freeze a prefix and the following additive term. Move only the odd sign.
        for digits in permutations(range(5)):
            for ordinary in (0, 1):
                values = set()
                for odd in range(5):
                    a, t = 2, 3
                    for j, x in enumerate(digits):
                        a, t = audit.step(a, t, ordinary ^ (j == odd), x)
                    a, t = audit.step(a, t, 1, 4)
                    values.add((a+t) % 5)
                self.assertEqual(values, set(range(5)))


if __name__ == "__main__":
    unittest.main()
