"""E10 exact counting and finite causal witnesses without external data or models."""
from collections import Counter
from fractions import Fraction
from itertools import combinations, product
from math import comb
import unittest

from analysis.orbit_theory import (
    PRODUCTS, SINGLES, access_checks, answer, causal_three_bits, finite_limits,
    matched_checks, monitor_tail, response, sphere_bound, syllabus, word,
)


class OrbitTheoryTests(unittest.TestCase):
    def test_axis_coordinate_convention_and_matched_involution(self) -> None:
        for orientation, order in product(range(8), repeat=2):
            x = word(order, orientation)
            for b in range(3):
                upper = 1 if order & (1 << b) else -1
                slope = 1 if orientation & (1 << b) else -1
                self.assertEqual(answer(x, 1 << (2*b)), upper)
                self.assertEqual(answer(x, 2 << (2*b)), slope*upper)
            for m in PRODUCTS:
                values = [answer(x, s) for s in SINGLES if m & s]
                self.assertEqual(answer(x, m), values[0]*values[1])
        self.assertEqual(matched_checks()['paired_involutions'], 3840)

    def test_missing_is_conditional_not_marginal(self) -> None:
        x = [word(t, 7) for t in range(8)]
        joint = Counter((answer(u, 1), answer(u, 1+4)) for u in x)
        self.assertEqual(set(joint.values()), {2})
        self.assertEqual(len(joint), 4)
        self.assertEqual(len({response(u, PRODUCTS) for u in x}), 4)
        self.assertEqual(len({response(u, PRODUCTS) for u in range(64)}), 32)

    def test_balanced_basis_witnesses_for_every_syllabus(self) -> None:
        stats = access_checks()
        self.assertEqual(stats['conditional_on_count'], [8, 24, 24, 8])
        self.assertEqual(len(stats['balanced_bases']), 64)
        for key, by_dim in stats['balanced_bases'].items():
            q = syllabus(tuple(map(int, key)))
            for n, groups in by_dim.items():
                cases = range(64) if n == 6 else [word(t, 5) for t in range(8)]
                self.assertEqual(sorted(k for group in groups for k in group),
                                 sorted(list(range(15))*(n//3)))
                for ids in groups:
                    self.assertEqual(len(ids), n)
                    self.assertEqual(len({response(x, tuple(q[i] for i in ids)) for x in cases}),
                                     1 << n)

    def test_terminal_and_causal_witnesses(self) -> None:
        for row in finite_limits():
            n = row['n']
            reps = row['representatives']
            distance = sum(min((x ^ y).bit_count() for y in reps) for x in range(1 << n))
            allowed = Fraction(row['error'], 100)
            self.assertLessEqual(Fraction(distance, n*(1 << n)), allowed)
            self.assertGreater(sphere_bound(n, len(reps)-1), allowed)
        data = causal_three_bits()
        total = 0
        for x in range(64):
            prefix = data['second'][x >> 2]
            final = data['third'][prefix][x & 3]
            self.assertTrue(0 <= prefix < 8 and 0 <= final < 8)
            total += (data['decode'][final] ^ x).bit_count()
        self.assertEqual(total, 76)

    def test_stratified_monitor_tail(self) -> None:
        success = Counter(sum(i < 8 for i in s) for s in combinations(range(16), 4))
        count = sum(success[a]*success[b]*success[c]*success[d]
                    for a, b, c, d in product(range(5), repeat=4) if a+b+c+d >= 14)
        tail = monitor_tail(4, 4, 14)
        self.assertEqual(tail, Fraction(count, comb(16, 4)**4))
        self.assertEqual(tail, Fraction(7929, 11424400))

    def test_packing_preserves_the_whole_old_dictionary(self) -> None:
        # Assumption: each closed block already produced four binary atom outputs.
        pairs = [(i, j) for i, j in combinations(range(12), 2) if i//4 != j//4]
        positions = [1 << (i ^ 3) for i in range(12)]
        masks = positions+[positions[i]+positions[j] for i, j in pairs]
        self.assertEqual(len(masks), 60)
        for codes in product(range(16), repeat=3):
            bits = [1 if block & (1 << j) else -1 for block in codes for j in (3, 2, 1, 0)]
            packed = [sum((v > 0) << (3-j) for j, v in enumerate(bits[k:k+4]))
                      for k in range(0, 12, 4)]
            self.assertEqual(tuple(packed), codes)
            expected = bits+[bits[i]*bits[j] for i, j in pairs]
            self.assertEqual(tuple(expected),
                             response(sum(v << (4*i) for i, v in enumerate(packed)), masks))


if __name__ == '__main__':
    unittest.main()
