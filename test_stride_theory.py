"""E11 finite checks on synthetic truth axes. Offline and deterministic."""
from collections import Counter
from fractions import Fraction
from itertools import combinations, product
from math import comb
import unittest

from analysis.stride_theory import (
    EDGES, FIXED, adaptive_queries, answer, axes, design_checks, first_two_checks,
    full_rank, history_checks, old_edges, order_checks, passive_checks,
)


class StrideTheoryTests(unittest.TestCase):
    def test_orders_layouts_and_signed_orthogonality(self) -> None:
        for z, o in product(range(32), repeat=2):
            x = axes(z, o)
            for b in range(5):
                self.assertEqual((x >> (2*b)) & 1, (z >> b) & 1)
                self.assertEqual((x >> (2*b+1)) & 1, ((z ^ o) >> b) & 1)
        positive = [sum((answer(x, edge, 1) > 0) << x for x in range(1024))
                    for edge in EDGES]
        self.assertEqual(len(positive), 40)
        for a, b in combinations(positive, 2):
            self.assertEqual((a ^ b).bit_count(), 512)
        info = history_checks()
        self.assertEqual(info['paired_involutions'], 32*80*2*16)
        self.assertEqual((info['product_states'], info['states_given_orientation']), (512, 16))

    def test_trees_really_identify_and_fixed_witnesses(self) -> None:
        signed = tuple(product(EDGES, (-1, 1)))
        for edge, s in signed:
            path = adaptive_queries(edge, s)
            matches = [(e, t) for e, t in signed if all(answer(x, e, t) == y for x, y in path)]
            self.assertEqual(matches, [(edge, s)])
        info = design_checks()
        self.assertEqual(info['adaptive_lengths'], {6: 48, 7: 32})
        self.assertEqual(info['adaptive_mean'], '32/5')
        for n, count in ((6, 58), (7, 76), (8, 80)):
            ids = FIXED[n]
            self.assertTrue(all(0 <= n_id < 2**(n-1) for n_id in ids))
            self.assertEqual(2*len({ids[i] ^ ids[j] for i, j in EDGES}), count)
        self.assertLess(info['mean_accuracy_upper_five'], .8)
        self.assertGreater(Fraction(info['fixed'][6]['accuracy']), Fraction(4, 5))

    def test_first_pair_histogram_from_direct_predictions(self) -> None:
        # Direct products over the 20 ideal old signs. The white axes are fixed.
        terms = [(i, j) for i, j in combinations(range(20), 2) if i//4 != j//4]
        counts = Counter()
        for order in range(1, 32):
            h = [(-1)**((order >> k) & 1) for k in range(5)]
            row = [value for bit in h for value in (bit, bit, 1, 1)]
            products = Counter(row[i]*row[j] for i, j in terms)
            for i, j in EDGES:
                counts[products[h[i//2]*h[j//2]]] += 1
        info = first_two_checks()
        self.assertEqual(counts, info['zero_error_histogram'])
        self.assertEqual((min(counts), max(counts)), (32, 128))
        self.assertEqual(info['ideal_identification'], ['61/1240', '59/248', '1'])
        self.assertLess(info['max_reset_posterior'], .027)

    def test_orientation_aliases_and_stratified_sampling(self) -> None:
        for w in range(1, 7):
            unique = wrong = 0
            for panels in product(range(4), repeat=w):
                # Axis pair (0,0) with positive sign, enumerate every alternative.
                matches = sum(all((o & mask).bit_count() % 2 == s for o in panels)
                              for mask, s in product(range(4), (0, 1)))
                unique += matches == 1
                wrong += matches-1
            self.assertEqual(Fraction(unique, 4**w), full_rank(w))
            self.assertEqual(Fraction(wrong, 4**w), Fraction(6, 2**w))
        info = passive_checks()
        window = Counter(sum(x < 16 for x in pair) for pair in combinations(range(32), 2))
        self.assertEqual(Fraction(window[2], comb(32, 2)), Fraction(info['different_ratio_match']))
        seven = window[2]**4+4*window[1]*window[2]**3
        self.assertAlmostEqual(seven/comb(32, 2)**4, info['monitor_7_of_8']['different_black_support'])
        final = info['by_window'][-1]
        self.assertGreater(final['320']['unique_lower'], .973)
        self.assertLess(final['320']['unique_lower'], final['80']['unique_lower'])
        self.assertLess(final['80']['unique_lower'], final['unique_upper'])

    def test_intersection_counts_for_unseen_pair(self) -> None:
        edge = EDGES[0]
        remaining = [e for e in EDGES if e != edge]
        for t in range(5):
            counts = Counter(sum(sum(i in e for e in past) >= 2 for i in edge)
                             for past in combinations(remaining, t))
            self.assertEqual(tuple(Fraction(counts[i], comb(39, t)) for i in range(3)),
                             old_edges(t))
        info = order_checks()
        self.assertEqual(info['average'], ['11/65', '21/130', '87/130'])
        self.assertEqual(info['ideal_adaptive_mean'], '1559/650')
        self.assertEqual(old_edges(39), (0, 0, 1))
        self.assertGreater(old_edges(32)[2], .9999)


if __name__ == '__main__':
    unittest.main()
