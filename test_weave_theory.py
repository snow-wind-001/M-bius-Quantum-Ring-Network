"""Offline finite checks for E9. No model, logs, labels or downloaded data."""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
from itertools import combinations
from math import comb
import unittest

import numpy as np

from analysis.weave_theory import (
    CUTS, FULL, SEPARATED, adaptive, candidate_count, compatible, fixed, histories,
    ideal_edges, ideal_eight, normalized_preconditioner, partitions, restricted, restricted_counts,
    stopping_times,
)


class WeaveTheoryTests(unittest.TestCase):
    def test_exhaust_initial_classes_and_pair_collision_tail(self) -> None:
        # A class is a subset of four clusters up to complement.
        self.assertEqual(len(set(CUTS)), 35)
        self.assertTrue(all(c.bit_count() == 4 and c & 1 for c in CUTS))
        layers = histories()
        for t in range(5):
            brute = Counter()
            for subset in combinations(CUTS, t):
                groups = Counter(tuple((mask >> x) & 1 for mask in subset) for x in range(8))
                brute[tuple(sorted(groups.values()))] += 1
            self.assertEqual(brute, layers[t])
        for t, layer in enumerate(layers):
            total = sum(layer.values())
            self.assertEqual(total, comb(35, t))
            unresolved = sum(n*sum(comb(s, 2) for s in shape) for shape, n in layer.items())
            self.assertEqual(unresolved, 28*comb(15, t))
            if t >= 8:
                self.assertEqual(total-layer[SEPARATED], unresolved)
        self.assertEqual(layers[15][SEPARATED]+28, comb(35, 15))
        self.assertEqual(layers[16][SEPARATED], comb(35, 16))

    def test_geometry_changes_the_necessity_of_distinct_signatures(self) -> None:
        self.assertEqual(compatible((8,)), 2027025)
        self.assertEqual(restricted(FULL), 187249)
        self.assertEqual(restricted(0b1111), 1)
        self.assertEqual(restricted(sum(1 << i for i in (0, 3, 5, 6))), 3)
        table, p = restricted_counts()
        self.assertEqual(table['induced_subsets_by_vertex_count'][4]['unique'], 792)
        self.assertEqual(p[0], 1)
        self.assertEqual(p[4], Fraction(130158, 19661145))
        # Two balanced cuts can leave four squares, each uniquely paired by diagonals.
        self.assertTrue(all(restricted(15 << offset) == 1 for offset in (0, 4, 8, 12)))

    def test_all_shapes_exact_query_budgets(self) -> None:
        balanced = [m for m in range(FULL+1) if m.bit_count() == 8]
        self.assertEqual(len(tuple(partitions())), 22)
        for shape in partitions():
            offset, blocks, unseen = 0, [], 0
            for m in shape:
                blocks.append(((1 << (2*m))-1) << offset)
                unseen |= 1 << offset
                if offset == 0 and m == 1:
                    unseen |= 2
                offset += 2*m
            feasible = [y for y in balanced if all((b & y).bit_count() % 2 == 0 for b in blocks)]
            self.assertEqual(len(feasible), candidate_count(shape))
            self.assertEqual(len({y & ~unseen for y in feasible}), len(feasible))
            self.assertEqual(16-unseen.bit_count(), fixed(shape))
            count, depth = adaptive(tuple((2*m, 0) for m in shape), 8)
            self.assertEqual((count, depth), (len(feasible), fixed(shape)))
        self.assertEqual(stopping_times(), dict(histogram={4: 2, 5: 8, 6: 20, 7: 40}, mean=6.4))

    def test_normalized_positive_form_can_send_a_wrong_sign(self) -> None:
        rng = np.random.default_rng(9101)
        a = np.tril(rng.uniform(0, 1, (16, 16)), -1)
        a = a+a.T
        p = normalized_preconditioner(a)
        np.testing.assert_allclose(np.diag(p), 1., rtol=0, atol=1e-14)
        self.assertGreater(np.linalg.eigvalsh(p).min(), 0.)
        self.assertLess(np.linalg.eigvalsh(p).max(), 2.)
        x = rng.normal(size=16)
        y = x / np.sqrt(1+9*a.sum(axis=1))
        expected = y@y+9*sum(a[i, j]*(y[i]+y[j])**2 for i, j in combinations(range(16), 2))
        self.assertAlmostEqual(x@p@x, expected, places=12)
        with self.assertRaises(ValueError):
            normalized_preconditioner(-a)
        edge = normalized_preconditioner(np.array([[0., 1.], [1., 0.]]))
        np.testing.assert_allclose(edge[:, 0], [1., .9], atol=1e-14, rtol=0)
        self.assertEqual(sum(bool(c & 2) for c in CUTS), 15)
        self.assertTrue(all(((c & 1) > 0) != ((c & 2) > 0) for c in CUTS if not c & 2))

    def test_uniform_eight_design_and_shift_bound(self) -> None:
        result = ideal_eight()
        for exposed, n in result['unbought_partners_histogram'].items():
            # Pick split pairs, orientations, then doubly purchased pairs.
            exact = comb(8, exposed)*2**exposed*comb(8-exposed, (8-exposed)//2)
            self.assertEqual(n, exact)
        self.assertEqual(result['total_subsets'], comb(16, 8))
        self.assertEqual(result['perfect'], '53/60')
        self.assertLess(result['stale_accuracy_upper'], .75)
        self.assertEqual(result['stale_keep_denominator'], 187248)

    def test_noiseless_paid_history_threshold_and_lag(self) -> None:
        for t in range(36):
            row = ideal_edges(t)
            self.assertEqual(row['true_pairs_active'], t >= 5)
            accepted = [s for s in range(t+1) if 1.9**s*.1**(t-s) >= 15.]
            self.assertEqual(row['min_same'], min(accepted) if accepted else None)
            self.assertEqual(row['per_false_edge_subsets'] > 0, 5 <= t <= 18)
        self.assertEqual(ideal_edges(16)['per_false_edge_subsets'], 2870)


if __name__ == '__main__':
    unittest.main()
