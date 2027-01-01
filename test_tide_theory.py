"""Offline E12 theory checks. No archived weights, trajectories or labels."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, product
from math import comb
import unittest

import numpy as np

from analysis.tide_theory import (
    MAPS, ROLES, SUPPORTS, crossed, discrimination, initial_entropy, mixed_tree,
    passive, program, shared_tree, support_tree,
)
from mqr.studies.tide_filter import Tracker


class TideTheoryTests(unittest.TestCase):
    def test_single_window_aliases_and_unseen_direction(self) -> None:
        scope = SUPPORTS[0]
        for r, role in enumerate(((0, 0, 0), (1, 0, 0), (1, 0, 1), (1, 1, 1))):
            programs = Counter(program(scope, role, p) for p in MAPS)
            count = comb(3, r)
            self.assertEqual((len(programs), set(programs.values())), (10*count, {12//count}))
            for orientation in range(32):
                labels = Counter()
                for m, s in product(programs, (0, 1)):
                    order_mask = sum(1 << j for j in range(5) if (3 << (2*j)) & m)
                    right = sum(1 << j for j in range(5) if (2 << (2*j)) & m)
                    labels[order_mask, s ^ ((orientation & right).bit_count() % 2)] += 1
                self.assertEqual((len(labels), set(labels.values())), (20, {count}))

    def test_same_axis_random_inclusion_exclusion_by_direct_subsets(self) -> None:
        # Each row below is an actual five-sign order. Count order buckets
        # where all chosen alternative-to-true ratios remain constant.
        masks = [sum(1 << k for k in c) for c in SUPPORTS]
        counts = Counter()
        for idx in range(512):
            selected = [masks[i+1] ^ masks[0] for i in range(9) if idx & 1 << i]
            groups = Counter(tuple((m & z).bit_count() % 2 for m in selected) for z in range(32))
            self.assertEqual(len(set(groups.values())), 1)
            for w in range(1, 9):
                counts[w] += (-1)**len(selected)*sum(comb(n, 2)**w for n in groups.values())
        result = passive(False)
        for w in range(1, 9):
            self.assertEqual(result['unique'][w-1], counts[w]/comb(32, 2)**w)
        self.assertEqual(support_tree()['leaf_counts'], {2: 12, 3: 8})

    def test_mixed_axis_pair_probabilities_and_cost(self) -> None:
        # After two boards only the order differences, relative first order and
        # orientation difference matter. Enumerate all normalized observations.
        hypotheses = [program(c, r, MAPS[0]) for c in SUPPORTS for r in ROLES if sum(r) == 1]
        codes = [sum(((x & m).bit_count() % 2) << i for i, m in enumerate(hypotheses))
                 for x in range(1024)]
        pairs = [codes[sum(3 << (2*k) for k in range(5) if d & (1 << k))] for d in range(1, 32)]
        # Check signatures for all programs simultaneously by partitioning the
        # candidate set into cells of the three binary observations.
        full = (1 << 30)-1
        unique = 0
        for a, b in combinations(range(31), 2):
            x, y = pairs[a], pairs[b]
            groups = (x & y, x & ~y, y & ~x, full & ~(x | y))
            for group in groups:
                unique += 2*sum(((group & p).bit_count() == 1)+((group & ~p).bit_count() == 1)
                                for p in codes)
        for x in pairs:
            for group in (x, full ^ x):
                unique += sum(((group & p).bit_count() == 1)+((group & ~p).bit_count() == 1)
                              for p in codes)
        result = passive(True)
        self.assertEqual(unique/(31*31*1024*30), result['unique'][1])
        active = mixed_tree()
        self.assertEqual(active['expected_windows'], float(F(497, 120)))
        self.assertLess(active['capped_windows'], result['capped_windows'])
        self.assertEqual(active['unique'][-1], (127/128)**2)

    def test_entropy_matches_online_policy_before_any_feedback(self) -> None:
        rng = np.random.default_rng(12087)
        report = initial_entropy()
        for _ in range(16):
            order = rng.permutation(32)
            bits = np.ones((32, 5, 4), dtype=int)
            bits[:, :, 0] = 1-2*((order[:, None] >> np.arange(5)) & 1)
            bits[:, :, 1] = bits[:, :, 0]*rng.choice([-1, 1], size=5)
            bits[:, :, 2:] = rng.choice([-1, 1], size=(5, 2))
            for mode, expected in report.items():
                t = Tracker(mode).start(np.array([0, 5, 8]))
                _, chosen = t.offer(bits, np.array([0, 1]))
                actual = next((i, j) for i, j in combinations(range(32), 2)
                              if order[i] ^ order[j] in expected['masks'])
                self.assertEqual(tuple(chosen), actual)

    def test_swap_cycle_and_reference_contrast_classes(self) -> None:
        scores = crossed()
        self.assertEqual(scores['class_sizes'], {1: 11, 2: 47, 3: 5})
        for p in MAPS:
            inverse = tuple(p.index(i) for i in range(5))
            for c in SUPPORTS:
                self.assertEqual(len(set(c).intersection(p[i] for i in c)),
                                 len(set(c).intersection(inverse[i] for i in c)))
        for stage, n in zip(('swap', 'three_cycle', 'four_cycle'), (48, 72, 64)):
            self.assertEqual(scores['visibility'][stage]['counts']['detected'], n)

    def test_cross_task_witness_and_two_task_graph(self) -> None:
        p = shared_tree()
        self.assertEqual(p['mean'], 7.)
        self.assertEqual(p['lengths'], {6: 16, 7: 88, 8: 16})
        for i, perm in enumerate(MAPS):
            node = p['tree']
            while isinstance(node, list):
                c, d, left, right = node
                parity = sum((d >> perm[k]) & 1 for k in range(5) if (c >> k) & 1) % 2
                node = right if parity else left
            self.assertEqual(i, node)
        tasks = [tuple(r[c.index(j)] if j in c else -1 for j in range(5))
                 for c in SUPPORTS for r in ROLES]
        direct = sum(len(set(zip(a, b))) == 5 for a, b in combinations(tasks, 2))
        self.assertEqual(discrimination(True)[2], direct/comb(80, 2))
        self.assertEqual(discrimination(False)[2], 0.)


if __name__ == '__main__':
    unittest.main()
