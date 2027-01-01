"""E13 independent finite checks. All inputs are ideal order cubes, no learned student."""
from fractions import Fraction as F
from itertools import combinations, product
import unittest

import numpy as np

from analysis.harbor_theory import (
    ALL, EXACT, MAJ, PARITY, aliases, bins, first_challenge, gap_checks, labels,
    monitor, programs, pure_witness, role_witness,
)
from mqr.studies.harbor_rule import TABLES, challenge, features
from mqr.studies.tide_filter import INDEX


class HarborTheoryTests(unittest.TestCase):
    def test_signed_count_table_coordinates_match_model(self) -> None:
        self.assertEqual({tuple(v) for row in TABLES for v in (row, -row)},
                         set(product((-1, 1), repeat=4))-{(1,)*4, (-1,)*4})
        for o in range(32):
            bits = np.ones((32, 5, 4), dtype=int)
            bits[:, :, 0] = 2*((np.arange(32)[:, None] >> np.arange(5)) & 1)-1
            bits[:, :, 1] = bits[:, :, 0]*(1-2*((o >> np.arange(5)) & 1))
            selected = [programs(r)[0] for r in range(4)]
            cols = [INDEX[tuple(4*i+k for i, k in p)] for p in selected]
            got = features(bits, np.array(cols))
            for j, p in enumerate(selected):
                self.assertEqual([v.bit_count() for v in bins(p, o)], [4, 12, 12, 4])
                for k, row in enumerate(TABLES):
                    op = sum((1 << b) for b, v in enumerate(row) if v > 0)
                    actual = sum(1 << i for i, v in enumerate(got[:, 7*j+k]) if v > 0)
                    self.assertEqual(actual, labels(p, o, op))

    def test_unknown_sign_and_multiboard_role_ambiguity(self) -> None:
        self.assertEqual(aliases()[1]['unique']['majority'], .625)
        hypotheses = programs(1)[:3]
        for w in range(1, 4):
            for law in (MAJ, EXACT, PARITY):
                unique = 0
                for layouts in product(range(8), repeat=w):
                    vectors = [tuple(labels(p, o, law) ^ s for o in layouts)
                               for p in hypotheses for s in (0, ALL)]
                    unique += vectors.count(vectors[0]) == 1
                target = (1-F(1, 2**(w-1)))**2 if law == PARITY else 1-2*F(1, 4**w)+F(1, 8**w)
                self.assertEqual(F(unique, 8**w), target)

    def test_six_swap_optimum_has_a_constructive_witness(self) -> None:
        out = first_challenge()
        for r in range(4):
            original = programs(r)[0]
            major = int(r >= 2)
            a, b, c = sorted(range(3), key=lambda j: original[j][1] != major)
            changed = [tuple((j if k == i else k, u) for k, u in original)
                       for i, j in product(range(3), (3, 4))]
            self.assertEqual(out[r]['random'], '12/31')
            for o in range(32):
                flip = sum(1 << k for k, v in original if v and o & (1 << k))
                flip |= (o & 24) if major else 0
                i, j = (31 ^ (1 << c) ^ 24) ^ flip, (31 ^ (1 << b)) ^ flip
                old = labels(original, o, MAJ)
                count = 0
                for replacement in changed:
                    diff = labels(replacement, o, MAJ) ^ old
                    count += ((diff >> i) ^ (diff >> j)) & 1
                self.assertEqual(count, 4+int(r in (1, 2))*(o >> 3).bit_count())

    def test_random_monitor_and_high_mass_challenge(self) -> None:
        result = monitor()
        # Alternative and candidate differ only on the four all-positive rows.
        good = sum(i < 28 and j < 28 for i, j in combinations(range(32), 2))
        partial = sum(i < 28 <= j for i, j in combinations(range(32), 2))
        self.assertEqual(F(good**4+4*partial*good**3, 496**4), F(result['majority_vs_exact']))
        self.assertEqual(F(partial, 496), F(7, 31))
        for o in range(8):
            p = programs(1)[0]
            votes = np.array([[1 if labels(p, o, op) & (1 << z) else -1
                               for op in (MAJ, EXACT, PARITY)] for z in range(32)])
            chosen, _ = challenge(votes, 1, np.array([0., .501, .1, .1, .1, .199]))
            self.assertEqual(votes[chosen, 0].sum(), 0)
            self.assertTrue(np.any(votes[chosen, 0] != votes[chosen, 1]))

    def test_coverage_limits_and_gap(self) -> None:
        witness = pure_witness()
        for i, j in witness['pairs']:
            old = labels(programs(0)[0], 0, MAJ)
            self.assertEqual(((old >> i) ^ (old >> j)) & 1, 1)
        self.assertGreaterEqual(min(witness['wrong_errors']), 2)
        for row in role_witness().values():
            self.assertEqual(row['any_mistake'], 31)
        self.assertEqual(gap_checks()['exactly_two'], (2, 2, 0, 2))

    def test_wrong_rival_can_hide_a_high_error_program(self) -> None:
        # Disagree with ABD, agree with ABE. Both actions represented.
        p = programs(0)
        f, other, truth = [labels(t, 0, MAJ) for t in p[:3]]
        self.assertEqual((f ^ truth).bit_count(), 8)
        for z in (21, 10):
            self.assertEqual(((f ^ other) >> z) & 1, 1)
            self.assertEqual(((f ^ truth) >> z) & 1, 0)


if __name__ == '__main__':
    unittest.main()
