"""E12 first-pair intervention tests on synthetic four-column segment outputs."""
from __future__ import annotations

from itertools import combinations
import unittest

import numpy as np

from experiments.tide_challenge import true_code
from mqr.studies.tide_challenge import ChallengeTracker, contrast
from mqr.studies.tide_filter import INDEX, TRI, Tracker, products, value


def window(seed: int = 12001) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = np.ones((32, 5, 4), dtype=int)
    x[:, :, 0] = 1-2*((rng.permutation(32)[:, None] >> np.arange(5)) & 1)
    x[:, :, 1] = x[:, :, 0]*rng.choice([-1,1], size=5)
    x[:, :, 2:] = rng.choice([-1,1], size=(5,2))
    return x


class ChallengeTests(unittest.TestCase):
    def test_permuted_outputs_and_every_support(self) -> None:
        for seed in range(5):
            x = window(seed)
            y = x[:, :, np.random.default_rng(seed).permutation(4)]
            for c in combinations(range(5), 3):
                column = INDEX[tuple(4*i for i in c)]
                pair = contrast(y, column)
                self.assertEqual(pair[0], 0)
                diff = np.flatnonzero(x[pair[0], :, 0] != x[pair[1], :, 0])
                np.testing.assert_array_equal(diff, c)
                np.testing.assert_array_equal(contrast(x, column), pair)

    def test_noisy_column_or_missing_pair_uses_original_entropy(self) -> None:
        b = window()
        b[0, 2, 2] *= -1
        for bits in (b, np.broadcast_to(window()[:, :1], b.shape)):
            ref = np.array([0,4,8])
            old = Tracker('active').start(ref)
            new = ChallengeTracker(False).start(ref)
            lottery = np.array([0,1])
            a, chosen = new.offer(bits, lottery)
            prev, required = old.offer(bits, lottery)
            self.assertFalse(new.directed)
            np.testing.assert_array_equal(a, prev)
            np.testing.assert_array_equal(chosen, required)
            np.testing.assert_array_equal(new.pending, old.pending)

    def test_initial_offer_precedes_feedback_and_minimum_purchase(self) -> None:
        ref = np.array([0,4,8])
        x = window()
        lottery = np.array([0,2])
        for minimum in (False, True):
            t = ChallengeTracker(minimum).start(ref)
            scores, pair = t.offer(x, lottery)
            self.assertTrue(t.directed)
            self.assertEqual(t.n, 0)
            self.assertTrue(np.all(scores == 0))
            expected = products(x)[pair]
            np.testing.assert_array_equal(t.pending, expected)
            pair[:] = 0
            with self.assertRaises(ValueError):
                t.feedback(np.ones(1, dtype=int))
            np.testing.assert_array_equal(t.pending, expected)
            t.feedback(expected[:, INDEX[0,4,8]])
            self.assertEqual(t.n, 2)
            self.assertEqual(t.stop, not minimum)
            _, again = t.offer(window(12002), lottery)
            self.assertEqual(len(again), 2 if minimum else 0)

    def test_evaluation_code_uses_fixed_axis_order_and_sign(self) -> None:
        bits = window(12003)
        order = [2,3,1,0]
        hidden = bits[:, :, order]
        for axes in ((0,3,8), (6,2,5)):
            code = true_code((*axes, -1), [order.index(0), order.index(1)])
            actual = value(products(hidden), code)
            expected = -np.prod([bits[:, i//2, i%2] for i in axes], axis=0)
            np.testing.assert_array_equal(actual, expected)
            self.assertEqual(sorted(TRI[abs(code)-1]//4), sorted(i//2 for i in axes))


if __name__ == '__main__':
    unittest.main()
