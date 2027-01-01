"""Deterministic offline E3 contract tests using synthetic coordinates only."""
from fractions import Fraction
import unittest

import numpy as np

from experiments import readout_pendigits as pen
from experiments.readout_pen_overlap import shared_ceiling


class PenTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(211)
        self.d = np.tile(np.arange(10), 120)
        self.x = self.rng.uniform(size=(len(self.d), 16))
        self.ids = np.arange(len(self.d))

    def test_universal_score_ceiling(self) -> None:
        self.assertEqual(shared_ceiling([1]*10), Fraction(19, 24))
        self.assertEqual(shared_ceiling([11]*10), Fraction(19, 24))
        with self.assertRaises(ValueError):
            shared_ceiling([0]*10)

    def test_delayed_queries_and_orthogonal_shift(self) -> None:
        seq = self.rng.normal(size=(16, 3, 2))
        pos = np.tile([0, 2], (16, 1))
        phi = pen.features(seq, pos, "separate")
        np.testing.assert_array_equal(phi[:, 1:3], seq[:, 0])
        np.testing.assert_array_equal(phi[:, 3:5], seq[:, 2])
        seq[:, 1] += 100
        np.testing.assert_array_equal(phi, pen.features(seq, pos, "separate"))
        np.testing.assert_allclose(pen.ROT @ pen.ROT.T, np.eye(2), atol=1e-15)

    def test_trajectory_holdout_and_balanced_split(self) -> None:
        for seed in range(3):
            for role in (False, True):
                for cross in (False, True):
                    for t in "CD":
                        b = pen.quartets(self.ids, self.d, t, seed, self.rng, 16, role, cross)
                        i, j = b.pos.T
                        self.assertTrue(np.all(((3-i-j) == seed) == role))
                        p, q = self.d[b.ids[np.arange(64)[:, None], b.pos]].T
                        self.assertTrue(np.all((np.isin(p, pen.L) != np.isin(q, pen.L)) == cross))
                        np.testing.assert_array_equal(
                            b.y, pen.RULES[0, p] * pen.RULES[int(t == "D"), q])
                        for split in (False, True):
                            ix = pen.order64(split, self.rng)
                            np.testing.assert_array_equal(np.sort(ix), np.arange(64))
                            for rows in ix.reshape(4, 16):
                                np.testing.assert_array_equal(np.bincount(rows % 4), [4]*4)
                                self.assertEqual(len(np.unique(rows//4)), 16 if split else 4)

    def test_history_labels_and_kernel_fit(self) -> None:
        b = pen.old_queries(self.ids, self.d, 64, self.rng)
        np.testing.assert_array_equal(pen.RULES[:, b.y].sum(1), np.zeros(4))
        target = b.ids[np.arange(64), b.pos[:, 0]]
        weight, _ = pen.warmup(self.x, target, pen.RULES[0, b.y])
        gram = pen.kernel(self.x[target], self.x[target])
        np.testing.assert_allclose(weight, np.linalg.solve(
            gram + .03*np.eye(64), pen.RULES[0, b.y]), atol=2e-13)

    def test_commit_before_update_and_equivalence(self) -> None:
        b = pen.quartets(self.ids, self.d, "D", 2, self.rng)
        w = self.rng.normal(size=(16, 2))
        keys = dict(A=0, B=1, C=0, D=1)

        def run(batch: pen.Batch, method: str) -> tuple:
            return pen.conduct(self.x, None, w, [("D", batch)], method, keys)

        trace, cost = run(b, "separate")
        dup, dup_cost = run(b, "duplicate")
        self.assertEqual(cost["correct16"], dup_cost["correct16"])
        self.assertEqual(cost["correct16"][0], int((b.y[:16] > 0).sum()))
        seq = pen.code(self.x, None, w)[b.ids]
        left = pen.features(seq, b.pos, "separate") @ trace[:, 1].T
        right = pen.features(seq, b.pos, "duplicate", True) @ dup[:, 1].T
        np.testing.assert_allclose(left, right, atol=2e-14)
        np.testing.assert_array_equal(trace[:, 0], 0)
        cumulative, _ = run(b, "cumulative")
        split, _ = run(b.take(pen.order64(True, self.rng)), "cumulative")
        np.testing.assert_allclose(cumulative[-1], split[-1], atol=2e-14)

    def test_isolated_old_branch_even_with_second_ring(self) -> None:
        b = pen.old_queries(self.ids, self.d, 64, self.rng)
        w = self.rng.normal(size=(16, 2))
        b.y = pen.RULES[1, b.y]
        logs = [pen.conduct(self.x, None, w, [("B", b)], method,
                            {"B": 1})[1]["correct16"] for method in pen.METHODS]
        for log in logs:
            self.assertEqual(log, logs[0])


if __name__ == "__main__":
    unittest.main()
