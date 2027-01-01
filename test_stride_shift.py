"""E11 supplementary checks on synthetic paid rows, with no local model dependency."""
from __future__ import annotations

import unittest

import numpy as np

from experiments.stride_shift import Guard, Supplement, bag_prior, change, cycle, two_hot
from mqr.studies.stride_student import Candidate, INCIDENCE, K
from test_compose_student import QUERIES as Q
from test_stride_student import code, make_student, teach, teach_one


class ShiftTests(unittest.TestCase):
    def test_cycle_moves_both_segments_not_axes_or_polarity(self) -> None:
        for seed in range(11301, 11333):
            permutation = cycle(seed)
            self.assertEqual(sorted(permutation), list(range(5)))
            visited, j = [], 0
            for _ in range(5):
                visited.append(j)
                j = permutation[j]
            self.assertEqual((len(set(visited)), j), (5, 0))
            for i in range(10):
                for k in range(i+1, 10):
                    if i//2 == k//2:
                        continue
                    u, v, s = change((i, k, -1), permutation)
                    self.assertEqual((u % 2, v % 2, s), (i % 2, k % 2, -1))
                    self.assertNotEqual({u//2, v//2}, {i//2, k//2})
        with self.assertRaises(ValueError):
            change((0, 1, 0), cycle(11301))

    def test_name_ridge_uses_registered_edges_only(self) -> None:
        s = Supplement(make_student().parent, 'bag')
        np.testing.assert_allclose(bag_prior(s, (1, 3)), 1/K)
        for k, pair in enumerate(((2, 3), (0, 1), (1, 2))):
            teach(s, pair, code(k, 4+k), 2*k)
        self.assertEqual(set(s.bindings), {(2, 3), (1, 2)})
        design = np.stack([two_hot(pair) for pair in s.bindings])
        self.assertEqual(design.shape, (2, 10))
        np.testing.assert_array_equal(design.sum(1), 2)
        y = INCIDENCE[np.abs(s.codes)-1]
        z = design-design.mean(0)
        w = np.linalg.solve(z.T @ z+.001*np.eye(10), z.T @ (y-y.mean(0)))
        out = (two_hot((1, 3))-design.mean(0)) @ w+y.mean(0)
        p = np.exp(8*(INCIDENCE @ out))
        np.testing.assert_allclose(bag_prior(s, (1, 3)), .95*p/p.sum()+.05/K, atol=1e-12)
        t = s.fork()
        teach_one(t, (1, 3), code(2, 7), 6, 0)
        np.testing.assert_allclose(np.exp(t.attempts[1, 3].log_prior), bag_prior(s, (1, 3)))
        self.assertFalse(s.attempts)
        self.assertEqual(t.paid, s.paid+2)

    def test_fallback_replays_paid_rows_only_once(self) -> None:
        prior = np.full(K, .01/(K-1))
        prior[0] = .99
        g = Guard(Candidate(Q[0], prior))
        flat = Candidate(Q[0], np.full(K, 1/K))
        truth = np.array([1, 1])
        for j in range(8):
            rows = np.ones((2, K), dtype=int)
            if j >= 2:
                rows[:, 0] = -1
            for candidate in (g, flat):
                candidate.settle(rows, truth, {0, 1, 2}, 0.)
            self.assertEqual(g.n, 2*(j+1))
            self.assertEqual(g.first, 1)
            if j < 2:
                self.assertFalse(g.stop)
                self.assertEqual(g.reset_at, 0)
            else:
                self.assertEqual(g.reset_at, 6)
                np.testing.assert_array_equal(g.corr, flat.corr)
                self.assertEqual((g.code, g.confidence, g.stop), (flat.code, flat.confidence, flat.stop))
        self.assertEqual(g.local, flat.local)
        self.assertEqual(g.n, 16)

    def test_minimum_six_and_no_monitor_withdrawal(self) -> None:
        prior = np.full(K, .01/(K-1))
        prior[0] = .99
        g = Guard(Candidate(Q[0], prior))
        x = np.ones((2, K), dtype=int)
        y = np.ones(2, dtype=int)
        for j in range(8):
            k = 2 if j < 3 else 0
            g.settle(x[:k], y[:k], {0, 1, 2}, 0.)
            self.assertGreater(g.confidence, .9)
            self.assertEqual(g.stop, j >= 2)
        for _ in range(4):
            g.settle(x, -y, {0, 1, 2}, 0.)
        self.assertEqual((g.n, g.j, g.correct, g.reset_at), (6, 12, 0, 0))
        self.assertEqual(g.code, 1)


if __name__ == '__main__':
    unittest.main()
