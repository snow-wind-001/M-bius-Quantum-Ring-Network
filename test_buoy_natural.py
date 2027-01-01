"""Offline synthetic causality tests for the E14 longitudinal rating experiments."""
from __future__ import annotations

import unittest

import numpy as np

from experiments.buoy_natural import BASE, Phase, batches, marks, selection, split, stream
from experiments.buoy_natural_direction import ARMS as INTERVENTIONS, replay
from experiments.buoy_natural_followup import buy
from mqr.studies.buoy_natural import adapt, allowance, history, spacing
from mqr.studies.harbor_natural import personalize


def synth(count: int, uid: int = 1) -> np.ndarray:
    k = np.arange(count)
    return np.column_stack((np.full(count, uid), k, k % 5+1, k//3))


class Protocol(unittest.TestCase):
    def test_ties_skipped_and_later_targets_never_reused(self) -> None:
        long = synth(350)
        sessions = split(long, 12)
        self.assertEqual(len(sessions), 12)
        np.testing.assert_array_equal(sessions[0][:, 1], [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12])
        self.assertEqual(sessions[1][0, 1], 15)
        self.assertEqual(len(set(np.vstack(sessions)[:, 1])), 12*12)
        early_tail = long[long[:, 3] > long[15, 3]][:16]
        self.assertGreater(sessions[3][8, 3], early_tail[-1, 3])
        self.assertFalse(split(long[:12]))
        with self.assertRaises(ValueError):
            split(long[::-1])

    def test_random_and_time_spaced_budgets(self) -> None:
        rng = np.random.default_rng(18154)
        k = np.arange(9)
        for arm in ("adaptive", "even", "random", "forget_cov", "forget_mean"):
            np.testing.assert_array_equal(buy(arm, k, rng).sum(1), k)
        np.testing.assert_array_equal(spacing(4), np.arange(8) % 2 == 1)
        draws = np.tile(spacing(4), (2, 1))
        expected = {"carry4": 36, "reset8": 48, "item": 0, "always4": 24,
                    "always6": 36, "falling": 36, "frozen": 24}
        for arm, cost in expected.items():
            self.assertEqual(sum(selection(arm, j, draws)[0].sum() for j in range(6)), cost)
        with self.assertRaises(ValueError):
            spacing(9)

    def test_unbought_labels_and_all_exams_are_invisible(self) -> None:
        rng = np.random.default_rng(18151)
        x = rng.normal(size=(180, 27))
        prior = rng.uniform(.25, .75, size=180)
        phases = batches([synth(180), synth(140, 2), synth(50, 3)])
        draws = [np.tile(spacing(4), (len(p.time), 1)) for p in phases]
        scores, _, _ = stream("carry4", phases, prior, x, draws)
        changed = []
        for i, (p, draw) in enumerate(zip(phases, draws, strict=True)):
            mask = selection("carry4", i, draw)
            y = p.y.copy()
            y[~mask] = np.nan
            c = Phase(p.movies, p.time, y, p.target, p.after, 1-p.outcome)
            changed.append(c)
            np.testing.assert_array_equal(marks(p, x, prior, mask), marks(c, x, prior, mask))
        second, _, _ = stream("carry4", changed, prior, x, draws)
        for a, b in zip(scores, second, strict=True):
            np.testing.assert_array_equal(a, b)


class Update(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(18156)
        self.x = rng.normal(size=(5, 8, 27))
        self.time = np.tile(np.arange(8)//2, (5, 1))
        self.take = np.tile(spacing(4), (5, 1))
        self.labels = rng.normal(size=20)
        self.h = history(self.x, self.time, self.take, self.labels)
        self.s, _ = adapt(self.h, BASE)

    def test_kernel_equivalence_persistence_and_clock(self) -> None:
        m, c = self.s.mean.copy(), self.s.cov.copy()
        nxt = history(-self.x, self.time+7, self.take, self.labels)
        after, cost = adapt(nxt, BASE, self.s)
        expected = personalize(np.concatenate((self.h, nxt), axis=1), BASE)
        np.testing.assert_allclose(after.mean, expected, rtol=0, atol=1.e-12)
        np.testing.assert_array_equal(self.s.mean, m)
        np.testing.assert_array_equal(self.s.cov, c)
        self.assertEqual(cost["paid"], 20)
        with self.assertRaises(ValueError):
            adapt(self.h, BASE, self.s)
        invalid = nxt.copy()
        invalid[0, 0, -2] = 1.
        with self.assertRaises(ValueError):
            adapt(invalid, BASE, self.s)

    def test_budget_uses_covariance_and_ignores_sign(self) -> None:
        second = np.eye(27)
        k, u = allowance(self.s, second, BASE)
        flipped, _ = adapt(history(self.x, self.time, self.take, -self.labels), BASE)
        np.testing.assert_array_equal(allowance(flipped, second, BASE)[0], k)
        np.testing.assert_array_equal(allowance(flipped, second, BASE)[1], u)
        later, _ = adapt(history(-self.x, self.time+7, self.take, self.labels), BASE, self.s)
        k2, u2 = allowance(later, second, BASE)
        self.assertTrue(np.all(u2 <= u))
        self.assertTrue(np.all(k2 <= k))

    def test_matched_norm_interventions_reproduce_references(self) -> None:
        paid = history(-self.x, self.time+7, self.take, self.labels)
        start = {k: self.s.mean for k in INTERVENTIONS}
        ref, _ = adapt(paid, BASE, self.s)
        no, _ = adapt(paid, BASE, self.s, "cov")
        result, means, stats, _, err = replay(self.s, start, paid, BASE)
        np.testing.assert_allclose(ref.mean, result.mean, rtol=0, atol=1.e-12)
        np.testing.assert_allclose(no.mean, means["forget_cov"], rtol=0, atol=1.e-12)
        self.assertLess(err, 1.e-12)
        self.assertEqual(stats["full"]["nonzero"], 20)
        self.assertAlmostEqual(stats["full"]["path"], stats["step_match"]["path"], places=12)

    def test_no_new_support_ages_dynamic_mean_without_rewriting_static(self) -> None:
        nxt = history(self.x, self.time+8, self.take & False, np.empty(0))
        updated, cost = adapt(nxt, BASE, self.s)
        np.testing.assert_array_equal(updated.mean[:, :-1], self.s.mean[:, :-1])
        np.testing.assert_allclose(updated.mean[:, -1], self.s.mean[:, -1]*np.exp(-8/120))
        self.assertEqual(cost["steps"], 0)


if __name__ == "__main__":
    unittest.main()
