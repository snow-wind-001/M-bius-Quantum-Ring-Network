"""E30. Small deterministic checks. No network, GTP, model files or GPU."""
from __future__ import annotations

from copy import deepcopy
import unittest

import numpy as np

from experiments.tidal_engine import matched, opening, menu
from experiments.tidal_engine_guard import choose, matched_step, worst
from experiments.tidal_engine_price import SIZES, classify, subset
from experiments.tidal_engine_score import Bootstrap
from mqr.studies.tidal_engine import DIST, logits, prior, public
from mqr.studies.tidal_engine_online import DIM, RIDGE, Student, initial, margins


def toy():
    b, d, r = opening(303010, 4)
    pair = menu(b, r, 2)
    rng = np.random.default_rng(30155)
    w = [[.1 * rng.normal(size=(5, 129)), rng.normal(size=5),
          rng.normal(size=(1, 5)), rng.normal(size=1)]]
    return b, d, pair, w


def fit(kind: str) -> Student:
    rng = np.random.default_rng(30918)
    model = Student(kind, 0)
    for i in range(10):
        model.offer(rng.normal(size=DIM), i % 2, 1, paired=True)
        model.settle(1)
    return model


class TestSpatial(unittest.TestCase):
    def test_comparison_and_pair_swap(self):
        b, d, pair, w = toy()
        old = b.position_key(), d.rows.copy()
        x, legal, _ = profile = public(b, d, pair)
        self.assertEqual(x.shape, (100, 129))
        first = margins(profile, pair, w)
        second = margins(public(b, d, pair[::-1]), pair[::-1], w)
        np.testing.assert_allclose(first, -second, atol=1.e-12)
        a, z = pair
        v = (logits(x, w[0]) + x[:, :73] @ prior(73)) / 2
        p = np.exp(v / .75) * legal
        gap = np.log(p[DIST[a] > DIST[z]].sum() / p[DIST[a] < DIST[z]].sum())
        np.testing.assert_allclose(first[:, 0], np.clip([v[z]-v[a], gap], -4., 4.), atol=1.e-12)
        self.assertEqual(old, (b.position_key(), d.rows))

    def test_demonstration_cohorts(self):
        cohort = subset()
        np.testing.assert_array_equal(np.sort(cohort), np.arange(1024))
        for n in SIZES:
            counts = np.bincount((cohort[:n] // 16) % 4)
            self.assertEqual(len(counts), 4)
            self.assertLessEqual(counts.max()-counts.min(), 1)

    def test_demonstration_prediction_matches_empty_residual(self):
        b, d, pair, w = toy()
        x, legal, original = profile = public(b, d, pair)
        for weights in (w, []):
            m = margins(profile, pair, weights)
            got = classify(x, legal, pair, weights)
            for family in (0, 1):
                model = Student('demo', family)
                pick, fee, _ = model.offer(m[family], 2 * family, original.fallback)
                self.assertEqual(pick, got[family])
                self.assertFalse(fee)

    def test_complete_history_removal(self):
        b, d, pair, w = toy()
        first = public(b, d, pair)
        d.rows.reverse()
        second = public(b, d, pair)
        self.assertFalse(np.array_equal(first[0], second[0]))
        np.testing.assert_array_equal(margins(first, pair, w, True), margins(second, pair, w, True))

    def test_paired_depth(self):
        for j in range(7):
            b, pair = matched(120 + j, True)
            c, other = matched(120 + j, False)
            self.assertEqual(b.move_history[:9], c.move_history[:9])
            self.assertEqual(len(b.move_history), len(c.move_history))
            for board, picks in ((b, pair), (c, other)):
                self.assertTrue(all(board.is_legal(p) for p in picks))


class TestUpdate(unittest.TestCase):
    def test_prepayment_and_no_credit_for_tie(self):
        model = Student('shared', 1)
        x = np.linspace(-1., 1., DIM)
        _, pay, _ = model.offer(x, 2, 1, paired=False)
        self.assertFalse(pay)
        with self.assertRaises(ValueError):
            model.settle(1)
        model.settle(None)
        model.offer(x, 2, 1)
        with self.assertRaises(ValueError):
            model.offer(x, 2, 1)
        model.settle(0)
        self.assertEqual(model.buys, 1)
        self.assertFalse(model.examples)
        np.testing.assert_array_equal(model.w, initial())
        np.testing.assert_array_equal(model.p, np.eye(DIM) / RIDGE)

    def test_switch_gives_fresh_independent_model(self):
        for kind in ('split', 'matched'):
            model = fit('shared')
            source = model.w.copy()
            self.assertTrue(model.examples)
            model.kind = kind
            model.switch()
            self.assertFalse(model.examples)
            self.assertFalse(model.targets.size)
            np.testing.assert_array_equal(model.weights(0), source)
            np.testing.assert_array_equal(model.weights(1), initial())
            np.testing.assert_array_equal(model.p, np.eye(DIM) / RIDGE)
            model.offer(np.ones(DIM), 3, -1)
            model.settle(-1)
            np.testing.assert_array_equal(model.weights(0), source)
            self.assertFalse(np.array_equal(model.w, initial()))

    def test_guard_projection_matches_constrained_quadratic(self):
        model = fit('shared')
        model.switch()
        self.assertEqual(model.anchors.shape, (3, DIM))
        before = model.w.copy()
        x = np.linspace(-2., 1., DIM)
        yes, _, v = model.offer(x, 2, 1)
        q = 1 / (1 + np.exp(-v))
        h = np.linalg.inv(model.p) + q * (1-q) * np.outer(x, x)
        a = model.anchors
        kkt = np.block([[h, a.T], [a, np.zeros((3, 3))]])
        expected = np.linalg.solve(kkt, np.r_[(yes-q)*x, np.zeros(3)])[:DIM]
        step = model.settle(1)
        self.assertGreater(step, 1.e-6)
        np.testing.assert_allclose(model.w - before, expected, atol=1.e-12)
        np.testing.assert_allclose(model.anchors @ model.w, model.targets, atol=1.e-12)
        np.testing.assert_allclose(model.p, np.linalg.inv(h), atol=1.e-12)
        self.assertGreater(model.removed, 1.e-5)

    def test_each_rescaled_update_preserves_anchor_rows(self):
        old = fit('shared')
        for kind in ('equal', 'random', 'far'):
            trial = choose(kind, old, 302)
            start = trial.w.copy()
            trial.offer(np.arange(DIM, dtype=float), 2, 1)
            step = matched_step(trial, -1, .034)
            self.assertAlmostEqual(step, .034, places=12)
            self.assertAlmostEqual(np.linalg.norm(trial.w - start), .034, places=12)
            np.testing.assert_allclose(trial.anchors @ trial.w, trial.targets, atol=1.e-12)

    def test_bootstrap_recomputes_worst_time(self):
        loss = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        counts = np.array([[3, 0, 0], [0, 2, 1], [1, 1, 1]], dtype=float)
        value, samples = worst(loss, counts, np.array([True, True, False]))
        self.assertEqual(value, .5)
        np.testing.assert_allclose(samples, [1., 1., .5])

    def test_frozen_has_no_target_purchases(self):
        a = fit('frozen')
        b = deepcopy(a)
        a.switch()
        _, paid, _ = a.offer(np.zeros(DIM), 2, 1, paired=True)
        self.assertFalse(paid)
        a.settle(None)
        self.assertEqual(a.buys, b.buys)
        np.testing.assert_array_equal(a.w, b.w)

    def test_polarities_can_reuse_same_judgment(self):
        a, b = Student('free', 0), Student('free', 0)
        x = np.linspace(.1, 1., DIM)
        picks = [s.offer(x, i, 1)[0] for i, s in enumerate((a, b))]
        self.assertEqual(picks, [1, 0])
        a.settle(-1)
        b.settle(-1)
        np.testing.assert_array_equal(a.w, b.w)

    def test_stratified_paired_bootstrap(self):
        rng = np.random.default_rng(303)
        z = rng.normal(size=(16, 42))
        source = np.tile([0, 1], 8)
        b = Bootstrap(source, 42, 301, 7)
        for j in range(7):
            np.testing.assert_allclose(b.test[:, j::7].sum(1), 1 / 7)
        mask = np.arange(42) % 7 != 1
        point, reps = b.draw(z, mask, 1)
        self.assertAlmostEqual(point, np.mean(z[source == 1][:, mask]))
        self.assertAlmostEqual(reps[5], np.sum(
            (b.students[1][5] @ z[source == 1]) * b.test[5] * mask) / np.sum(b.test[5] * mask))


if __name__ == '__main__':
    unittest.main()
