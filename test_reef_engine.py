"""E29 local deterministic tests. No model weights, web, CUDA or live engine needed."""
from __future__ import annotations

import unittest

import numpy as np

from experiments import reef_engine as sim
from experiments.reef_engine_dev import paid
from mqr.studies.reef_engine import batch_grad, pack, prior, scores, view
from mqr.studies.reef_engine_compact import Compact, decode, record
from mqr.studies.reef_engine_online import DAMP, Online, one


def sample(j: int = 0) -> tuple:
    b, d, r = sim.opening(4400057 + j, j % 6)
    pair = sim.menu(b, r, 2)
    return b, d, pair


def initial(obs) -> tuple:
    dim = len(obs.delta)
    return prior(dim), np.eye(dim) / DAMP


class FeatureTest(unittest.TestCase):
    def test_reversal_and_direct_sums(self):
        for j in range(7):
            b, d, pair = sample(j)
            before = (b.position_key(), d.rows.copy())
            a, other = view(b, d, pair), view(b, d, pair[::-1])
            self.assertEqual(before, (b.position_key(), d.rows))
            self.assertEqual(a.x.shape, (len(b.legal_moves(include_pass=False)), 73))
            np.testing.assert_array_equal(a.x, other.x)
            np.testing.assert_array_equal(a.delta, -other.delta)
            np.testing.assert_array_equal(a.proximity, -other.proximity)
            w = prior(73)
            for f in (0, 1):
                z, g = one(w, a, f)
                q, t = one(w, other, f)
                self.assertAlmostEqual(z, -q, places=12)
                np.testing.assert_allclose(g, -t, atol=1.e-12)
            mass = np.exp((a.x @ w) / 1.5)
            v = np.log(mass[a.proximity > 0].sum() / mass[a.proximity < 0].sum())
            self.assertAlmostEqual(one(w, a, 1)[0], v, places=12)

    def test_rotation(self):
        b, d, pair = sample(3)
        places = [10 * (p % 10) + 9 - p // 10 for p in range(100)]
        other, memory = type(b)(10), type(d)(8)
        for p in b.move_history:
            other.play(places[p])
            memory.push(places[p])
        a, c = view(b, d, pair), view(other, memory, [places[p] for p in pair])
        for f in (0, 1):
            v, g = one(prior(73), a, f)
            z, h = one(prior(73), c, f)
            self.assertAlmostEqual(v, z, places=12)
            np.testing.assert_allclose(g, h, atol=1.e-12)

    def test_muted_history(self):
        b, d, pair = sample()
        a, muted = view(b, d, pair), view(b, d, pair, False)
        d.rows.reverse()
        self.assertFalse(np.allclose(a.x, view(b, d, pair).x))
        np.testing.assert_array_equal(muted.x, view(b, d, pair, False).x)

    def test_exact_log_odds_gradient(self):
        groups = pack([view(*sample(j)) for j in range(4)])
        rng = np.random.default_rng(523)
        w, v = rng.normal(size=(2, 73))
        eps = 2.e-6
        for f in (0, 1):
            z, g = batch_grad(w, groups, f, 1.5)
            fwd = scores(w + eps * v, groups, f, 1.5)
            rev = scores(w - eps * v, groups, f, 1.5)
            np.testing.assert_allclose(z, scores(w, groups, f, 1.5), atol=1.e-12)
            np.testing.assert_allclose(g @ v, (fwd - rev) / (2 * eps), atol=1.e-8)


class LearningTest(unittest.TestCase):
    def setUp(self):
        self.obs = [view(*sample(j)) for j in range(12)]

    def test_admissible_archive(self):
        b, d, _ = sim.opening(772, 0)
        while len(b.move_history) < 8:
            b.play(b.legal_moves()[0])
        history = b.move_history[:8]
        b2 = type(b)(10)
        for p in history:
            b2.play(p)
        pair = b2.legal_moves()[:2]
        events = [dict(proposals=[[1, True, 3.]], code=1, pair=pair, correct=[1])]
        events.extend([dict(proposals=[[0, False, 9.]])] * 7)
        matched = dict(games={'shared':[dict(events=events, history=history)]})
        items, fees = [[], []], [0, 0]
        paid({'a':matched}, 'shared', items, fees)
        self.assertEqual(fees, [1, 0])
        self.assertEqual(items[0][0][1], -1)
        self.assertFalse(items[1])

    def test_no_unpaid_update_and_tie(self):
        s = Online('shared', initial(self.obs[0]), 0)
        before = s.w.copy(), s.p.copy()
        s.offer(self.obs[0], 0, paired=False)
        with self.assertRaises(ValueError):
            s.offer(self.obs[1], 0)
        with self.assertRaises(ValueError):
            s.settle(1)
        self.assertEqual(s.settle(None), 0.)
        s.offer(self.obs[0], 0, paired=True)
        self.assertEqual(s.settle(0), 0.)
        self.assertEqual(s.buys, 1)
        np.testing.assert_array_equal(before[0], s.w)
        np.testing.assert_array_equal(before[1], s.p)

    def test_unprotected_update(self):
        x = self.obs[3]
        s = Online('free', initial(x), 1)
        w, p = initial(x)
        z, g = one(w, x, 1)
        u = 1. / (1. + np.exp(-z))
        inv = np.linalg.inv(np.linalg.inv(p) + u * (1 - u) * np.outer(g, g))
        a, _, _ = s.offer(x, 2)
        s.settle(2 * a - 1)
        np.testing.assert_allclose(s.p, inv, atol=1.e-12)
        np.testing.assert_allclose(s.w, w + (inv @ g) * (1. - u), atol=1.e-12)

    def test_retraction(self):
        for old in (0, 1):
            s = Online('shared', initial(self.obs[0]), old)
            for x in self.obs[:6]:
                s.offer(x, 2 * old, paired=True)
                s.settle(1)
            s.switch()
            self.assertEqual(len(s.targets), 3)
            before = s.w.copy()
            for x in self.obs[6:]:
                s.offer(x, 2 * (1 - old), paired=True)
                s.settle(-1)
                np.testing.assert_allclose(s.targets, s.constraint(s.w)[0], atol=1.1e-11, rtol=0.)
            self.assertEqual(s.rejected, 0)
            self.assertGreater(np.linalg.norm(s.w - before), 1.e-5)
            if old == 1:
                self.assertGreater(s.retractions, 0)

    def test_reset_independent_of_old_receipts(self):
        for kind in ('matched', 'split'):
            students = [Online(kind, initial(self.obs[0]), 0) for _ in range(2)]
            for i, student in enumerate(students):
                for x in self.obs[:6]:
                    student.offer(x, 0, paired=True)
                    student.settle(1 - 2 * i)
                old = student.w.copy()
                student.switch()
                self.assertFalse(student.examples)
                self.assertIsNone(student.anchors)
                self.assertEqual(len(student.targets), 0)
                np.testing.assert_array_equal(student.w, prior(73))
                for x in self.obs[6:]:
                    student.offer(x, 2, paired=True)
                    student.settle(-1)
                np.testing.assert_array_equal(student.weights(0), old)
            np.testing.assert_array_equal(students[0].w, students[1].w)
            np.testing.assert_array_equal(students[0].p, students[1].p)
            self.assertFalse(np.allclose(students[0].old, students[1].old))

    def test_compact_records(self):
        for j, x in enumerate(self.obs):
            b, d, pair = sample(j)
            raw = record(b.move_history, pair, -1)
            y, label = decode(raw)
            self.assertEqual(label, -1)
            np.testing.assert_array_equal(x.x, y.x)
            np.testing.assert_array_equal(x.delta, y.delta)
            with self.assertRaises(ValueError):
                decode(raw[:-1])

    def test_lossless_protection(self):
        for old in (0, 1):
            dense = Online('shared', initial(self.obs[0]), old)
            mini = Compact(initial(self.obs[0]), old)
            for j, a in enumerate(self.obs):
                b, d, pair = sample(j)
                code = 2 * (old if j < 6 else 1 - old)
                expected = dense.offer(a, code)
                self.assertEqual(expected, mini.observe(b.move_history, pair, a, code))
                ok = 1 if j < 6 else -1
                answer = ok if expected[1] else None
                self.assertEqual(dense.settle(answer), mini.settle(answer))
                np.testing.assert_array_equal(dense.targets, mini.targets)
                np.testing.assert_array_equal(dense.w, mini.w)
                np.testing.assert_array_equal(dense.p, mini.p)
            self.assertEqual(len(mini.receipts), 3)
            self.assertLess(mini.size(), dense.size())

    def test_curriculum(self):
        self.assertEqual(sum(sim.curriculum(seed)[0] for seed in sim.SEEDS), 8)
        for seed in sim.SEEDS:
            source, stream = sim.curriculum(seed)
            self.assertEqual({t // 2 for t, _ in stream[:48]}, {source})
            self.assertEqual({t // 2 for t, _ in stream[48:96]}, {1-source})
            self.assertEqual({t // 2 for t, _ in stream[96:]}, {source})
            self.assertTrue(all(k in (0, 1) for _, k in stream))


if __name__ == '__main__':
    unittest.main()

