"""Deterministic offline controls for selective transfer and budget conservation."""
import itertools
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from analysis.sounder_trace import replay
from experiments.sounder_live import Archive
from experiments.sounder_study import LIMITS, caps, game, schedule, seven
from mqr.studies.lagoon_agent import DIM
from mqr.studies.shoal_pilot import Pilot
from mqr.studies.sounder_agent import SHARE, Selector, one_change, update_credit
from mqr.studies.sounder_fund import Review, allowance


class White:
    def reply(self, board):
        return board.legal_moves(include_pass=False)[0]


class Sounder(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(26007)
        self.x = np.eye(3, DIM)

    def test_transition(self):
        rows = np.eye(3, 8)
        d = one_change(list(rows), .42)
        self.assertAlmostEqual(d[0, 1, 2], .58)
        self.assertEqual(np.count_nonzero(d), 22)
        self.assertAlmostEqual(d.sum(), 1.)
        self.assertAlmostEqual(d[0, 1, 3], .02)
        self.assertEqual(d[1, 2, 3], 0.)

    def test_receipts_equal_direct_likelihood(self):
        pi = self.rng.dirichlet(np.ones(512), 4).reshape(4, 8, 8, 8)
        w = self.rng.dirichlet(np.ones(4))
        start = np.einsum('i,ijkl->jkl', w, pi)
        p = start.copy()
        joint = np.ones_like(p)
        for _ in range(28):
            yes = self.rng.random(p.shape) < p.max() + .3
            likelihood = np.where(yes, .94, .06)
            p *= likelihood
            p /= p.sum()
            joint *= likelihood
        after, delta = update_credit(w, pi, start, p)
        mass = np.array([(a * joint).sum() for a in pi])
        np.testing.assert_allclose(delta, np.log(mass / (mass @ w)), atol=1.e-13)
        np.testing.assert_allclose(after, .95 * w * mass / (mass @ w) + .0125, atol=1.e-13)
        self.assertGreaterEqual(after.min(), .0125)

    def test_switching_evidence_exact_path_sum(self):
        forecasts = self.rng.random((5, 4)) + .005
        a = np.full(4, .25)
        records = []
        for i, f in enumerate(forecasts):
            r = f/(a @ f)
            records.append(dict(ratio=np.log(r), context=0))
            a = (1. - SHARE)*a*r + SHARE/4.
        value = replay(records, 'learn')['total']
        total = 0.
        for path in itertools.product(range(4), repeat=len(forecasts)):
            prob = .25
            for i, j in enumerate(path):
                if i:
                    prob *= SHARE/4 + (1-SHARE)*(path[i-1] == j)
                prob *= forecasts[i, j]
            total += prob
        self.assertAlmostEqual(value, math.log(total) - np.log(forecasts.mean(1)).sum(), places=12)

    def test_no_feedback_no_credit(self):
        a = Selector()
        a.begin(self.x)
        self.assertRaises(ValueError, a.begin, self.x)
        for v in range(32):
            a.push(v)
        a.act([(37, 73)])
        self.assertRaises(ValueError, a.finish)
        a.receipt(None)
        a.finish()
        a.finish()
        np.testing.assert_array_equal(a.credit, np.full((2, 4), .25))
        self.assertFalse(any(len(h.targets) for h in a.hints))
        self.assertEqual(a.meter['paid'], 0)

    def test_budget_and_frozen_fallback(self):
        rows, _ = schedule(26012)
        s = Selector()
        t = rows[0].task
        x = np.stack([seven()[w] for w in t.text])
        s.begin(x, 12)
        before = s.infer(x[None])
        for i in range(3):
            game(s, t, 444 + i)
        self.assertEqual(s.n, 12)
        self.assertTrue(s.settled)
        self.assertFalse(s.accepted)
        self.assertTrue(all(len(h.targets) == 1 for h in s.hints))
        self.assertFalse(any(len(c.labels) for c in s.channels))
        np.testing.assert_array_equal(s.infer(x[None]), before)
        state = s.credit.copy()
        s.finish()
        np.testing.assert_array_equal(s.credit, state)

    def test_strategy_equivalence(self):
        rows, _ = schedule(26011)
        for mode in ('off', 'soft'):
            a, b = Selector(mode), Pilot(mode)
            for i, c in enumerate(rows[:6]):
                x = np.stack([seven()[w] for w in c.task.text])
                a.begin(x)
                b.begin(x)
                np.testing.assert_allclose(a.mass, b.mass, rtol=1.e-12)
                for k in range(3):
                    self.assertEqual(game(a, c.task, i*3+k), game(b, c.task, i*3+k))
                a.finish()
                b.finish()

    def test_same_review_freezes_without_certification(self):
        a = Review()
        a.begin(self.x)
        a.n = 2
        a.mass.fill(.0002/511)
        a.mass[a.incumbent] = .9998
        a.pending = np.ones((8, 8, 8), dtype=bool), 1
        a.receipt(True)
        self.assertFalse(a.accepted)
        self.assertTrue(a.reviewed and a.settled)
        self.assertEqual(a.meter['accepted'], 0)
        self.assertFalse(any(len(c.labels) for c in a.channels))
        self.assertEqual(a.q, (0, 8, 24))

    def test_no_credit_without_payment(self):
        a = Review()
        a.begin(self.x, 0)
        self.assertTrue(a.settled and not a.accepted)
        self.assertEqual(a.meter['paid'], 0)
        self.assertFalse(any(len(h.targets) for h in a.hints))
        for invalid in (-1, True, 49):
            self.assertRaises(ValueError, a.begin, self.x, invalid)

    def test_budget_liquidity(self):
        limits = caps(26009, 116, 0)
        for i in range(0, 116, 4):
            self.assertEqual(sorted(limits[i:i+4]), list(LIMITS))
        for rate in (18, 20):
            for p in ('pool', 'fixed', 'roll'):
                paid = 0
                for i in range(116):
                    n = allowance(p, rate, 116, i, paid)
                    self.assertGreaterEqual(n, 0)
                    self.assertLessEqual(n, 48)
                    paid += n
                    if p == 'roll':
                        self.assertLessEqual(paid, (i+7) * rate)
                    if p == 'pool':
                        self.assertGreaterEqual(116 * rate-paid, (115-i) * 12)
                self.assertEqual(paid, rate*116)

    def test_restart_during_decision_and_after_correction(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'live.dat'
            a = Archive(path, 26810, White())
            words = list(seven())[:3]
            self.assertRaises(ValueError, a.handle, dict(version=a.version, op='play',
                                                         text=words, signal='train33'))
            self.assertFalse(path.exists())
            v = a.handle(dict(version=a.version, op='play', text=words, signal='train16'))
            self.assertEqual(v['cap'], 16)
            self.assertTrue(v['pending'])
            self.assertEqual(a.view(), Archive(path, 1, None).view())
            p = a.version
            a.handle(dict(op='mark', correct=False, version=p))
            self.assertRaises(ValueError, a.handle, dict(op='correct', version=p))
            a.handle(dict(op='correct', version=a.version))
            b = Archive(path, 9, None)
            self.assertEqual(a.view(), b.view())
            self.assertEqual(b.view()['paid'], 1)
            self.assertFalse(b.view()['correctable'])
            self.assertTrue(b.view()['last']['mark'])


if __name__ == '__main__':
    unittest.main()
