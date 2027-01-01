"""Offline cross-checks for the 4/6/7 decision, noisy receipts and isolated probes."""
from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from analysis.sail_theory import MASKS, PAIR, decode, opening
from experiments import sail_calibration as study
from experiments import sail_guard as replica
from mqr.studies.sail_agent import Learner
from mqr.studies.sail_calibration import Calibration, belief
from mqr.studies.sail_guard import Guard, identify, verdict


def reply(history: tuple, choice: int, h: int, bad: bool = False) -> bool:
    """Independent distance oracle. Left and right probes lie on the same row."""
    near = int(history[-1-h//2] % 10 >= 5)
    return (choice == (near ^ (h % 2))) ^ bad


def complete(guard: Guard, key: tuple, h: int, policy: str = 'guard',
             flip: int = -1) -> tuple:
    guard.start(key, policy)
    for step in range(7):
        history, choice = guard.ask()
        outcome = guard.settle(reply(history, choice, h, step == flip))
        if outcome is not None:
            return step+1, *outcome
    raise AssertionError('Seven probes must produce an answer')


class CalibrationTest(unittest.TestCase):
    def test_posterior_and_receipts(self) -> None:
        prior = belief(.37, None, None)
        student = Calibration(prior, 7)
        before = prior.copy()
        for step in range(7):
            hist, action = student.ask(MASKS[step])
            self.assertEqual(hist, opening(MASKS[step]))
            for malformed in (None, 1, 'yes', np.bool_(False)):
                with self.assertRaises(ValueError):
                    student.settle(malformed)
            with self.assertRaises(ValueError):
                student.ask()
            self.assertEqual(len(student.bits), step)
            np.testing.assert_array_equal(student.q, before)
            actual = reply(hist, action, 15, step == 2)
            likelihood = np.array([.94 if reply(hist, action, h) == actual else .06
                                   for h in range(16)])
            before *= likelihood
            before /= before.sum()
            student.settle(actual)
            with self.assertRaises(ValueError):
                student.settle(actual)
            np.testing.assert_allclose(student.q, before, atol=1e-14, rtol=0.)
        self.assertTrue(student.ready)
        np.testing.assert_array_equal(prior, belief(.37, None, None))
        with self.assertRaises(ValueError):
            student.ask()

    def test_integer_prior_and_decision_floor(self) -> None:
        q = np.eye(16, dtype=int)[13]
        self.assertTrue(Calibration(q, 0).ready)
        student = Calibration(q, 1)
        self.assertFalse(student.ready)
        student.ask()
        student.settle(False)
        self.assertTrue(student.ready)
        self.assertEqual(student.bits, [0])
        np.testing.assert_array_equal(student.q, q)

    def test_malformed_prior(self) -> None:
        for q in (np.ones(16), np.zeros(16), np.ones(15)/15, np.full(16, np.nan)):
            with self.assertRaises(ValueError):
                Calibration(q)
        with self.assertRaises(ValueError):
            Calibration(np.ones(16)/16, 4)

    def test_install_keeps_frozen_and_disjoint_histories(self) -> None:
        live = Learner(lambda _: SimpleNamespace(logit=0.), 0)
        for j in range(8):
            live.observe(j)
        rows = live.delay.rows.copy()
        old = np.ones((8, 2))/16
        item = ('near', 'pool')
        live.sealed[item] = old.copy(), 2
        disjoint = ('far', 'hill')
        live.recent = {disjoint: old, ('near', 'hill'): old, ('far', 'pool'): old}
        cal = Calibration(np.ones(16)/16, 7)
        with self.assertRaises(ValueError):
            cal.install(live, item)
        for m in MASKS[:7]:
            hist, action = cal.ask(m)
            cal.settle(reply(hist, action, 2))
        live.offer(*item, PAIR)
        with self.assertRaises(ValueError):
            cal.install(live, item)
        live.settle(True if live.pending[4] else None)
        live.recent = {disjoint: old, ('near', 'hill'): old, ('far', 'pool'): old}
        self.assertEqual(cal.install(live, item), 2)
        self.assertEqual(live.delay.rows, rows)
        self.assertEqual(set(live.recent), {item, disjoint})
        np.testing.assert_array_equal(live.sealed[item][0], old)
        np.testing.assert_array_equal(live.recent[disjoint], old)
        np.testing.assert_array_equal(live.recent[item].ravel(), cal.q)
        self.assertFalse(np.shares_memory(live.recent[item], cal.q))


class GuardTest(unittest.TestCase):
    def test_malformed_and_cancelled_transactions(self) -> None:
        g = Guard()
        for item in ((), ('near',), (' ', 'pool'), (0, 1), None):
            with self.assertRaises(ValueError):
                g.start(item)
            self.assertIsNone(g.key)
        g.start(('near', 'pool'))
        with self.assertRaises(ValueError):
            g.settle(True)
        with self.assertRaises(ValueError):
            g.start(('far', 'hill'))
        g.ask()
        with self.assertRaises(ValueError):
            g.settle(0)
        self.assertEqual(g.count, 0)
        self.assertIsNone(g.settle(True))
        g.ask()
        g.cancel()
        self.assertEqual(g.count, 1)
        self.assertEqual(g.current, ({}, {}))
        self.assertEqual(g.first, ({}, {}))
        with self.assertRaises(ValueError):
            g.settle(False)
        self.assertEqual(complete(g, ('far', 'hill'), 4), (6, 4, 'learn'))

    def test_guard_full_wake_and_recombination(self) -> None:
        g = Guard()
        self.assertEqual(complete(g, ('A', 'X'), 2), (6, 2, 'learn'))
        self.assertEqual(complete(g, ('B', 'Y'), 15), (6, 15, 'learn'))
        original = deepcopy(g.first)
        self.assertEqual(complete(g, ('A', 'Y'), 14), (4, 14, 'reuse'))
        self.assertEqual(complete(g, ('A', 'Y'), 14, 'full'), (6, 14, 'reuse'))
        self.assertEqual(complete(g, ('A', 'Y'), 9), (6, 9, 'learn'))
        self.assertEqual(Guard.lookup(g.current, ('B', 'Y')), 9)
        self.assertEqual(Guard.lookup(g.current, ('A', 'X')), 3)
        clone = deepcopy(g)
        self.assertEqual(complete(g, ('A', 'Y'), 14, 'wake'), (4, 14, 'wake'))
        self.assertEqual(complete(clone, ('A', 'Y'), 14), (6, 14, 'wake'))
        self.assertEqual(g.first, original)
        self.assertEqual(clone.first, original)
        self.assertEqual(g.count, 32)

    def test_one_error_can_reinforce_stale_proposal(self) -> None:
        g = Guard()
        key = ('A', 'X')
        complete(g, key, 0)
        # 2 differs from 0 in the second prefix bit. A single wrong vote there
        # causes an erroneous early stop, while the full strategy recovers.
        self.assertEqual(complete(g, key, 2, flip=1), (4, 0, 'reuse'))
        self.assertEqual(complete(g, key, 2, 'full', flip=1), (7, 2, 'learn'))

    def test_all_prefixes_and_nonbinary_receipts(self) -> None:
        for n in range(8):
            with self.assertRaises(ValueError):
                verdict([0]*n+[2], (0,))
            for v in range(1 << n):
                prefix = [v >> j & 1 for j in range(n)]
                self.assertEqual(verdict(prefix, ()), decode(tuple(prefix)))
                if n == 4:
                    h = identify(prefix)
                    self.assertEqual(verdict(prefix, (h,)), h)
                    self.assertIsNone(verdict(prefix, (h ^ 1,)))

    def test_exact_conditional_cost_and_reliability(self) -> None:
        p, q = .06, .94
        s = q**7 + 7*p*q**6
        base = 7 - (q**6 + 3*q**4*p**2 + 8*q**3*p**3 + 3*q**2*p**4 + p**6)
        rows = replica.verify()
        self.assertEqual(sum(x['pairs'] for x in rows.values()), 256)
        for d, row in rows.items():
            # By linearity target may be fixed to 0. Four-bit agreement is
            # necessary but insufficient for intersection with six-bit stopping.
            counts = []
            for other in range(16):
                diff = [(other & 1) ^ ((m & (other >> 1)).bit_count() & 1)
                        for m in MASKS[:6]]
                if sum(diff[:4]) == d:
                    counts.append(sum(diff))
            self.assertEqual(row['pairs'], 16*len(counts))
            cost = [base-3*p**d*q**(4-d)+p**e*q**(6-e) for e in counts]
            hit = s + (d == 0)*q**4*(3*p**2*q+p**3) - (d == 1)*p*q**6
            for field, expected in (('minimum', min(cost)), ('maximum', max(cost))):
                np.testing.assert_allclose(row[field], [hit, expected], rtol=0., atol=1e-12)


class ProtocolTest(unittest.TestCase):
    def test_replication_and_holdout_with_offline_semantic_stub(self) -> None:
        lang = {text: SimpleNamespace(logit=.4) for pair in study.REQUESTS for text in pair}
        with patch.object(study, 'language', return_value=lang):
            first = study.run(97)
        with patch.object(replica, 'language', return_value=lang):
            second = replica.run(97)
        for mode in replica.MODES:
            self.assertEqual(second[mode]['stable'][:2], second[mode]['change'][:2])
        for domain in ('stable', 'change'):
            for z in range(6):
                for i in range(8):
                    for mode in ('independent', 'reuse', 'check'):
                        self.assertEqual(second[mode][domain][z][i][:4], first[mode][domain][z][i][:4])
                    fixed = first['code'][domain][z][i]
                    full = second['full'][domain][z][i]
                    self.assertEqual(fixed[0], 7)
                    self.assertIn(full[0], (6, 7))
                    self.assertEqual(full[1:4], fixed[1:4])
                    for mode in study.MODES:
                        row = first[mode][domain][z][i]
                        self.assertEqual(3*row[0], len(bytes.fromhex(row[-1])))


if __name__ == '__main__':
    unittest.main()
