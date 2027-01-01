"""Offline E28 payment, causal scoring, transfer and residual update checks."""

from __future__ import annotations

from itertools import product
import json
import random
import unittest

import numpy as np

from experiments import dune_engine as live
from experiments.dune_engine_score import crossing
from experiments.dune_engine_ceiling import envelope
from experiments.dune_engine_continuous import paid
from mqr.studies.buoyant_engine import features, rule
from mqr.studies.dune_engine import PRIOR, RATE, Student, public_scores, signs
from mqr.studies.dune_engine_pretrain import D, RIDGE, Head, Learner, receipts


class OnlineTests(unittest.TestCase):
    def test_locks_and_lesson_separation(self):
        self.assertEqual(live.digest(live.PLAN), live.LOCK)
        self.assertEqual(live.digest(live.TEXTFILE), live.LANGUAGE)
        self.assertEqual(len(set(sum(live.TEXT, ()))), 16)
        for seed in live.SEEDS:
            q = live.curriculum(seed)
            self.assertEqual(len(q), 104)
            self.assertEqual(sorted(q[j][0] for j in range(0, 96, 24)), list(range(4)))
            self.assertNotEqual(q[0][0] // 2, q[24][0] // 2)
            self.assertEqual(sorted(a for a, _ in q[-8:]), sorted(list(range(4)) * 2))
            self.assertTrue(all(k < 2 for _, k in q))

    def test_comparison_is_ternary(self):
        v = dict(ref=12, probabilities=[0.001, 0.002])
        self.assertEqual([live.answer(q, [11, 44], v) for q in range(4)], [1, 0, 0, 1])
        v['probabilities'] = [0.0, 0.0]
        self.assertEqual([live.answer(q, [11, 13], v) for q in range(4)], [-1] * 4)
        s = Student('shared')
        before = s.weights(0)
        self.assertTrue(s.offer(np.ones(9), 0)[1])
        self.assertEqual(s.settle(0), 0.0)
        self.assertEqual(s.fee(), 1)
        np.testing.assert_array_equal(before, s.weights(0))

    def test_fixed_prior_and_teacher_timing(self):
        b, d = live.beginning(525, 0, None)
        pair = live.menu(b, random.Random(11), 2)
        z = public_scores(b, d, pair)
        self.assertEqual(z[0], rule(features(b, d, pair)))
        np.testing.assert_allclose(z, -public_scores(b, d, pair[::-1]), atol=1.0e-13)
        keys = json.loads(live.TEXTFILE.read_text())['keys']
        a = Student('shared')

        class Judge:
            calls = 0

            def raw_policy(self, board):
                assert a.pending is not None
                assert len(board.move_history) == live.AT[self.calls]
                self.calls += 1
                return [0.0] * 101

        teacher = Judge()
        g = live.game(330, 0, None, live.curriculum(330), [a], keys, teacher, None)
        self.assertEqual(g['history'][-2:], [100, 100])
        self.assertEqual(teacher.calls, 8)
        self.assertEqual(a.fee(), sum(e['proposals'][0][1] for e in g['events']))

    def test_mixture_uses_only_purchased_outcomes(self):
        z = np.arange(9) - 4.0
        s = Student('shared')
        before = s.weights(2)
        choice, buy, _ = s.offer(z, 0)
        self.assertTrue(buy)
        with self.assertRaises(ValueError):
            s.offer(z, 1)
        with self.assertRaises(ValueError):
            s.settle(True)
        s.settle(-1)
        expected = np.exp(PRIOR - RATE * (signs(z) != (1 - 2 * choice)))
        np.testing.assert_allclose(s.weights(1), expected / expected.sum(), atol=1.0e-14)
        np.testing.assert_array_equal(before, s.weights(3))
        self.assertFalse(s.offer(z, 0, review=True)[1])
        with self.assertRaises(ValueError):
            s.settle(0)
        s.settle(None)
        self.assertEqual(s.fee(), 1)

    def test_periodic_audit_and_censoring(self):
        student = Student('local')
        paid = []
        for _ in range(12):
            _, buy, _ = student.offer(np.ones(9), 0)
            paid.append(buy)
            student.settle(1 if buy else None)
        self.assertEqual(paid, [True] * 6 + [False, True, False, False, False, True])
        self.assertEqual(crossing([0.81, 0.6, 0.8]), (0, 2))
        self.assertEqual(crossing([0.75, 0.79]), (25, 25))


class CeilingTests(unittest.TestCase):
    def test_bruteforce_all_binary_lookups_including_ties_and_complements(self):
        # A feature, its reversal, repeated contradictory outcomes and one tied teacher.
        keys = [(1, 1), (1, -1), (-1, -1), (-1, 1)]
        ids = [0, 0, 1, 2, 3, 3, 3]
        x = np.array([keys[i] for i in ids])
        for labels in product((0, 1), repeat=6):
            y = np.array([*labels, -1])
            bounds = envelope(x, y)
            reverse = envelope(-x, np.where(y < 0, -1, 1 - y))
            self.assertEqual(bounds, reverse)
            candidates = dict(ordered=[], antisymmetric=[])
            for table in product((0, 1), repeat=4):
                correct = sum(table[i] == t for i, t in zip(ids, y) if t >= 0)
                candidates['ordered'].append(correct)
                if table[0] != table[2] and table[1] != table[3]:
                    candidates['antisymmetric'].append(correct)
            for mode, values in candidates.items():
                self.assertEqual(bounds[mode]['attainable'], max(values))
                self.assertEqual(bounds[mode]['half_rate'], (max(values) + 0.5) / 7)

    def test_continuous_replay_has_no_teacher_access_when_unpaid(self):
        # No truth fields exist for the skipped question.
        data = dict(
            games=dict(
                warm=[
                    dict(
                        events=[
                            dict(proposals=[[1, False, -1.0]]),
                            dict(proposals=[[1, True, 0.1]], code=2, x=[0.1] * 9, correct=[1]),
                            dict(proposals=[[1, True, 0.3]], code=3, x=[0.7] * 9, correct=[0]),
                        ]
                    )
                ]
            )
        )
        observations = list(paid(data, 'warm'))
        self.assertEqual([(q, y) for q, _, y in observations], [(1, 1), (1, 0)])
        np.testing.assert_array_equal(observations[0][1], np.full(9, 0.1))


class WarmupTests(unittest.TestCase):
    def test_receipts_ignore_private_information_and_ties(self):
        class OnlyPurchased(dict):
            def __getitem__(self, key):
                if key != 'proposals':
                    raise AssertionError('Unpaid fields read')
                return super().__getitem__(key)

        events = [
            OnlyPurchased(proposals=[[1, False, 1.0]]),
            dict(proposals=[[0, True, 0.2]], correct=[0]),
            dict(proposals=[[0, True, 0.1]], correct=[-1], code=3, x=[1.0] * 9),
        ]
        examples, paid = receipts({'1': dict(games=dict(shared=[dict(events=events)]))})
        self.assertEqual((paid, len(examples[0]), len(examples[1])), (2, 0, 1))
        self.assertEqual(examples[1][0][1], -1)

    def test_exact_constrained_ridge_and_frozen_anchor(self):
        rng = np.random.default_rng(3412)
        x = rng.choice([-1.0, 1.0], (60, D))
        y = rng.choice([-1, 1], 60)
        examples = list(zip(x[:40], y[:40]))
        h = Head(examples, True)
        w0 = h.w.copy()
        self.assertEqual(len(h.anchors), 3)
        self.assertLess(np.linalg.norm(h.anchors @ h.p), 1.0e-12)
        for a, t in zip(x[40:], y[40:]):
            h.train(a, int(t))
        self.assertGreater(np.linalg.norm(h.w - w0), 0.001)
        np.testing.assert_allclose(h.anchors @ h.w, h.anchors @ w0, rtol=0, atol=1.0e-12)
        # Independent equality-constrained batch optimum.
        kkt = np.block([[x.T @ x + RIDGE * np.eye(D), h.anchors.T], [h.anchors, np.zeros((3, 3))]])
        rhs = np.r_[x.T @ y + RIDGE * 0.35 * np.eye(D)[0], h.values]
        np.testing.assert_allclose(np.linalg.solve(kkt, rhs)[:D], h.w, rtol=0, atol=1.0e-12)

    def test_no_review_updates_or_cross_family_changes(self):
        s = Learner('warm', [[], []])
        first = s.weights(1).copy()
        choice, buy, _ = s.offer(np.ones(D), 3)
        self.assertEqual((choice, buy), (0, True))
        s.settle(-1)
        np.testing.assert_array_equal(s.weights(1), first)
        self.assertFalse(s.offer(np.ones(D), 0, True)[1])
        s.settle(None)
        self.assertEqual(s.fee(), 1)


if __name__ == '__main__':
    unittest.main()
