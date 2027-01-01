"""Offline invariants for opaque transfer, legal interventions and paid admissions."""
import random
import unittest

import numpy as np

from experiments.fjord_scale import Lesson, cube, panel, replay, school
from mqr.studies.fjord_scale import (ALL, ARMS, COUNT, INDEX, STEPS, Learner, Race,
                                     State, code_for, lags_of, masses, response)

FULL = 2**32-1
HISTORY = list(range(32))
PAIR = (96, 40)


def question(p, name, history=HISTORY, pair=PAIR):
    p.start()
    for point in history:
        p.observe(point)
    return p.offer(name, pair)


class Dictionary(unittest.TestCase):
    def test_unambiguous_signed_encoding(self):
        for k in range(COUNT):
            lags = lags_of(k)
            self.assertEqual(code_for(lags, k & 1), k)
            self.assertEqual(tuple(INDEX[k]), lags*3 if k < 64 else lags)
        for lags in ((8, 9, 13), (3, 2), (32,), (-1,)):
            with self.assertRaises(ValueError):
                code_for(lags, 0)

    def test_mass_is_fixed_before_feedback(self):
        saved = {0, 1, 2, 16, 62, 64, 99, 124, 2014}
        for policy in ARMS:
            p = masses(ALL, saved, policy)
            self.assertAlmostEqual(p.sum(), 1., places=14)
            self.assertTrue((p > 0.).all())
            part = ALL[::7]
            np.testing.assert_array_equal(p[part], masses(part, saved, policy))
        unlinked = masses(ALL, {0, 16, 32}, 'flat')
        learned = masses(ALL, {0, 16, 32}, 'transfer')
        self.assertAlmostEqual(unlinked[64], unlinked[-1])
        self.assertGreater(learned[64], learned[-1])
        self.assertEqual(learned[64], learned[65])
        self.assertAlmostEqual(learned[64:].sum(), .65)

    def test_scalar_matches_candidate_votes_and_signed_complement(self):
        rng = random.Random(75)
        race = Race()
        race.extend(FULL, {2, 18, 42}, 'transfer')
        for _ in range(5):
            bits = sum((rng.randrange(2)+1) << (2*j) for j in range(32))
            votes, _ = race.commit(bits)
            np.testing.assert_array_equal(votes, [response(k, bits) for k in range(COUNT)])
            self.assertTrue((votes[1::2] != votes[::2]).all())

    def test_no_backfill_after_growth(self):
        old = {0, 18, 40}
        race = Race()
        tiny = 255 | (1 << 9) | (1 << 20)
        race.extend(tiny, old, 'transfer')
        self.assertEqual(len(race.ids), 20+16)
        race.update(race.commit(0), 1)
        before, keys = race.score.copy(), race.ids.copy()
        race.extend(FULL, old, 'transfer')
        np.testing.assert_array_equal(race.score[keys], before)
        other = np.setdiff1d(ALL, keys)
        np.testing.assert_array_equal(race.score[other], np.log(masses(ALL, old, 'transfer')[other]))
        self.assertTrue((race.gain[other] == 0).all())
        with self.assertRaises(ValueError):
            race.extend(tiny, old, 'transfer')

    def test_fair_null_evidence(self):
        expected = []
        for y in (0, 1):
            race = Race()
            race.extend(FULL, {0, 16, 32}, 'transfer')
            prior = np.exp(race.score)
            race.update(race.commit(12345), y)
            expected.append(np.exp(race.score))
        np.testing.assert_allclose(np.mean(expected, axis=0), prior, atol=1.e-15, rtol=0.)

    def test_only_legal_opaque_compositions(self):
        known, blocks = school(22617)
        self.assertEqual(len(known), 34)
        self.assertEqual(len({k.key for k in known}), 34)
        sources = {x.lags[0] for x in known if x.group == 'A'}
        self.assertEqual(len(sources), 9)
        x = [t for t in known if t.group == 'X']
        self.assertEqual(len(set(t.lags for t in x)), 18)
        self.assertTrue(all(set(t.lags) <= sources for t in x))
        self.assertTrue(all(set(t.lags).isdisjoint(sources) for t in known if t.group == 'U'))
        self.assertEqual(sum(len(seq) for _, seq in blocks), 1838)
        self.assertEqual(sum(kind == 'return' for kind, _ in blocks), 21)

    def test_cross_depth_cube_has_no_suffix_or_action_leak(self):
        t = Lesson('opaque', 'X', (4, 9, 17), 1)
        h, pair = cube(t, random.Random(125))
        self.assertEqual(len(h), 8)
        self.assertEqual(len({replay(a).position_key() for a in h}), 1)
        for i in range(4):
            self.assertEqual(h[i][-16:], h[i+4][-16:])
            self.assertNotEqual(t.answer(h[i], pair), t.answer(h[i+4], pair))
        rows, _ = panel(t, 789, 2)
        for g in rows:
            for k in range(64):
                self.assertEqual(sum(response(k, v) == y for v, y in g), 4)


class Temporal(unittest.TestCase):
    def test_temporal_commit_and_payment(self):
        p = Learner('transfer')
        with self.assertRaises(ValueError):
            p.offer('q', PAIR)
        q = question(p, 'q')
        self.assertTrue(q.buy)
        old = p.trial.score.copy()
        for call in (p.start, lambda: p.settle(None), lambda: p.settle(1), lambda: p.offer('b', PAIR)):
            with self.assertRaises(ValueError):
                call()
        np.testing.assert_array_equal(p.trial.score, old)
        self.assertEqual(p.state.width, 8)
        p.settle(False)
        self.assertEqual((p.state.width, p.state.filled), (32, 0))
        self.assertEqual(p.cost['paid'], 1)
        self.assertEqual(p.trial.mask, 255)
        question(p, 'q')
        self.assertEqual(p.trial.mask, FULL)
        p.settle(True)

    def test_no_gain_freezes_route(self):
        p = Learner('transfer')
        for _ in range(STEPS):
            q = question(p, 'novel')
            self.assertTrue(q.buy)
            report = p.settle(True)
        self.assertEqual(report['decision'], 'freeze')
        self.assertIsNone(p.routes['novel'])
        self.assertFalse(question(p, 'novel').buy)
        p.settle(None)
        self.assertEqual(p.cost['paid'], STEPS)

    def test_sparse_protection_first_return_and_negative_control(self):
        t = Lesson('old', 'X', (1, 8, 30), 1)
        h, pair = cube(t, random.Random(57))
        for mode in ('transfer', 'queue', 'cold'):
            hits = 0
            for a in h:
                p = Learner(mode)
                p.routes = {'old': t.code(), 'recent': 0}
                p.active = 'recent'
                p._resize('readout', 8, 'recent')
                self.assertEqual(len(p.values), 0 if mode == 'cold' else 2)
                q = question(p, 'old', a, pair)
                self.assertEqual(q.cold, mode == 'cold')
                self.assertFalse(q.buy)
                hits += int(q.choice == t.answer(a, pair))
                p.settle(None)
                self.assertEqual(p.cost['wake'], 1)
                self.assertEqual(question(p, 'old', a, pair).choice, t.answer(a, pair))
                p.settle(None)
            self.assertEqual(hits, 4 if mode == 'cold' else 8)

    def test_every_code_can_be_read_through_compact_pins(self):
        rng = random.Random(22609)
        p = Learner('transfer')
        for k in range(COUNT):
            p.routes = {'k': k}
            p._resize('readout', 8, 'k')
            self.assertLessEqual(len(p.pins), 2)
            h = rng.sample(range(100), 34)
            state = State(32)
            state.start()
            for point in h[:32]:
                state.observe(point)
            pair = tuple(h[-2:])
            expected = response(k, state.votes(pair))
            self.assertEqual(question(p, 'k', h[:32], pair).choice, expected)
            p.settle(None)


if __name__ == '__main__':
    unittest.main()

