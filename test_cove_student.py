"""Offline invariants of E36 allocation, transfers, causal action and protection."""
from __future__ import annotations

from itertools import product
import unittest

import numpy as np

from experiments.cove_shift import schedule
from mqr.studies.cove_shift import Changing, survival
from mqr.studies.cove_student import (
    BASIS, COLUMNS, FORMS, Lane, Lesson, NOISE, Q, RATIOS,
    Student, UNIFORM, WIDTH, prior, votes,
)


class CoveTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(360101)

    def test_orthogonal_and_seventh_alias(self):
        for r in (Q, BASIS):
            np.testing.assert_allclose(r.T @ r, np.eye(6), atol=2.e-15)
        np.testing.assert_allclose(np.linalg.matrix_power(Q, 6), -np.eye(6), atol=2.e-15)

    def test_dynamic_blocks(self):
        x = self.rng.normal(size=(17, COLUMNS))
        a = Lane()
        for j,v in enumerate(x):
            self.assertEqual(j, a.write(v))
            self.assertEqual(len(a.blocks), j//6 + 1)
            for k in range(j+1):
                np.testing.assert_allclose(a.read(k), x[k], atol=4.e-15)
        np.testing.assert_allclose(a.scores(), np.round(x[:, -FORMS:], 9).sum(0), atol=1.e-8)
        for i in (-1, 17):
            with self.assertRaises(IndexError):
                a.read(i)
        with self.assertRaises(ValueError):
            a.write(np.full(COLUMNS, np.nan))

    def test_rank_and_ties(self):
        x = np.zeros((3, 12))
        x[1,0] = .5
        x[1,6] = -6
        x[2,6] = 1
        r = votes(x, 0)
        self.assertFalse(r[0].any())
        self.assertTrue(r[1,0,3,0])
        self.assertFalse(r[1,-1,3,0])
        self.assertTrue(r[2,0,3,0])
        for j,ratio in enumerate(RATIOS):
            self.assertEqual(r[1,1+j,3,0], 1 > 2*ratio)
        np.testing.assert_equal(r, votes(x*.05, 0))

    def test_causal_and_paid_only(self):
        a = Lesson(1, 5, UNIFORM, False)
        x = self.rng.normal(size=(28, 12))
        w = a.w.copy()
        self.assertTrue(a.propose(x[0])[1])
        a.request(x[a.select(x)])
        np.testing.assert_equal(a.w, w)
        with self.assertRaises(ValueError):
            a.propose(x[1])
        self.assertEqual(a.settle(None), 0.)
        self.assertEqual(a.n, 0)
        np.testing.assert_equal(a.w, w)
        with self.assertRaises(ValueError):
            a.settle(True)

    def test_conditional_equals_flat_bayes(self):
        source = prior(self.rng.normal(size=FORMS))
        a = Lesson(3, 2, source, True)
        w = a.w.copy()
        m = w.reshape(FORMS, -1)
        z0 = a.conditional.copy()
        for i, x in enumerate(self.rng.normal(size=(32, 12))):
            truth = i%3 == 0
            h = votes(x[None], 3)[0]
            p = np.where(h == truth, 1.-NOISE, NOISE)
            m *= p.reshape(FORMS, -1)
            z0 *= p
            a.request(x)
            a.settle(truth)
            np.testing.assert_allclose(a.w, w/w.sum(), atol=2.e-15)
            z = z0.sum(axis=(1,2))
            self.assertAlmostEqual(a.score(), np.log((z@source)/(z@UNIFORM)), places=12)

    def test_stop_before_sealing_and_zero(self):
        s = Student()
        a = s.begin(('a',), 1, 4)
        a.request(self.rng.normal(size=12))
        with self.assertRaises(ValueError):
            s.seal()
        a.settle(None)
        s.seal()
        self.assertFalse(s.index or s.lanes)
        self.assertEqual(s.nbytes, 0)

    def test_reuse_is_earned(self):
        x = self.rng.normal(size=(15, 12))
        h = votes(x, 0)[:,0,3,0]
        for mode in ('bank', 'pool', 'fresh'):
            s = Student(mode)
            for i in range(4):
                a = s.begin((i,), int(i == 3), 0)
                if i < 2 or mode == 'fresh':
                    self.assertFalse(a.active)
                elif i == 3:
                    self.assertEqual(a.active, mode == 'pool')
                else:
                    self.assertTrue(a.active)
                for r, y in zip(x, h):
                    a.request(r)
                    a.settle(bool(y))
                s.seal()
                if not i:
                    protected = s.judge((0,), x)
                np.testing.assert_equal(protected, s.judge((0,), x))
            with self.assertRaises(ValueError):
                s.begin((0,), 1, 2)

    def test_hazard_limits(self):
        a = Lane()
        for x in self.rng.normal(size=(8, COLUMNS)):
            a.write(x)
        np.testing.assert_allclose(survival(a,1.), UNIFORM)
        z = np.exp(a.scores())
        np.testing.assert_allclose(survival(a,0.), z / z.sum(), atol=1.e-14)
        with self.assertRaises(ValueError):
            survival(a,1.1)

    def test_challenge_is_causal(self):
        s = Changing(True)
        a = s.begin(('k',), 1, 1)
        self.assertFalse(s.needs_panel())
        a.active = True
        x = self.rng.normal(size=(28,12))
        for q in x[:2]:
            a.request(q)
            a.settle(True)
        a.w[:] = 0
        a.w[0] = 1
        w = a.w.copy()
        self.assertIsNotNone(s.challenge(x, False))
        self.assertTrue(s.extra)
        self.assertIsNone(s.challenge(x, False))
        np.testing.assert_equal(a.w, w)
        self.assertEqual(a.n, 2)

    def test_balanced_combinations(self):
        for seed in [36201, 36212, 36232]:
            old, k = schedule(seed, 'stable')
            new, n = schedule(seed, 'shift')
            self.assertEqual(k,n)
            self.assertEqual(old[:n], new[:n])
            self.assertEqual({truth[:2] for _,truth in old}, set(product((0,1,3), range(6))))
            for (key, truth), (other, after) in zip(old[n:], new[n:]):
                self.assertEqual(key, other)
                self.assertEqual(truth[:4], after[:4])
                self.assertNotEqual(truth[4], after[4])


if __name__ == '__main__':
    unittest.main()
