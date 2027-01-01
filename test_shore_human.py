"""Offline E19 experiments use isolated synthetic records only."""
import unittest

import numpy as np

from experiments.shore_human import (
    after_first, blocks, evaluate, frontier, organize, star_distribution, train,
)
from experiments.shore_human_later import (
    crossed, fit, next_block, out_of_fold, posterior, predict, prepared, prices,
)
from experiments.shore_human_check import paired
from mqr.studies.shore_human import Ridge, Trials, columns, directions, geometry, task


class TestShoreTransfer(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(19888)
        key = np.arange(1, 301)
        self.u = np.column_stack((np.ones_like(key), key, key%5+1, key*30))
        self.x = np.column_stack((np.ones(301), rng.normal(size=(301, 34))*.12))
        self.votes, self.counts = star_distribution(self.u, 301)
        self.raw = []
        for j in range(7):
            v = self.u.copy()
            v[:, 0] += j
            v[:, 2] = rng.integers(1, 6, len(key))
            self.raw.append(v)
        self.sample = organize(self.raw, 22)

    def test_chronology(self):
        rows = self.u.copy()
        rows[16, 3] = rows[15, 3]
        self.assertEqual(after_first(rows)[0, 1], 34)
        rows[24, 3] = rows[23, 3]
        self.assertEqual(blocks(rows)[1][0, 1], 26)
        self.assertEqual([len(b) for b in blocks(rows)], [24, 12, 32, 32])
        self.assertFalse(len(after_first(rows[:30])))
        self.assertEqual(len(blocks(rows[:33])), 1)
        with self.assertRaises(ValueError):
            blocks(self.u[::-1])

    def test_time_pairs(self):
        primary = organize([after_first(u) for u in self.raw], 90)
        later = organize([next_block(u) for u in self.raw[2:][::-1]], 91)
        a = paired(primary, later)
        np.testing.assert_array_equal(a.ids(), later.ids())
        np.testing.assert_array_equal(a.orientation, primary.orientation[2:][::-1])
        with self.assertRaises(ValueError):
            paired(primary, a)

    def test_marginal(self):
        np.testing.assert_allclose(self.votes.sum(1), 1.)
        self.assertTrue((self.votes > 0).all())
        self.assertAlmostEqual(self.votes[0, 0], .2)

    def test_no_stars_in_old(self):
        rows = self.sample.rows[0].copy()
        labels = task(rows, self.x, self.votes, 'source').bit
        rows[rows[:, :, 2] == 4, 2] = 5
        np.testing.assert_array_equal(task(rows, self.x, self.votes, 'source').bit, labels)

    def test_pair_and_reverse(self):
        r = self.sample.rows[2]
        orient = self.sample.orientation[:, :16]
        a = task(r, self.x, self.votes, 'pair', orient)
        b = task(r, self.x, self.votes, 'pair', ~orient)
        equal = r[:, ::2, 2] == r[:, 1::2, 2]
        np.testing.assert_array_equal(~(a.bit | b.bit), equal)
        self.assertFalse((a.bit & b.bit).any())
        np.testing.assert_allclose(a.x[:, :, 1:], -b.x[:, :, 1:])
        np.testing.assert_array_equal(a.time, r[:, 1::2, 3])
        ix = r[:, ::2, 1]
        jx = r[:, 1::2, 1]
        tie = (self.votes[ix]*self.votes[jx]).sum(2)
        np.testing.assert_allclose(a.base+b.base+tie, 1.)

    def test_stars_second(self):
        rows = self.sample.rows[2]
        a = task(rows, self.x, self.votes, 'stars')
        np.testing.assert_array_equal(a.bit, rows[:, 1::2, 2] == 5)
        with self.assertRaises(ValueError):
            task(rows, self.x, self.votes, 'pair')
        with self.assertRaises(ValueError):
            Trials(a.x, a.base, a.time, a.bit.astype(float)+2.)

    def test_ridge_fit(self):
        m = Ridge(2)
        x = np.array([[[1., -1.], [1., 1.]]])
        y = np.array([[1., 5.]])
        for _ in range(3):
            m.add(x, y, 3)
        np.testing.assert_allclose(m.fit(), [3., 4./3.])

    def test_first_direction(self):
        old = np.ones((2, 35))
        old[1, 0] = 0.
        coef = np.r_[np.zeros(5), np.ones(5), 2., np.zeros(4)]
        delta = np.ones((2, 36))
        a, r = geometry(delta, coef, old)
        self.assertTrue(a[0] > 0.)
        self.assertAlmostEqual(a[1], 0.)
        self.assertAlmostEqual(r[1], 1.)
        factors = directions(coef, old, 35)
        self.assertEqual(factors[0, 0], 3.)
        np.testing.assert_allclose(factors[:, 1:], 1.)

    def test_cross_columns(self):
        old = np.ones((2, 4, 4))
        new = np.ones((2, 4, 5))
        old[0, :, 0] = -2.
        scores = columns(old, new, 'full')
        np.testing.assert_array_equal(scores[0, :, 10:], -2*new[0])
        np.testing.assert_array_equal(scores[:, :, :10], columns(old, new, 'group'))
        self.assertEqual(columns(old, new, 'scalar').shape[-1], 6)

    def test_consistent_posterior(self):
        rows = self.sample.lessons(self.x, self.votes, 'pair')[2]
        states = posterior(rows)
        x = rows.x[0, :12]
        y = rows.bit[0, :12]-rows.base[0, :12]
        exact = np.linalg.solve(x.T @ x+4*np.eye(x.shape[1]), x.T @ y)
        np.testing.assert_allclose(states[0, 12], exact, atol=1.e-14)
        rows.bit[0, 12:] = ~rows.bit[0, 12:]
        np.testing.assert_array_equal(posterior(rows)[0, :13], states[0, :13])

    def test_blind_review_and_future(self):
        w = train(self.sample, self.x, self.counts, self.votes, 'stars')

        def score():
            return evaluate(self.sample, self.x, self.counts, self.votes, 'stars', w)

        a, _, m = score()
        self.sample.rows[1][:, :, 2] = 1
        self.sample.rows[2][:, 18:, 2] = 1
        b, _, q = score()
        self.assertEqual(m['checks'], 7*16*12)
        self.assertNotEqual(q['old_brier'], m['old_brier'])
        for arm in a:
            np.testing.assert_array_equal(a[arm][:, :10], b[arm][:, :10])

    def test_zero_old(self):
        weights = train(self.sample, self.x, self.counts, self.votes, 'stars')
        values = evaluate(self.sample, self.x, self.counts, self.votes, 'stars', weights)[0]
        self.sample.rows[0][:, :, 2] = 1
        changed = evaluate(self.sample, self.x, self.counts, self.votes, 'stars', weights)[0]
        for key in ('zero', 'fresh', 'raw'):
            np.testing.assert_array_equal(values[key], changed[key])
        self.assertFalse(np.array_equal(values['full'], changed['full']))
        np.testing.assert_allclose(values['full'][:, 0], values['cut'][:, 0])

    def test_rebuild_from_increments(self):
        data = prepared(self.sample, self.x, self.votes, 'stars')
        train_people = np.arange(self.sample.n) < 4
        all_people = np.ones(self.sample.n, bool)
        coefficients = fit(data, train_people)
        p = predict(data, coefficients, all_people)['full']
        q = crossed(data, coefficients['full'])
        np.testing.assert_allclose(p, q['full'], atol=1.e-13)
        for key in ('angle', 'length', 'cut'):
            np.testing.assert_allclose(q[key][:, 0], p[:, 0], atol=1.e-13)

    def test_fold_safety(self):
        data = prepared(self.sample, self.x, self.votes, 'pair')
        base = fit(data, np.arange(self.sample.n) != 0)
        data[-1].bit[0] = ~data[-1].bit[0]
        after = fit(data, np.arange(self.sample.n) != 0)
        for k in base:
            np.testing.assert_array_equal(base[k], after[k])
        self.assertEqual(out_of_fold(data)['full'].shape, (7, 17))

    def test_prices(self):
        curve = np.tile(np.linspace(.032, 0, 17), (7, 1))
        rows = {'full': curve, 'earlier': curve*.4, 'unreached': curve+1.}
        costs = prices(rows, 'full')
        self.assertIsNone(costs['unreached'])
        bound = frontier(rows, 'full', np.ones((5, 7))/7)
        self.assertEqual(bound['upper']['full'][-1], 0.)
        self.assertEqual(bound['minimum']['earlier'], costs['earlier'])
        self.assertIsNone(bound['minimum']['unreached'])


if __name__ == '__main__':
    unittest.main()
