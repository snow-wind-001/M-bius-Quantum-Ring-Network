"""Offline E17 controls. Synthetic data only."""
import unittest

import numpy as np

from experiments.sail_human import (
    blank, bounds, build, film_prior, genre_mask, mask, run, teach, trajectory,
)
from experiments.sail_human_angle import accrue, exchange, generic, replay


class TestCrossTask(unittest.TestCase):
    def setUp(self):
        self.names = ['Comedy', 'Crime', 'Drama']
        self.g = np.zeros((129, 3))
        self.g[np.r_[1:33, 65:97], 0] = 1
        self.g[np.r_[33:65, 97:129], 1] = 1
        i = np.arange(1, 129)
        self.user = np.column_stack((np.ones_like(i), i, 1+i%5, i*45))
        self.data, _ = build([self.user], self.g, self.names)
        rng = np.random.default_rng(9021)
        self.x = np.column_stack((np.ones(129), self.g, rng.normal(size=(129, 8))))
        self.counts = np.full(129, 42)
        self.old = np.full(129, .55)
        self.new = np.full(129, .22)
        self.weights = np.ones((32, 1))

    def score(self, k=8, arm='carry'):
        snap = teach(self.data, 24, self.x, self.old, self.counts)
        result, _ = run(self.data, self.x, self.counts, self.old, self.new, 5, snap,
                        24, k, self.weights, arm)
        return result

    def test_tags(self):
        g = np.array([[1, 0, 0], [0, 1, 0], [1, 0, 1], [0, 0, 0], [0, 1, 1]])
        np.testing.assert_array_equal(genre_mask(g, self.names), [0, 1, 0, -1, -1])

    def test_ties(self):
        u = self.user.copy()
        u[24, 3] = u[23, 3]
        path = trajectory(u, genre_mask(self.g, self.names), 0)
        self.assertEqual(path[1][0, 1], 26)
        self.assertTrue(all(a[-1, 3] < b[0, 3] for a, b in zip(path, path[1:])))

    def test_clock(self):
        with self.assertRaises(ValueError):
            trajectory(self.user[::-1], genre_mask(self.g, self.names), 1)

    def test_cluster(self):
        self.assertEqual(self.data.n, 2)
        np.testing.assert_array_equal(self.data.by_person(np.array([.9, .1])), [.5])

    def test_spend(self):
        for k in range(17):
            self.assertEqual(mask(16, k).sum(), k)
        np.testing.assert_array_equal(mask(4, 2), [False, True, False, True])
        with self.assertRaises(ValueError):
            mask(16, 17)

    def test_blind(self):
        original = self.score()
        self.data.support[:, ::2, 2] = 5
        self.data.revisit[:, :, 2] = 1
        changed = self.score()
        self.assertEqual(original['scores']['brier'], changed['scores']['brier'])
        self.assertNotEqual(original['scores']['old_brier'], changed['scores']['old_brier'])

    def test_single_bit(self):
        original = self.score()
        old = self.data.source[:, :, 2]
        old[old == 4] = 5
        new = self.data.support[:, :, 2]
        new[new == 4] = 1
        self.assertEqual(self.score()['scores'], original['scores'])

    def test_immutable(self):
        original = self.score()
        self.assertEqual(original['checks'], 2*8*8)
        self.assertEqual(original['flips'], 0)
        self.assertEqual(original['scores']['old_brier'], self.score(k=16)['scores']['old_brier'])

    def test_temporal_reset(self):
        snap = teach(self.data, 24, self.x, self.old, self.counts)
        student = blank(self.data.n, self.x, self.counts)
        snap.initialize(student, 2**-.5, .5)
        with self.assertRaises(ValueError):
            snap.mean[0, 0] = 1.
        self.assertTrue((student.mean[:, -1] == 0.).all())
        self.assertTrue((student.cov[:, :-1, -1] == 0.).all())
        self.assertTrue((np.linalg.eigvalsh(student.cov) > 0.).all())

    def test_film_base(self):
        counts = np.bincount(self.user[:, 1], minlength=129)
        s = film_prior(self.user, counts, 5)
        self.assertGreater(s[4], s[3])
        self.assertAlmostEqual(s[0], (self.user[:, 2] == 5).mean())

    def test_no_effect_reference(self):
        loss = np.arange(20, dtype=float)[None, :]
        self.assertEqual(bounds(loss, 0, self.weights)['minimum'], [0, None, None, None])

    def test_geometry(self):
        a = np.array([[1., 0.], [3., 4.]])
        b = np.array([[4., 3.], [0., 10.]])
        np.testing.assert_allclose(exchange(a, b), [[5., 0.], [6., 8.]])
        with self.assertRaises(ValueError):
            exchange(a, b*0.)

    def test_static_metric(self):
        q = generic(np.eye(2), np.ones(2), np.ones(2))
        np.testing.assert_allclose(q, np.eye(2)/13.)

    def test_gain(self):
        cov = np.eye(2)[None]
        z = np.array([[1., 0.]])
        g = accrue(cov, np.array([.5]), z, .2, False)
        np.testing.assert_allclose(g, [[.5, 0.]])
        np.testing.assert_allclose(cov[0], np.diag([1., .4]))
        accrue(cov, np.ones(1), z, .2, True)
        np.testing.assert_allclose(cov[0], np.diag([.5, .4]))

    def test_independent_recurrence(self):
        snapshot = teach(self.data, 24, self.x, self.old, self.counts)
        losses, _, changes = replay(self.data, self.x, self.counts, self.new, snapshot)
        self.assertEqual(len(changes), 8)
        for arm, name in [('mean', 'mean'), ('carry', 'both')]:
            original = self.score(arm=arm)['scores']['brier'][0]
            self.assertAlmostEqual(original, losses[name].mean(), 13)


if __name__ == '__main__':
    unittest.main()
