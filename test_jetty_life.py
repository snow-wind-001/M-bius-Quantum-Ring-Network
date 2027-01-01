"""Network-free tests for the MovieLens expert study."""
import unittest

import numpy as np

from experiments.buoy_natural import bootstrap
from experiments.jetty_life import build, continuation, run
from mqr.studies.buoy_natural import State, adapt, history
from mqr.studies.jetty_life import (
    Bank, Samples, _advance, decide, forecast, protect, rot, start, teach,
)


def source(n=8):
    rng = np.random.default_rng(128)
    prior = rng.uniform(.2, .8, 50)
    x = rng.normal(size=(50, 27))
    x[:, 0] = 1.
    t = np.arange(840)
    users = [np.column_stack((np.full(t.shape, i), rng.integers(50, size=t.shape),
                              rng.integers(1, 6, size=t.shape), t//3)) for i in range(n)]
    return users, x, prior


def root(n):
    return State(np.zeros((n, 3)), np.tile(np.eye(3), (n, 1, 1)), np.zeros(n, np.int64))


class LifecycleTest(unittest.TestCase):
    def test_strict_order(self):
        users, _, _ = source(1)
        first, later = continuation(users[0])
        self.assertEqual(len(later), 6)
        prev = first[-1][-1, 3]
        for s in later:
            self.assertTrue(prev < s[0, 3] <= s[3, 3] < s[4, 3] <= s[5, 3] < s[6, 3])
            prev = s[-1, 3]
        users[0][190:, 3] = users[0][189, 3]
        self.assertLess(len(continuation(users[0])[1]), 6)

    def test_orthogonal_covariance(self):
        rng = np.random.default_rng(431)
        s = start(root(3), .04)
        s.mean = rng.normal(size=s.mean.shape)
        a = rng.normal(size=s.cov.shape)
        s.cov = a @ a.transpose(0, 2, 1)
        old, cov = s.mean.copy(), s.cov.copy()
        end = np.array([20, 360, 104821])
        _advance(s, 2, end, 480.)
        for i, dt in enumerate(end):
            c, b = rot(dt, 480.)
            op = np.eye(5)
            op[-2:, -2:] = [[c, -b], [b, c]]
            op[2, 2] = np.exp(-dt/120.)
            expected = op @ cov[i] @ op.T
            expected[2, 2] += .08*(1.-op[2, 2]**2)
            np.testing.assert_allclose(op @ old[i], s.mean[i], rtol=0., atol=1.e-12)
            np.testing.assert_allclose(expected, s.cov[i], rtol=0., atol=1.e-12)
            self.assertAlmostEqual(np.linalg.norm(s.mean[i, -2:]), np.linalg.norm(old[i, -2:]))

    def test_no_pair_matches_existing(self):
        rng = np.random.default_rng(402)
        x = rng.normal(size=(3, 8, 27))
        times = np.broadcast_to(np.arange(8), (3, 8))+1
        priors = rng.uniform(size=(3, 8))
        labels = rng.integers(2, size=times.shape)
        p = Samples(x, times, priors)
        old = State(rng.normal(size=(3, 28)), np.tile(np.eye(28), (3, 1, 1)), np.zeros(3, int))
        expected, _ = adapt(history(x, times, np.ones_like(times, bool),
                                  (labels-priors).ravel()), (.15, .04, .16, .08, 120.), old)
        for extra in (None, 0.):
            s = start(old, extra)
            teach(s, 480., p, labels)
            np.testing.assert_allclose(s.mean[:, :28], expected.mean, rtol=0., atol=1.e-12)
            np.testing.assert_allclose(s.cov[:, :28, :28], expected.cov, rtol=0., atol=1.e-12)
            with self.assertRaises(ValueError):
                forecast(s, 480., p)

    def test_largest_safe_interpolation(self):
        s = root(1)
        a = Samples(np.array([[[1., 0.], [0., 1.]]]), np.array([[0, 120]]), np.array([[.7, .6]]))
        original = forecast(s, 1., a, True)
        t = start(s, .04)
        t.mean[0] = [-.25, -.20, .4, -.25, 0.]
        alpha = protect(t, 480., s, a, original)
        self.assertAlmostEqual(alpha[0], .35)
        self.assertEqual(t.mean[0, 2], .4)
        self.assertAlmostEqual(forecast(t, 480., a, True).min(), .525)

    def test_decisions_and_class_removal(self):
        prior = np.full((4, 2), .5)
        predictions = np.repeat(np.array([[.6, .6, .6], [.2, .2, .2], [.3, .2, .3],
                                          [.3, .4, .2]])[..., None], 2, axis=2)
        base = np.zeros(4, int)
        present = np.broadcast_to(np.array([[True, True, False]]), (4, 3))
        args = prior, predictions, np.zeros_like(prior), base, present
        pick, action, _ = decide(*args)
        np.testing.assert_array_equal(action, np.arange(4))
        np.testing.assert_array_equal(pick, [0, 0, 1, 2])
        _, alternative, _ = decide(*args, blocked=action)
        np.testing.assert_array_equal(alternative, [0, 2, 1, 1])

    def test_freeze_and_sleep(self):
        bank = Bank.create(root(3), 3, False, .04)
        trial = [bank.shadow(j) for j in range(3)]
        for j, s in enumerate(trial):
            s.mean[:] = j+1.
        bank.commit(trial, np.array([0, 0, 1]), np.array([0, 1, 3]), False)
        np.testing.assert_array_equal(bank.shadow(0).mean[:, 0], [0, 1, 0])
        np.testing.assert_array_equal(bank.shadow(1).mean[:, 0], [0, 0, 2])
        self.assertEqual(len(bank.saved[2].mean), 0)
        trial[0].mean[:] = 10.
        bank.commit(trial, np.array([0, 0, 0]), np.array([0, 1, 2]), False)
        np.testing.assert_array_equal(bank.shadow(1).mean[:, 0], [0, 0, 2])
        np.testing.assert_array_equal(bank.shadow(0).mean[:, 0], [0, 10, 10])

    def test_teaching_losers_never_allocates_absent_slots(self):
        bank = Bank.create(root(2), 3, False, .04)
        trial = [bank.shadow(j) for j in range(3)]
        for j, t in enumerate(trial):
            t.mean[:] = j+1.
        bank.commit(trial, np.array([0, 1]), np.array([0, 3]), True)
        np.testing.assert_array_equal(bank.shadow(0).mean[:, 0], [0., 1.])
        np.testing.assert_array_equal(bank.present, [[1, 0, 0], [1, 1, 0]])
        trial[0].mean[:] = 5.
        bank.commit(trial, np.array([0, 1]), np.array([0, 0]), True)
        np.testing.assert_array_equal(bank.shadow(0).mean[:, 0], [0., 5.])
        np.testing.assert_array_equal(bank.shadow(1).mean[:, 0], [0., 2.])

    def test_blind_labels_never_affect_choice(self):
        users, x, prior = source()
        trial, _ = build(users, x, prior)
        weights = bootstrap(len(users))
        before, _ = run("dynamic", trial, weights)
        for *_, (exam, y) in trial.stages:
            y[:] = 1-y
            exam.x[:] = 0.
        trial.old_y[:] = 1-trial.old_y
        after, _ = run("dynamic", trial, weights)
        for p, q in zip(before["phases"], after["phases"]):
            for key in ("choices", "projected", "slots", "static_change_per_person", "monitor_gain"):
                self.assertEqual(p[key], q[key])
            self.assertEqual(q["violations"], 0)
        self.assertNotEqual(before["scores"]["brier"], after["scores"]["brier"])


if __name__ == "__main__":
    unittest.main()

