"""Offline E13 clock, missingness, causal readout and finite-protection invariants."""
from __future__ import annotations

import unittest

import numpy as np

from experiments.harbor_natural import episodes, metrics, offered, partitions, popularity, risk
from mqr.studies.harbor_natural import (
    buy_pairs, covariance, novelty, online, personalize, predict, public_check, publish, write_ring,
)


def stream(start: int, count: int = 36, key: int = 1) -> np.ndarray:
    row = np.arange(count)
    return np.column_stack((np.full(count, key), row+1, row % 5+1, start+row//3))


class TimeTests(unittest.TestCase):
    def test_holdout_never_uses_same_timestamp_as_prefix(self) -> None:
        u = stream(11)
        data = episodes([u, stream(10, 16), stream(20, 10)])
        self.assertEqual(data.coverage["studied"], 1)
        self.assertEqual(data.coverage["prefix_short"], 1)
        self.assertEqual(data.coverage["no_future"], 1)
        self.assertEqual(data.coverage["tied"], 1)
        self.assertTrue(data.delay.min() > 0)
        np.testing.assert_array_equal(data.target[0], np.arange(19, 35))
        self.assertEqual(data.first.sum(), 3)

    def test_late_rating_by_earliest_user_cannot_cross_either_fence(self) -> None:
        logs = np.vstack([stream(50*k, key=k) for k in range(6)])
        late = np.array([[0, 44, 5, 1500], [2, 45, 5, 1500]])
        for i, (r, s) in enumerate(zip(partitions(logs, 2, 4),
                                       partitions(np.vstack((late, logs[::-1])), 2, 4))):
            np.testing.assert_array_equal(r if not i else np.vstack(r), s if not i else np.vstack(s))
        old, dev, test = partitions(logs, 2, 4)
        self.assertLess(old[:, 3].max(), dev[0][0, 3])
        self.assertLess(np.vstack(dev)[:, 3].max(), test[0][0, 3])
        global_rate, prior, hot, count = popularity(old, 48, 10)
        self.assertEqual(count[-1], 0)
        self.assertEqual(prior[-1], global_rate)
        self.assertEqual(hot[-1], global_rate)

    def test_user_macro_scores_ignore_padding(self) -> None:
        b = episodes([stream(42, 19), stream(81, 36, 2)])
        pred = b.outcome.copy()
        pred[0] = 1.-pred[0]
        pred[~b.mask] = 1.
        self.assertEqual(risk(b, pred), .5)
        m = metrics(b, {"k": pred}, b.mask)["k"]
        np.testing.assert_array_equal(m["brier"], [1., 0.])
        np.testing.assert_array_equal(m["accuracy"], [0., 1.])


class UpdateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(15175)
        self.x = self.rng.normal(size=(6, 16, 13))
        self.clock = np.broadcast_to(32*(np.arange(16)//3), (6, 16))
        self.r = self.rng.normal(size=(6, 16))
        self.params = (.15, .04, .16, .08, 120.)

    def test_ring_is_direct_history_and_sequential_matches_all_prefixes(self) -> None:
        buy = buy_pairs(self.rng.random((6, 8)) < .5)
        masked = np.where(buy, self.r, 0.)
        h = write_ring(self.x, self.clock, masked, buy)
        np.testing.assert_array_equal(h, write_ring(self.x, self.clock, masked, buy, direct=True))
        for j in range(2, 17, 2):
            np.testing.assert_allclose(online(h[:, :j], self.params),
                                       personalize(h[:, :j], self.params), rtol=0., atol=1.e-12)
        with self.assertRaises(ValueError):
            write_ring(self.x, self.clock, self.r, buy)

    def test_future_movies_do_not_affect_sampling_and_labels_never_enter(self) -> None:
        before = novelty(self.x, self.clock, self.params)
        mod = self.x.copy()
        mod[:, 7:] *= 100.
        after = novelty(mod, self.clock, self.params)
        np.testing.assert_array_equal(before[:, :4], after[:, :4])
        buy = buy_pairs(before >= np.median(before, axis=0))
        self.assertTrue((buy.reshape(6, 8, 2).sum(2) == 1).all())
        b = episodes([stream(k) for k in range(6)])
        items = self.rng.normal(size=(40, 13))
        prior = self.rng.random(40)
        h = offered(b, prior, items, buy)
        b.y[~buy] = 1.-b.y[~buy]
        np.testing.assert_array_equal(h, offered(b, prior, items, buy))
        b.outcome[:] = 0.
        np.testing.assert_array_equal(h, offered(b, prior, items, buy))

    def test_terminal_coefficients_reproduce_kernel_and_reverse_control(self) -> None:
        h = write_ring(self.x, self.clock, self.r, np.ones_like(self.r, bool))
        prior = np.full((6, 3), .5)
        query = self.x[:, :3]
        delay = np.full_like(prior, 180.)
        state = personalize(h, self.params)
        p = predict(state, query, prior, delay, self.params)
        arr = np.concatenate((self.x, query), axis=1)
        times = np.column_stack((self.clock, self.clock[:, -1:]+delay))
        gram = covariance(arr, times, self.params)
        alpha = np.linalg.solve(gram[:, :16, :16]+np.eye(16), self.r[:, :, None])
        expected = np.clip(prior+(gram[:, 16:, :16] @ alpha)[:, :, 0], 0., 1.)
        np.testing.assert_allclose(p, expected, rtol=0., atol=1e-12)
        plain = (.1, .2, .3, 0., 120.)
        np.testing.assert_allclose(personalize(h, plain), personalize(h, plain, True), rtol=0, atol=1e-12)

    def test_projected_updates_preserve_public_behavior_and_fail_closed(self) -> None:
        coef = self.rng.normal(size=(41, 14))
        q = self.rng.normal(size=(24, 13))
        stats = public_check(coef, np.arange(41), q, np.full(24, .5))
        self.assertEqual(stats["checks"], (32*31//2+9*8//2)*24)
        for arm in ("orthogonal", "table"):
            self.assertEqual(stats["results"][arm]["changed"], 0)
            self.assertLess(stats["results"][arm]["max_drift"], 1e-12)
        self.assertGreater(stats["results"]["free"]["changed"], 0)
        w = np.zeros((14, 4))
        with self.assertRaises(ValueError):
            publish(w, np.eye(4), np.ones(4), coef[0], True)
        np.testing.assert_array_equal(w, 0.)


if __name__ == "__main__":
    unittest.main()
