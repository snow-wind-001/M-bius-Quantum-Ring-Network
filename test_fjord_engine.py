"""Offline protocol checks for the E22 external-judge study."""
import unittest

import numpy as np

from experiments.fjord_engine import (
    Course, Evidence, bisectors, closest, copy_state,
    distribution, features, menu, opening, spatial,
)
from experiments.fjord_engine_score import bootstrap, probabilities
from experiments.fjord_engine_continue import (
    AT, TASKS, activate, check_game, game,
)
from experiments.fjord_engine import PAIRS
from mqr.studies.fjord_engine import HISTORY, PRIOR, TEMPERATURES


class TestFjordEngine(unittest.TestCase):
    def test_all_reference_positions_and_ties(self):
        pairs = np.array([[0, 2], [2, 0], [4, 95], [48, 66], [45, 54]])
        desired = [[closest([j], pair, 0) for j in range(100)] for pair in pairs]
        actual = bisectors(pairs)
        np.testing.assert_array_equal(actual, desired)
        self.assertFalse(actual[0, 1])
        self.assertTrue(actual[1, 1])
        with self.assertRaises(ValueError):
            bisectors(np.array([[4, 4]]))

    def test_normalization_and_legal_support(self):
        b, d, _ = opening(991203, 2)
        x, valid = spatial(b, d)
        self.assertEqual(x.shape[0], 100)
        self.assertEqual(np.flatnonzero(valid).tolist(), b.legal_moves(include_pass=False))
        p = distribution(np.linspace(-100, 100, 100), valid, TEMPERATURES)
        self.assertTrue(np.all(p[:, ~valid] == 0.))
        np.testing.assert_allclose(p.sum(1), 1., atol=1.e-13)

    def test_orthogonal_delay_is_the_only_recency_channel(self):
        b, d, _ = opening(335760, 5)
        x, _ = spatial(b, d)
        self.assertEqual(d.rows, [x+1 for x in b.move_history[-1:-9:-1]])
        d.rows.reverse()
        y, _ = spatial(b, d)
        np.testing.assert_array_equal(x[:, :-HISTORY], y[:, :-HISTORY])
        self.assertGreater(np.max(abs(x[:, -HISTORY:]-y[:, -HISTORY:])), .01)

    def test_polarity_reindexing(self):
        z = np.array([.78, .91, .61, .67, .58])
        a, b = Evidence(np.array([2., -.4])), Evidence(np.array([-.4, 2.]))
        for slot in [0, 1, 0]:
            m1 = a.offer(z, slot, True)
            m2 = b.offer(z, 1-slot, True)
            self.assertAlmostEqual(m1[-1], m2[-1], places=14)
            a.settle(True)
            b.settle(True)
        np.testing.assert_allclose(a.read(), b.read()[:, ::-1], rtol=0., atol=1.e-14)

    def test_no_payment_no_update_and_no_reentry(self):
        s = Evidence(np.zeros(2))
        old = s.joint.copy()
        self.assertFalse(s.offer(np.full(5, .53), 1, None)[1])
        with self.assertRaises(ValueError):
            s.settle(False)
        s.settle(None)
        np.testing.assert_array_equal(old, s.joint)
        self.assertTrue(s.offer(np.full(5, .99), 0, None)[1])
        with self.assertRaises(ValueError):
            s.offer(np.full(5, .8), 1, None)
        with self.assertRaises(ValueError):
            s.settle(None)
        s.settle(True)
        self.assertEqual(s.stop, 2)
        post = s.joint.copy()
        for _ in range(14):
            self.assertFalse(s.offer(np.full(5, .89), 0, None)[1])
            s.settle(None)
        np.testing.assert_array_equal(post, s.joint)

    def test_posterior_carry_and_archive(self):
        p = Evidence(np.zeros(2))
        z = np.array([.4, .45, .55, .75, .99])
        for _ in range(2):
            p.offer(z, 0, True)
            p.settle(True)
        key = p.read()
        q = Evidence(np.ones(2), p)
        np.testing.assert_allclose(q.joint.sum(0), .9*p.joint.sum(0)+.1*PRIOR)
        q.offer(z, 1, True)
        q.settle(False)
        np.testing.assert_array_equal(key, p.read())

    def test_off_trajectory_scoring(self):
        b, d, r = opening(222230, 1)
        pair = menu(b, r, 2)
        old = features(b.board, d, pair)
        model = Course(np.array([1., -.3]))
        x = old[None, None, :]
        model.offer(old, 1, True)
        model.settle(True)
        got = probabilities('legacy', copy_state(model), {'legacy': x}, [0, 1])
        np.testing.assert_allclose(got, model.panel(x))
        q = Evidence(np.ones(2))
        z = np.array([.4, .45, .55, .75, .99])
        q.offer(z, 0, True)
        q.settle(False)
        expected = probabilities('auto', q.read(), {'rich': z[None, None]}, [1, 0])
        self.assertAlmostEqual(q.offer(z, 0, None)[-1], expected[0, 0, 1], places=14)

    def test_shared_board_resampling(self):
        users = np.array([[.5, .5], [1., 0.]])
        panels = [np.array([[1., 0.], [0., 1.]])]
        x = np.array([[[0., 1.]], [[.2, .2]]])
        got = bootstrap(x, users, panels)
        np.testing.assert_allclose(got, [.35, .1225, .9775], rtol=0., atol=1.e-14)


    def test_waking_confident_snapshot_without_drift(self):
        p = Evidence(np.zeros(2))
        p.offer(np.full(5, .999), 0, True)
        p.settle(True)
        snapshot = p.joint.copy()
        q = activate(np.zeros(2), snapshot)
        self.assertEqual(q.stop, 0)
        self.assertFalse(q.offer(np.full(5, .99), 0, None)[1])
        q.settle(None)
        np.testing.assert_array_equal(snapshot, p.joint)
        np.testing.assert_array_equal(snapshot, q.joint)

    def test_synthetic_rule_ending_and_replay(self):
        class DummyJudge:
            def raw_policy(self, b):
                return list(range(100))
        weights = [np.zeros((1, 79)), np.zeros(1)]
        model = weights, 1.
        raw = {text: .03 for pair in PAIRS for text in pair}
        cache = [None] * len(TASKS)
        record = game(22301, 1, 'cold', cache, model, raw, DummyJudge())
        check_game(record)
        self.assertEqual(record['moves'][-2:], [100, 100])
        self.assertGreater(len(record['moves']), 50)
        self.assertEqual([e['move']-1 for e in record['events']], list(AT))
        actual = game(22301, 1, 'cold', cache, model, raw, None, record['events'])
        self.assertEqual(actual, record)
        record['score'] += 1
        with self.assertRaises(ValueError):
            check_game(record)


if __name__ == '__main__':
    unittest.main()
