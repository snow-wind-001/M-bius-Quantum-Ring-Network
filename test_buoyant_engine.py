"""Offline E27 tests. No engine process or language-model load required."""

from __future__ import annotations

import unittest

import numpy as np

from experiments.buoyant_engine import (
    LANGUAGE,
    LOCK,
    PLAN,
    TEXT,
    TEXTFILE,
    answer,
    beginning,
    curriculum,
    digest,
    game,
)
from experiments.buoyant_engine_score import reach
from experiments.buoyant_engine_collision import best_route, cut
from mqr.studies.buoyant_engine import Readout, Student, WIDTH, features


class TestBuoyant(unittest.TestCase):
    def test_immutable_inputs_and_tasks(self):
        self.assertEqual(digest(PLAN), LOCK)
        self.assertEqual(digest(TEXTFILE), LANGUAGE)
        self.assertEqual(len(set(sum(TEXT, ()))), 16)
        for seed in range(91, 107):
            stream = curriculum(seed)
            self.assertEqual(len(stream), 52)
            self.assertEqual(sorted(e[0] for e in stream[48:]), list(range(4)))
            order = [op for op, _ in stream[:48:12]]
            self.assertEqual(sorted(order), list(range(4)))
            self.assertNotEqual(order[0] // 2, order[1] // 2)
            for j in range(0, 48, 12):
                self.assertEqual(sorted(k for _, k in stream[j : j + 12]), [0] * 6 + [1] * 6)

    def test_geometry(self):
        b, d = beginning(332, 0, None)
        pair = b.legal_moves(include_pass=False)[:2]
        x = features(b, d, pair)
        np.testing.assert_allclose(x, -features(b, d, pair[::-1]), atol=1.0e-14)
        self.assertAlmostEqual(float(x @ x), 1.0)
        self.assertEqual(d.rows, [p + 1 for p in reversed(b.move_history)])

    def test_route_collision_ceiling(self):
        codes = np.array([[1, 0], [1, 1], [1, 2], [3, 3]])
        truth = np.array([[1, 1], [0, 0], [1, 0], [0, 1]])
        np.testing.assert_array_equal(best_route(codes, truth), [6 / 8, 7 / 8])
        np.testing.assert_array_equal(cut(np.eye(WIDTH))[12:], np.zeros((4, WIDTH)))

    def test_labels(self):
        grade = dict(ref=21, probabilities=[0.12, 0.13])
        self.assertEqual([answer(op, [20, 32], grade) for op in range(4)], [1, 0, 0, 1])
        tie = dict(ref=21, probabilities=[0.12, 0.12])
        self.assertEqual([answer(op, [22, 20], tie) for op in range(4)], [1, 0, 1, 0])

    def test_recursive_solution_and_constraint(self):
        r = np.random.default_rng(2033)
        x = r.standard_normal((40, WIDTH))
        x /= np.linalg.norm(x, axis=1)[:, None]
        y = r.choice([-1, 1], 40)
        h = Readout()
        for a, t in zip(x[:15], y[:15]):
            h.update(a, t, True)
        p = np.linalg.inv(np.eye(WIDTH) + x[:15].T @ x[:15])
        np.testing.assert_allclose(h.p, p, atol=1.0e-13)
        np.testing.assert_allclose(h.w, p @ x[:15].T @ y[:15], atol=1.0e-13)
        h.protect()
        self.assertEqual(len(h.q), 3)
        np.testing.assert_allclose(h.q @ h.q.T, np.eye(3), atol=1.0e-13)
        start = h.w.copy()
        for a, t in zip(x[15:], y[15:]):
            raw, accepted, drift = h.update(a, t, True)
            self.assertLessEqual(accepted, raw + 1.0e-13)
            self.assertLess(drift, 1.0e-12)
        self.assertGreater(np.linalg.norm(h.w - start), 0.1)
        np.testing.assert_allclose(h.anchors @ (h.w - start), 0, atol=1.0e-12)

    def test_no_verdict_before_bid_no_purchases_at_review(self):
        s = Student('active')
        x = np.eye(WIDTH)[0]
        with self.assertRaises(ValueError):
            s.settle(False)
        proposal = s.offer(0, x)
        self.assertEqual(proposal[:2], (0, True))
        with self.assertRaises(ValueError):
            s.offer(0, x)
        with self.assertRaises(ValueError):
            s.settle(None)
        s.settle(True)
        for _ in range(4):
            s.offer(0, x)
            s.settle(True)
        value = s.head(0).w.copy()
        self.assertEqual(s.offer(1, x)[:2], (1, False))
        with self.assertRaises(ValueError):
            s.settle(True)
        s.settle(None)
        self.assertTrue(s.offer(1, x)[1])
        s.settle(True)
        self.assertFalse(s.offer(0, x, review=True)[1])
        s.settle(None)
        np.testing.assert_allclose(value, s.head(0).w, atol=1.0e-13)
        self.assertEqual(s.fee, 6)

    def test_post_action_and_unseen(self):
        class Fake:
            count = 0

            def raw_policy(self, b):
                # Commitment exists before every teacher call.
                assert learner.pending is not None
                assert len(b.move_history) == (8, 16, 32, 48)[self.count]
                self.count += 1
                return list(range(101))

        learner = Student('local')
        keys = {phrase: dict(code=i) for i, row in enumerate(TEXT) for phrase in row[:2]}
        result = game(227, 0, None, curriculum(227), [learner], keys, Fake(), None)
        self.assertEqual(result['history'][-2:], [100, 100])
        self.assertEqual(learner.fee, 4)
        self.assertEqual(reach(np.array([0.8, 0.59, 0.82])), (0, 2))
        self.assertEqual(reach(np.array([0.81, 0.7])), (0, 13))
        self.assertEqual(reach(np.array([0.78, 0.74])), (13, 13))


if __name__ == '__main__':
    unittest.main()
