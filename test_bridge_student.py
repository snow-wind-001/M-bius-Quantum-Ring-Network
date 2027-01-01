"""Deterministic offline checks of deployed scores and prequential updates."""
import unittest
from unittest.mock import patch

import numpy as np

from experiments.bridge_online import curriculum, first_hit, run, symbolic
from mqr.studies.bridge_board import Drill, labels
from mqr.studies.bridge_student import Language, Student, compress, projected, rotate


class StudentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.drill = Drill(10231)
        self.moves = self.drill.draw()
        self.lm = symbolic()

    def test_rotation_and_collision(self) -> None:
        x = self.lm.writes(self.moves)
        np.testing.assert_allclose(rotate(x, 1), x[:, 2:] + x[:, :2], atol=1e-14)
        np.testing.assert_allclose(rotate(x, -1), x[:, 2:] - x[:, :2], atol=1e-14)
        permuted = x[:, [2, 1, 0, 3]]
        np.testing.assert_array_equal(rotate(x, 1), rotate(permuted, 1))
        np.testing.assert_array_equal(rotate(x, -1)[:, 0], -rotate(permuted, -1)[:, 0])

    def test_cutoff_is_not_a_hit(self) -> None:
        self.assertIsNone(first_hit([.79]*5))
        self.assertEqual(first_hit([.79]*4+[.80]), 64)
        self.assertEqual(first_hit([.80, .6]), 0)

    def test_no_future_basis(self) -> None:
        x = np.random.default_rng(42).normal(size=(24, 100))
        a = compress(x, 12, 11, .65)
        x[12:] += 500
        b = compress(x, 12, 11, .65)
        np.testing.assert_allclose(a[:12], b[:12], atol=1e-12)

    def test_structural_step_does_not_replay(self) -> None:
        for memory, signs in [('grow', [1, -1]), ('replace', [-1]), ('sum', [1])]:
            s = Student(self.lm, memory=memory)
            state = s.state(self.moves)
            initial = s.w.copy()
            actions, _ = s.predict(state, 8)
            y = np.where(self.drill.act(self.moves, actions, 8), actions, -actions)
            receipt = s.feedback(state, 8, y)
            self.assertEqual(s.n, 16)
            self.assertEqual(s.signs, signs)
            self.assertAlmostEqual(receipt['step'], np.linalg.norm(s.w[:len(initial)]-initial))
            self.assertFalse(s.w[len(initial):].any())
            self.assertTrue(np.all(actions == 1))

    def test_widening_does_not_modify_predictions(self) -> None:
        s = Student(self.lm)
        state = s.state(self.moves)
        y = labels(self.moves, 0)
        s.feedback(state, 0, y)
        old = s.predict(state, 0)
        s.retain(state, 0, y, reuse=True)
        np.testing.assert_allclose(s.predict(state, 0)[1], old[1], atol=1e-12)
        self.assertEqual(len(s.saved[0][0]), 5)
        self.assertEqual(len(s.skills), 1)

    def test_projection_and_real_conflict(self) -> None:
        normals = np.eye(2)[:1]
        np.testing.assert_allclose(projected(np.array([-3., 4.]), normals, np.zeros(1)), [0., 4.])
        s = Student(self.lm, conditioned=False)
        state = s.state(self.moves)
        y = labels(self.moves, 0)
        s.feedback(state, 0, y)
        s.retain(state, 0, y, reuse=False)
        r = s.feedback(state, 4, -y)
        self.assertTrue(r['projected'])
        self.assertTrue(r['accepted'])
        self.assertGreaterEqual(s.anchors()[1].min(), -1e-9)

    def test_exact_native_margin(self) -> None:
        rng = np.random.default_rng(4)
        h = rng.normal(size=(24, 18))
        v = rng.normal(size=18)
        scale = 3*np.sqrt((h*h).mean(1)+1e-6)
        lm = Language(self.lm.event, self.lm.query, h @ v / scale, scale)
        s = Student(lm)
        s.w[:] = rng.normal(size=s.w.shape)
        for q in range(24):
            action, shift = s.predict(s.state(self.moves), q)
            hidden = h[q] + np.outer(shift, v)/(v @ v)
            logits = hidden @ v / np.sqrt((hidden*hidden).mean(1)+1e-6)
            np.testing.assert_array_equal(action, np.where(logits >= 0, 1, -1))

    def test_shared_target_order(self) -> None:
        for axis in range(2):
            for seed in (1, 2):
                target = curriculum(seed, axis, 'related')[-2:]
                for arm in ('fresh', 'one', 'other'):
                    self.assertEqual(curriculum(seed, axis, arm)[-2:], target)

    def test_exam_labels_cannot_steer_training(self) -> None:
        panels = (self.drill.draw(), self.drill.draw())
        batches = [[self.drill.draw() for _ in range(2)] for _ in range(4)]
        def train():
            return run(self.lm, 1, 0, 'related', self.drill, panels, batches, [])
        base = train()
        with patch('experiments.bridge_online.labels', lambda p, q: -labels(p, q)):
            corrupted = train()
        self.assertEqual(base['updates'], corrupted['updates'])
        for a, b in zip(base['phases'], corrupted['phases']):
            self.assertEqual(a['online'], b['online'])
            self.assertAlmostEqual(a['terminal']+b['terminal'], 1.)


if __name__ == '__main__':
    unittest.main()
