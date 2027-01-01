"""Deterministic tests for memory size, delayed access, billing and protection."""

import random
import unittest

import numpy as np

from analysis.reef_memory_check import WITNESS, certificate, clocks
from experiments.reef_memory import teacher
from experiments.reef_memory_threshold import Threshold
from mqr.studies.reef_memory import Dense, Packed, SHAPES, Student, actions, predict
from mqr.studies.reef_memory_active import Guarded


class MemoryTests(unittest.TestCase):
    def test_same_board_lower_bound(self):
        cert = certificate()
        self.assertEqual(cert['ceiling'], 277)
        self.assertEqual(len(cert['menu']), 15)
        rng = random.Random(297)
        for _ in range(10):
            history = list(WITNESS)
            for k in range(2):
                history[k:72:2] = rng.sample(history[k:72:2], 36)
            self.assertEqual(certificate(tuple(history))['menu'], cert['menu'])

    def test_all_delays_and_overflow(self):
        rng = random.Random(291)
        for budget in SHAPES:
            ring, queue = (Packed(k, budget) for k in ('ring', 'queue'))
            points = [rng.randrange(100) for _ in range(195)]
            for idx, p in enumerate(points):
                ring.push(p)
                queue.push(p)
                self.assertEqual(len(ring.data), budget)
                self.assertEqual(len(queue.data), budget)
                for lag in (1, min(96, idx + 1)):
                    self.assertEqual(ring.read(lag), queue.read(lag))
            for lag in range(1, 97):
                self.assertEqual(ring.read(lag), ring.codes[points[-lag]])
                self.assertEqual(queue.read(lag), ring.read(lag))
            self.assertNotEqual(ring.data, queue.data)

    def test_strict_capacity(self):
        for budget, accepted in zip(SHAPES, (14, 28, 38, 57, 96)):
            bank = Packed('suffix', budget)
            for point in WITNESS:
                bank.push(point)
            self.assertEqual(bank.capacity, accepted)
            self.assertLessEqual(100 ** accepted, 1 << (8 * budget))
            self.assertEqual(bank.read(accepted), WITNESS[-accepted])
            if accepted < 96:
                self.assertEqual(bank.read(accepted + 1), -1)
                self.assertGreater(100 ** (accepted + 1), 1 << (8 * budget))

    def test_discrete_teacher_matches_all_geometries(self):
        pair = np.array([(13, 56), (12, 17), (67, 39), (33, 31)])
        query = np.array([29, 12, 14, 32])
        labels = np.array([[teacher(p, tuple(pts), k) for k in range(8)]
                           for p, pts in zip(query, pair)])
        p = predict(np.eye(100)[query], pair)
        np.testing.assert_array_equal(actions(p, pair), labels)
        rev = pair[:, ::-1]
        np.testing.assert_array_equal(actions(predict(np.eye(100)[query], rev), rev), 1 - labels)
        np.testing.assert_array_equal(actions(np.full(8, .5), pair[-1]), np.ones(8))

    def test_dense_recurrences_have_same_encoder_or_declared_gain(self):
        x = np.array([list(WITNESS), list(reversed(WITNESS))])
        for budget in SHAPES:
            dense, fade = (Dense(k, budget) for k in ('dense', 'contract'))
            np.testing.assert_allclose(.98 * dense.a, fade.a, atol=1e-14)
            self.assertLess(dense.error, 1e-13)
            h = dense.encode(x)
            self.assertEqual(h.nbytes, 2 * budget)
            self.assertEqual(h.dtype, np.int8)
            z = dense.probabilities(h, np.array([1, 96]))
            np.testing.assert_allclose(z.sum(1), np.ones(2))
            self.assertTrue(np.all(z >= 0))

    def test_bad_lag(self):
        bank = Packed('ring', 32)
        for lag in (False, 0, -1, 97):
            with self.assertRaises(ValueError):
                bank.read(lag)
        with self.assertRaises(ValueError):
            bank.push(100)

    def test_precommit_and_read_only_return(self):
        for s in (Student(), Guarded('split'), Threshold('single')):
            s.begin(0)
            p = np.array([1., 0., 0., 0., 0., 0., 0., 0.])
            pair = np.array([17, 14])
            for _ in range(16):
                before = s.shared.copy()
                _, buy = s.offer(p, pair)
                with self.assertRaises(ValueError):
                    s.offer(p, pair)
                with self.assertRaises(ValueError):
                    s.settle(None if buy else True)
                s.settle(True if buy else None)
                np.testing.assert_array_equal(before, s.shared)
            s.finish()
            self.assertEqual(s.paid, 16 if type(s) is Student else 2)
            before = s.shared.copy()
            s.begin(0)
            for _ in range(16):
                _, buy = s.offer(p, pair)
                self.assertFalse(buy)
                s.settle(None)
            s.finish()
            np.testing.assert_array_equal(before, s.shared)

    def test_no_fee_for_uninformative_choices(self):
        for s in (Guarded('strong'), Threshold('single'), Threshold('low')):
            s.begin(4)
            for _ in range(16):
                _, buy = s.offer(np.ones(8) / 3, np.array([17, 14]))
                self.assertFalse(buy)
                s.settle(None)
            s.finish()
            self.assertEqual(s.paid, 0)
            np.testing.assert_allclose(s.shared, .125)

    def test_distinguish_first_and_sustained_hit(self):
        self.assertEqual(clocks(np.array([2000] * 17)), (0, 0))
        self.assertEqual(clocks(np.array([1000] * 17)), (17, 17))
        self.assertEqual(clocks(np.array([2000] + [1000] * 16)), (0, 17))
        self.assertEqual(clocks(np.array([1000, 2000, 1000] + [2000] * 14)), (1, 3))


if __name__ == '__main__':
    unittest.main()

