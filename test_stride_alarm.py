"""Offline checks for precommitment, polarity invariance and deferred prior withdrawal."""
from itertools import combinations
import unittest

import numpy as np

from mqr.studies.stride_alarm import Alarm, flatten
from mqr.studies.stride_language import bodies
from mqr.studies.stride_student import Candidate, K
from test_stride_student import make_student, Q


class AlarmTests(unittest.TestCase):
    def test_reweighting_is_exact_uniform_replay(self) -> None:
        x = np.random.default_rng(11661).choice([-1, 1], size=(2, K))
        y = x[:, 7]
        old = np.full(K, .01/(K-1))
        old[7] = .99
        t = Candidate(Q[0], old)
        reference = Candidate(Q[0], np.full(K, 1/K))
        for candidate in (t, reference):
            candidate.settle(x, y, {0, 1, 2}, 0.)
        self.assertTrue(t.stop)
        flatten(t)
        np.testing.assert_array_equal(t.corr, reference.corr)
        self.assertEqual((t.code, t.confidence, t.stop, t.n, t.j),
                         (reference.code, reference.confidence, False, 2, 1))

    def test_feedback_order_direction_and_release_timing(self) -> None:
        for polarity in (True, False):
            s = make_student('qwen')
            alarm = Alarm(s)
            x = np.ones((32, 5, 4), dtype=int)
            ids = np.array([3, 17])
            for j in range(2):
                alarm.offer(x, bodies('T', 0, j+1), Q[j], ids)
                self.assertEqual(alarm.trigger, 0)
                self.assertEqual(alarm.locked[2], 1)
                with self.assertRaises(ValueError):
                    alarm.feedback([1, 0])
                self.assertEqual(s.paid, j*2)
                self.assertEqual(len(alarm.history), j)
                alarm.feedback([polarity, not polarity])
            self.assertEqual((alarm.trigger, s.mode, s.paid), (4, 'qwen', 4))
            self.assertFalse(alarm.active)
            s.attempts[0, 1].stop = True
            _, req = alarm.offer(x, bodies('T', 0, 1), Q[0], ids)
            self.assertEqual((s.mode, s.paid, alarm.reopened), ('reset', 4, 1))
            np.testing.assert_array_equal(req, ids)
            alarm.feedback([True, True])
            self.assertEqual((s.paid, len(alarm.history)), (6, 2))

    def test_once_per_name_and_maximum_eight(self) -> None:
        alarm = Alarm(make_student('qwen'))
        bits = np.ones((32, 5, 4), dtype=int)
        for j, pair in enumerate(list(combinations(range(10), 2))[:9]):
            alarm.offer(bits, bodies('T', *pair), Q[j], np.array([0, 1]))
            alarm.feedback([True, j not in (0, 8)])
        self.assertEqual(len(alarm.history), 8)
        self.assertEqual(alarm.trigger, 0)
        self.assertEqual(sum(h['conflict'] for h in alarm.history), 1)


if __name__ == '__main__':
    unittest.main()
