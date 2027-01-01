"""Feedback policy tests independent of local model weights."""
from __future__ import annotations

from unittest.mock import Mock, patch
import unittest

import numpy as np

from experiments.relay_budget import lesson
from experiments.relay_live import interact
from experiments.relay_request import request_feedback
from mqr.studies.relay_anchor import ReferenceSession
from mqr.studies.relay_route import RouteLearner
from mqr.studies.relay_arena import Arena
from mqr.studies.relay_session import Session
from mqr.studies.relay_student import Learner, Query


class PaymentTests(unittest.TestCase):
    def setUp(self) -> None:
        event = np.random.default_rng(752).normal(size=(2, 100, 3))
        self.arena = Arena(515, event)
        self.student = Learner(3, gates=(4,))
        self.queries = [Query(v, 0., 1.) for v in np.eye(12)]

    def test_stop_uses_paid_preupdate_hits_and_still_acts(self) -> None:
        eps = [self.arena.draw(2) for _ in range(4)]
        for ep, n in zip(eps, (16, 13, 14, 0)):
            ep.grade = Mock(return_value=np.arange(16) < n)
            ep.commit = Mock(wraps=ep.commit)
        trace = lesson(self.student, eps, [self.queries[0]]*4, 0, 2, False, False)
        self.assertEqual([t['paid_hits'] for t in trace], [16, 13, 14, None])
        self.assertEqual(self.student.n, 48)
        self.assertEqual([ep.commit.call_count for ep in eps], [1]*4)
        eps[-1].grade.assert_not_called()

    def test_novel_skips_repeats_including_last_and_archives_paid_data(self) -> None:
        eps = [self.arena.draw(2) for _ in range(4)]
        lesson(self.student, [self.arena.draw(2) for _ in range(4)],
               [self.queries[2]]*4, 2, 4, False, False)
        q = [self.queries[k] for k in [0, 0, 1, 0]]
        with patch.object(self.student, 'retain', wraps=self.student.retain) as retain:
            trace = lesson(self.student, eps, q, 0, 4, True, False, policy='novel')
            self.assertIs(retain.call_args.args[0], eps[2].states)
        self.assertEqual([r['paid_hits'] is not None for r in trace], [True, False, True, False])
        self.assertEqual(self.student.n, 64+32)

    def test_skip_first_still_pays_every_followup(self) -> None:
        eps = [self.arena.draw(2) for _ in range(5)]
        s = Session(self.student, 'test')
        for ep in eps[:4]:
            interact(s, ep, self.queries[0], 0, None, self.queries, self.arena.event)
        with patch.object(eps[4], 'grade', side_effect=AssertionError('unpaid')):
            y, _, t = interact(s, eps[4], self.queries[8], 8, 0, self.queries,
                               self.arena.event, request=False)
        self.assertIsNone(y)
        self.assertIsNone(t['correct'])
        self.assertEqual(t['terminal'], 16)
        self.assertEqual(len(t['correct2']), 16)
        self.assertEqual(s.paid, 80)
        self.assertEqual(self.student.n + s.pending(), 80)
        self.assertFalse(any(np.array_equal(k, self.queries[8].cue) for k in self.student.keys))

    def test_reference_protects_first_slot_without_losing_last_direction(self) -> None:
        model = RouteLearner(3, align=True, continuity=True, gates=(4,))
        s = ReferenceSession(model, 'version')
        y = np.tile([1, -1], 8)
        x = np.zeros((16, 2, 3))
        x[:, 0, 0] = y
        for j in range(4):
            s.observe({4: x}, self.queries[0], y)
        s.observe({4: x}, self.queries[1], -y)
        with self.assertRaises(RuntimeError):
            s.dump()
        self.assertEqual(model.bindings, [0, 1])
        direction = np.array([-1., 0., 0., 0., 0., 0.])
        s.archive({4: x}, self.queries[1], -y, direction)
        restored = ReferenceSession.load(s.dump(), 'version')
        self.assertEqual(restored.student.anchors[0][1], 0)
        np.testing.assert_array_equal(restored.student.directions[0], direction)

    def test_request_boundary_uses_absolute_margin(self) -> None:
        v = np.zeros(16)
        v[:14] = -.35
        for name in ('full', 'distinct', 'active'):
            self.assertTrue(request_feedback(name, False, v))
        self.assertFalse(request_feedback('active', True, v))
        v[0] = .349
        self.assertTrue(request_feedback('active', True, v))
        self.assertFalse(request_feedback('distinct', True, v))
        with self.assertRaises(ValueError):
            request_feedback('active', True, np.full(16, np.nan))


if __name__ == '__main__':
    unittest.main()
