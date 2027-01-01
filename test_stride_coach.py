"""E11 teacher protocol, no downloads or model cache."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.stride_arena import draw
from mqr.studies.stride_coach import Coach
from mqr.studies.stride_language import bodies
from test_orbit_coach import event_table, render
from test_orbit_student import Q
from test_stride_student import make_student


class CoachTests(unittest.TestCase):
    def setUp(self) -> None:
        self.parent = make_student().parent
        self.coach = Coach(self.parent, 'a'*64, event_table(), 'qwen')
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/'session.e11'

    def transact(self, k: int, i: int = 0) -> dict:
        coach = self.coach
        ep = draw(11612+17*i+k, 2*(k % 7))
        coach.observe(ep.moves.tolist(), True)
        form = int(k >= 8)
        response = coach.ask(bodies('TP'[form], i, 4), Q[4+2*i+form], render)
        token, rows = response['commitment'], response['requested']
        with self.assertRaises(ValueError):
            coach.feedback('wrong token', [])
        with self.assertRaises(RuntimeError):
            coach.publish(self.path)
        with self.assertRaises(ValueError):
            coach.feedback(token, [1]*len(rows)+[False])
        a = np.asarray(response['signed'])
        target = ep.truth[:, 3, i]*ep.truth[:, 4, 1]
        out = coach.feedback(token, (a[rows] == target[rows]).tolist())
        with self.assertRaises(ValueError):
            coach.feedback(token, [])
        return out

    def test_interleave_and_resume_with_two_unfinished_questions(self) -> None:
        for j in range(3):
            for i in (1, 0):
                self.transact(j, i)
        self.assertEqual(self.coach.status()['in_progress'], 2)
        self.assertEqual(self.coach.status()['decisions'], 0)
        self.coach.publish(self.path)
        with self.assertRaises(RuntimeError):
            self.coach.observe(draw(100).moves.tolist(), True)
        with self.assertRaises(ValueError):
            Coach(self.parent, 'a'*64, event_table(), 'factor', self.path.read_bytes())
        before = self.coach.status()['paid']
        self.coach = Coach(self.parent, 'a'*64, event_table(), 'qwen', self.path.read_bytes())
        self.assertEqual(self.coach.status()['paid'], before)
        for j in range(3, 12):
            for i in (0, 1):
                out = self.transact(j, i)
                self.assertEqual(out['window'], j+1)
                self.assertEqual(out['decision'] is None, j < 11)
        self.assertEqual(self.coach.status()['decisions'], 2)
        self.assertEqual(self.coach.status()['in_progress'], 0)
        with self.assertRaises(ValueError):
            self.coach.publish(self.path)
        self.coach.publish(self.path.with_name('next.e11'))
        ep = draw(21500, 24)
        self.coach.observe(ep.moves.tolist())
        served = self.coach.ask(bodies('H', 0, 4), Q[9], render)
        self.assertEqual(served['requested'], [])
        self.assertEqual(len(served['signed']), 32)
        self.assertEqual(self.coach.status()['unsaved'], 0)

    def test_render_failure_is_a_no_op(self) -> None:
        coach = self.coach
        body = bodies('T', 2, 5)
        with self.assertRaises(RuntimeError):
            coach.ask(body, Q[5], render)
        layout = draw(11201).moves.tolist()
        for bad in (layout[:8], layout[1:], [[5]*20]*32, [[-1]*20]*32):
            with self.assertRaises(ValueError):
                coach.observe(bad, True)
        coach.observe(layout, True)
        with self.assertRaises(ZeroDivisionError):
            coach.ask(body, Q[5], lambda score: 1/0)
        self.assertEqual(coach.status()['in_progress'], 0)
        self.assertTrue(coach.status()['staged'])
        with self.assertRaises(ValueError):
            coach.ask('unknown', Q[5], render)
        token = coach.ask(body, Q[5], render)['commitment']
        with self.assertRaises(RuntimeError):
            coach.observe(layout, False)
        self.assertEqual(coach.feedback(token, [True, False])['total'], 2)
        self.assertEqual(coach.status()['registered'], 0)


if __name__ == '__main__':
    unittest.main()
