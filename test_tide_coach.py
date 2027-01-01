"""Exercise the E12 public transaction protocol using a small deterministic parent."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiments.stride_arena import draw
from mqr.studies.tide_coach import Coach
from mqr.studies.tide_language import bodies
from test_orbit_coach import event_table, render
from test_tide_checkpoint import ROOT, KEY, Q, learner, settle


class CoachTests(unittest.TestCase):
    def setUp(self) -> None:
        self.source = learner().parent
        self.c = Coach(self.source, ROOT, event_table(), 'active')
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)/'demo.e12'

    def test_rollback_then_resume_active_selection(self) -> None:
        ep = draw(523012)
        self.c.observe(ep.moves.tolist(), True)
        text = bodies('T', *KEY)
        with self.assertRaises(ZeroDivisionError):
            self.c.ask(text,Q[6],lambda score:1/0)
        self.assertEqual(self.c.status()['paid'],0)
        self.assertTrue(self.c.status()['staged'])
        first = self.c.ask(text,Q[6],render)
        with self.assertRaises(ValueError):
            self.c.feedback('wrong',[True,True])
        with self.assertRaises(ValueError):
            self.c.feedback(first['commitment'],[])
        with self.assertRaises(RuntimeError):
            self.c.publish(self.path)
        self.c.feedback(first['commitment'],[False,True])
        with self.assertRaises(ValueError):
            self.c.feedback(first['commitment'],[True,False])
        self.c.publish(self.path)
        restored = Coach(self.source,ROOT,event_table(),'active',self.path.read_bytes())
        self.assertEqual((restored.status()['window'],restored.status()['paid']),(1,2))
        self.assertEqual(restored.student.current,KEY)
        with self.assertRaises(ValueError):
            Coach(self.source,ROOT,event_table(),'filter',self.path.read_bytes())
        restored.observe(ep.moves.tolist(),True)
        with self.assertRaises(ValueError):
            restored.ask(bodies('P', *KEY),Q[7],render)
        retry = restored.ask(text,Q[6],render)
        self.assertIn(len(retry['requested']), (0,2))

    def test_projection_failure_freezes_serving_and_keeps_cost(self) -> None:
        s = self.c.student
        initial = s.w.copy()
        for j in range(11):
            settle(s,j)
        with patch('mqr.studies.tide_student.orthogonal_fit',side_effect=ArithmeticError):
            _, info = settle(s,11)
        self.assertEqual(info['decision']['reasons'], ['protection'])
        self.assertEqual(info['decision']['step'],0.)
        np.testing.assert_array_equal(s.w,initial)
        self.assertGreaterEqual(s.paid,10)
        self.assertEqual(len(s.index),0)

    def test_verified_compact_path_and_ambiguous_query(self) -> None:
        issue = self.c.verify([draw(100).moves],[draw(121).moves])
        self.assertTrue(issue['folded'])
        ep = draw(508,24)
        self.c.observe(ep.moves[:2].tolist())
        with self.assertRaises(RuntimeError):
            self.c.verify([draw(100).moves],[draw(101).moves])
        with self.assertRaises(ValueError):
            self.c.ask('Bison Mango Satin Owl',Q[6],render)
        never = self.c.ask(bodies('U',*KEY),Q[6],render)
        self.assertEqual(never['requested'],[])
        self.assertEqual(never['scores'],[0.,0.])
        self.assertEqual(self.c.status()['paid'],0)


if __name__ == '__main__':
    unittest.main()
