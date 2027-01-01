"""Checks of one-bit active queries, diagnostics and persistent personal lessons."""
from copy import deepcopy
from math import erfc,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiments import prism_classroom as room
from mqr.studies.prism_floor import protected_question
from mqr.studies.prism_query import gain, redirect, choose
from mqr.studies.prism_threshold import Guarded
from mqr.studies.loom_filter import unit


class Information(unittest.TestCase):
    def test_two_feedback_integral(self):
        rng = np.random.default_rng(33030)
        x = rng.normal(size=(8,12))
        s = Guarded([0,1])
        s.propose((0,1),x[0])
        s.settle(True)
        mu = s.posterior @ np.stack([p.m for p in s.live])
        v = gain(s.live,s.posterior,x)
        for claim,diff in zip(v,x):
            px = unit(diff)
            prior = np.array([.5*erfc((1-2*c)*r/sqrt(2.)) for c,r in (p.decide(px) for p in s.live)])
            expected = 0.
            for label in (0,1):
                joint = s.posterior*(prior if label else 1-prior)
                experts = deepcopy(s.live)
                for model in experts:
                    model.update(px,label)
                y = (joint/joint.sum())@np.stack([p.m for p in experts])
                expected += joint.sum()*np.linalg.norm(y-mu)**2
            self.assertAlmostEqual(expected,claim,12)

    def test_floor_matches_available_set(self):
        rng = np.random.default_rng(33031)
        s = Guarded([2,4])
        for j in range(12):
            x = rng.normal(size=(28,12))
            s.propose((0,1),x[0],request=True)
            i,k,r = protected_question(s,x)
            self.assertEqual(k,choose(s,x))
            if not s.active:
                f = gain([s.live[0]],np.ones(1),x)
                v = gain(s.live,s.posterior,x)
                self.assertGreaterEqual(r,.9)
                self.assertAlmostEqual(v[i],max(v[f>=.9*max(f)]))
            else:
                self.assertEqual(k,i)
            s.settle(bool(j%2))

    def test_redirect_consumes_one_label(self):
        s = Guarded([3,4])
        x,y = np.eye(12)[:2]
        with self.assertRaises(ValueError):
            redirect(s,x)
        s.propose((0,1),x)
        w = s.w.copy()
        redirect(s,y)
        np.testing.assert_array_equal(w,s.w)
        s.settle(True)
        self.assertEqual(s.paid,1)
        self.assertEqual(s.actions,1)
        self.assertGreater(s.w@y,0.)
        self.assertEqual(s.w@x,0.)
        with self.assertRaises(ValueError):
            s.settle(False)


class Classroom(unittest.TestCase):
    def encode(self,j,word):
        return np.eye(6)[j].tolist()

    def reply(self,board):
        return board.legal_moves(include_pass=False)[0]

    def setUp(self):
        self.dir = TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = Path(self.dir.name)/'ledger'
        white = patch.object(room.room,'whitening',return_value=np.eye(12))
        white.start()
        self.addCleanup(white.stop)
        self.log = room.Journal(self.path,330012,self)
        self.q = ['new chain','last move']

    def send(self,op,**args):
        return self.log.handle(dict(op=op,version=self.log.version,**args))

    def test_correction_and_audit_isolation(self):
        state = self.send('ask',text=self.q)
        self.assertTrue(state['pending'])
        self.assertEqual(self.log.view(),room.Journal(self.path,0,None).view())
        self.send('mark',correct=False)
        self.assertEqual(self.send('correct')['paid'],1)
        self.send('seal')
        self.send('teach',text=['new chain','earlier'])
        self.send('mark',correct=False)
        direction = self.log.tutor.student.w.copy()
        audit = self.send('test',text=self.q)
        self.assertTrue(audit['testing'])
        with self.assertRaises(ValueError):
            self.send('teach',text=self.q)
        self.send('mark',correct=audit['last']['options'][1]==audit['last']['move'])
        self.assertEqual(self.log.view()['saved'][0]['exam'],[1,1])
        self.assertEqual(self.send('correct')['saved'][0]['exam'],[0,1])
        self.assertEqual(self.log.view()['paid'],2)
        np.testing.assert_array_equal(direction,self.log.tutor.student.w)
        self.assertEqual(self.log.view(),room.Journal(self.path,0,None).view())

    def test_fixed_question_and_skip(self):
        s = self.send('teach',text=self.q)
        self.assertEqual(s['last']['options'],s['last']['probe'])
        self.send('skip')
        self.assertEqual(self.log.view()['paid'],0)
        with self.assertRaises(ValueError):
            self.send('seal')

    def test_consistency_across_double_pass(self):
        for j in range(17):
            row = self.send('ask',text=self.q)
            if row['pending']:
                self.send('mark',correct=bool(j%2))
        self.assertEqual(self.log.view()['games'],1)
        self.assertEqual(self.log.view(),room.Journal(self.path,0,None).view())


if __name__=='__main__':
    unittest.main()
