"""Offline causality, growth, intervention and protected readout tests for E23."""
import json
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np

from experiments.fjord_scale import cube
from experiments.inlet_live import Archive
from experiments.inlet_study import Exam, TEXT, play, school
from experiments.keel_play import closest
from mqr.studies.inlet_agent import (Race, SHAPES, Student, TRUTH, ballots, chain,
                                      language, readings)
from mqr.studies.inlet_scale import prior


class Dummy:
    full = False

    def reply(self, b):
        return b.legal_moves(include_pass=False)[0]


class Study(unittest.TestCase):
    def test_closed_form_update(self):
        r = Race(prior({74,77,196}),np.array([.1,-.4]),False)
        rng = random.Random(732)
        for i in range(12):
            bits = rng.getrandbits(64)
            obs = TRUTH[ballots(bits)]==i%2
            before = r.mass.copy()
            p = before[obs].sum()
            correction = .88*before*(obs-p)/(.06+.88*p)
            r.observe(bits,i%2)
            np.testing.assert_allclose(before+correction,r.mass,atol=2.e-14)
            self.assertAlmostEqual(1.,r.mass.sum(),places=12)
            self.assertTrue((r.mass[:32,2:]==0).all())

    def test_route_intervention(self):
        text = TEXT[0],TEXT[1]
        for i in range(8):
            x = [i&1,(i>>1)&1,i>>2]
            for j in range(4):
                w = np.array([(-1)**(j>>1),(-1)**(1+(j&1))])
                self.assertEqual(chain(text,x,w,'live'),TRUTH[i,j])
                self.assertEqual(chain(text,x,w,'cut'),TRUTH[8+i,j])
        for s,row in language().items():
            self.assertAlmostEqual(sum(row['live']),0.)
            self.assertGreater(row['live'][1]*row['direct'][1],0.)

    def test_precommit_and_sliding(self):
        rng = random.Random(737)
        t = school(23004,False)[0]
        seq = [rng.randrange(100) for _ in range(130)]
        for mode in ('joint','fifo'):
            s = Student(mode)
            s.enter(t.name,t.text)
            for n,p in enumerate(seq):
                s.push(p)
                if n<31:
                    continue
                v = s.state.votes((7,98))
                for lag in range(32):
                    self.assertEqual((v>>(2*lag))&1,closest(seq[:n+1],(7,98),lag))
            before = s.W.copy()
            s.act((7,98))
            np.testing.assert_array_equal(s.W,before)
            with self.assertRaises(ValueError):
                s.act((7,98))
            with self.assertRaises(ValueError):
                s.enter(t.name,t.text)
            with self.assertRaises(ValueError):
                s.receipt(1)
            s.receipt(None)
            self.assertEqual(s.learning[t.name].n,0)
            with self.assertRaises(ValueError):
                s.receipt(True)

    def test_exam_packed_scores(self):
        for arm in ('joint','cut','table','free'):
            s = Student(arm)
            t = school(23004,False)[0]
            s.enter(t.name,t.text)
            rng = random.Random(184)
            exact = []
            for _ in range(8):
                histories,pair = cube(t,rng)
                hits = []
                for h in histories:
                    for p in h:
                        s.push(p)
                    hits.append(s.predict(t.name,s.state.votes(pair))==t.label(h,pair))
                exact.append(hits)
            score = Exam(t,184).score(s,t.name)
            self.assertEqual(score,(np.mean(np.all(exact,axis=1)),np.mean(exact)))

    def test_protected_transfer_and_refusal(self):
        tasks = school(23004,False)
        s = Student()
        a,b = tasks[:2]
        play(s,a,2300400,None,None)
        self.assertIn(a.name,s.saved)
        old = s.W@s.keys[a.name]
        play(s,b,2300401,None,None)
        np.testing.assert_allclose(old,s.W@s.keys[a.name],atol=1.e-12)
        values = [s._run(a.name,[i&1,(i>>1)&1,i>>2]) for i in range(8)]
        s.W[1] *= -1
        self.assertFalse(s.compact(a.name))
        self.assertIsNone(s.saved[a.name].compiled)
        s.W[1] *= -1
        self.assertTrue(s.compact(a.name))
        s.W.fill(0.)
        self.assertEqual(values,[s._run(a.name,[i&1,(i>>1)&1,i>>2]) for i in range(8)])

    def test_early_wake_and_plateau(self):
        t = school(23004,False)[40]
        s = Student()
        play(s,t,2300440,None,None)
        self.assertIn(t.name,s.saved)
        s.enter(t.name,t.text)
        self.assertEqual(s.state.width,8)
        before = s.W.copy()
        self.assertEqual(s.meter['trial'],1)
        nxt = school(23004,False)[4]
        s.enter(nxt.name,nxt.text)
        self.assertEqual(s.state.width,32)
        np.testing.assert_allclose(before@s.keys[t.name],s.W@s.keys[t.name],atol=1.e-12)
        self.assertEqual(s.meter['expand'],1)

    def test_skip_gate_deadlock_and_escape(self):
        t = school(23004,False)[0]
        for fixed in (True,False):
            s = Student(threshold=.995, selective=True, relative=not fixed)
            s.enter(t.name,t.text)
            for p in range(32):
                s.push(p)
            trial = s.learning[t.name]
            trial.mass.fill(0.)
            trial.mass[0,:2] = [.975,.025]
            trial.n = 8
            trial.best()
            self.assertEqual(s.act((15,45))[1],not fixed)
            s.receipt(None)
            trial.mass.fill(0.)
            trial.mass[0,0],trial.mass[1,0] = .975,.025
            trial.best()
            for _ in range(12):
                self.assertFalse(s.act((98,99))[1])
                s.receipt(None)
            self.assertEqual(s.act((98,99))[1],not fixed)

    def test_journal(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'qa'
            a = Archive(path,817,Dummy())
            first = a.view()
            def apply(op,**kw):
                return a.handle(dict(version=a.version,op=op,**kw))
            def step():
                return apply('play',text=TEXT[:2],signal='birch')
            step()
            self.assertEqual(Archive(path,817,Dummy()).view(),a.view())
            with self.assertRaises(ValueError):
                a.handle(dict(op='mark',correct=True,version=first['version']))
            apply('mark',correct=False)
            b = apply('correct')
            self.assertFalse(b['correctable'])
            self.assertEqual(b['correct'],1)
            for _ in range(19):
                step()
                apply('skip')
            self.assertIsNotNone(a.view()['margin'])
            apply('next')
            self.assertEqual(a.view(),Archive(path,65,Dummy()).view())
            self.assertNotIn('private',json.dumps(a.records))


if __name__=='__main__':
    unittest.main()
