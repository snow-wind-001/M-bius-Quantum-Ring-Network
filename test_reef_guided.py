"""Active variations and cross-lesson consistency. No GPU or network needed."""
from itertools import product
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.reef_classroom import Journal, Tutor, base
from mqr.studies.dune_agent import H, T, INV
from mqr.studies.reef_guided import length, select
from mqr.studies.reef_review import feasible
from mqr.studies.reef_stream import Stream
from test_reef_stream import Stub


class ReviewTest(unittest.TestCase):
    def test_joint_conflict(self):
        s = Stream()
        s.partial = {('A','B',b'x'):T[0]|T[7],('A','B',b'y'):T[1]|T[2]|T[3]|T[5]|T[6]}
        self.assertFalse(feasible(s))
        with TemporaryDirectory() as d:
            j = Journal(Path(d)/'log',11,Stub())
            j.tutor.school = s
            with self.assertRaisesRegex(ValueError,'同时成立'):
                j.pack(j.tutor,[])
        s.partial = {('A','B',b'x'):T[1],('B','A',b'y'):T[INV[1]]}
        self.assertTrue(feasible(s))
        s.partial['B','A',b'y'] = T[1]
        self.assertFalse(feasible(s))

    def test_inconsistent_cycle(self):
        a = H[0]&T[0]|H[1]&T[1]
        b = H[1]&T[0]|H[0]&T[1]
        s = Stream()
        s.partial = {('A','B',b'x'):a,('C','D',b'x'):a,('A','B',b'y'):a,('C','D',b'y'):b}
        self.assertFalse(feasible(s))
        s.partial['C','D',b'y'] = a
        self.assertTrue(feasible(s))
        with self.assertRaises(ValueError):
            feasible(s,1)

    def test_random_constraints_against_exhaustive(self):
        rng = random.Random(29093)
        for _ in range(80):
            s = Stream()
            clauses = {}
            for (u,v),key in product([('A','B'),('C','D')],[b'x',b'y']):
                z = sum(1<<k for k in range(32) if rng.random()<.17)
                clauses[u,v,key] = z
                if rng.getrandbits(1):
                    z = sum(1<<(8*i+INV[g]) for i,g in product(range(4),range(8)) if z&H[i]&T[g])
                    u,v = v,u
                s.partial[u,v,key] = z
            expect = any(all(clauses[u,v,key]&H[i]&T[g]
                             for (u,v,g),(key,i) in product((('A','B',p),('C','D',q)),((b'x',x),(b'y',y))))
                         for p,q,x,y in product(range(8),range(8),range(4),range(4)))
            self.assertEqual(feasible(s),expect)

    def test_question_selector(self):
        self.assertAlmostEqual(length([.8,.1,.05,.05]),1.3)
        v = np.array([[0,0,0,0],[0,0,1,1],[1,0,0,0]],bool)
        w = np.array([.8,.1,.05,.05])
        self.assertEqual(select(v,w,'guided'),2)
        self.assertEqual(select(v,w,'count'),1)
        self.assertIsNone(select(v[:1],w,'guided'))

    def test_bad_identity(self):
        t = Tutor(29004)
        for invalid in ('','AB','ab'):
            with self.assertRaises(ValueError):
                t.apply(dict(op='play',text=[invalid,'C',base.WORDS[0][0]],signal='guide'),Stub())

    def test_alternate_label_and_deployment(self):
        with TemporaryDirectory() as d:
            path = Path(d)/'new.review'
            j = Journal(path,29019,Stub())
            def send(op, **kw):
                return j.handle(dict(version=j.version,op=op,**kw))
            different = paid = 0
            for i in range(2):
                if i:
                    send('next')
                for k in range(16):
                    r = send('play',text=['C','A',base.WORDS[1][0]],signal='guide')
                    t = j.tutor
                    v = r['last']
                    self.assertEqual(t.board.move_history[32+2*k],v['real'][v['played']])
                    if r['pending']:
                        paid += 1
                        different += set(v['pair'])!=set(v['real'])
                        y = base.study.base.judge(t.board.move_history[:32+2*k],v['pair'],11)
                        send('mark',correct=bool(y==v['a']))
            self.assertGreater(different,0)
            self.assertEqual(send('accept')['paid'],paid)
            self.assertEqual(j.tutor.school.infer('C','A',base.cues()[base.WORDS[1][0]]),11)
            self.assertEqual(Journal(path,29019,None).view(),j.view())


class PatientTest(unittest.TestCase):
    def test_delayed_challenge_receipts_on_unfiltered_games(self):
        from experiments import reef_patient as experiment
        from mqr.studies.reef_patient import Patient
        from experiments.reef_stream import cues
        for arm in ('wait','guided','passive','prefer','confident','queue'):
            r = experiment.schedule(29501)[0][0]
            s = Patient(arm)
            s.begin(r.u,r.v,cues()[r.text])
            trace = [s.guess.best]
            for j in (0,1):
                experiment.prior.game(s,r,random.Random(29501000+j),trace,[])
            s.finish()
            self.assertEqual(s.paid,len(trace)-1)
            self.assertTrue(s.mask & (1<<r.code))
            self.assertTrue(0<=s.count['alternative']<=s.paid)


if __name__=='__main__':
    unittest.main()
