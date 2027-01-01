"""Offline E32 invariants for belief transfer, feedback timing and protected actions."""
import itertools
from math import exp, log, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from analysis.loom_score import first
from experiments import loom_classroom as room
from experiments.loom_switch import schedule
from mqr.studies.loom_balance import transport
from mqr.studies.loom_bank import Axis
from mqr.studies.loom_filter import OrthogonalDelay, Posterior, ratio, unit
from mqr.studies.loom_switch import Tracking, RATE


class Direction(unittest.TestCase):
    def test_signed_cycle_overwrite(self):
        q = np.roll(np.eye(32), 1, axis=0)
        q[0,-1] *= -1
        np.testing.assert_array_equal(q.T@q, np.eye(32))
        r = OrthogonalDelay()
        with self.assertRaises(ValueError):
            r.query((1,))
        x = np.zeros(32)
        for i in range(155):
            x = q@x
            x[0] = i%100+1
            r.push(i%100)
            np.testing.assert_array_equal(r.state, x)
        self.assertEqual(r.query((1,2,4,32)), [54,53,51,23])

    def test_sqrt_update_matches_direct(self):
        rng = np.random.default_rng(32401)
        L = rng.normal(size=(12,12))
        c = L@L.T + .2*np.eye(12)
        student = Posterior(c)
        for i in range(120):
            x = unit(rng.normal(size=12))
            y = i%2
            s = sqrt(x@c@x+student.noise**2)
            t = (2*y-1)*student.m@x/s
            v = c@x/s
            new = student.m+(2*y-1)*ratio(t)*v
            updated = c-ratio(t)*(ratio(t)+t)*np.outer(v,v)
            student.update(x,y)
            np.testing.assert_allclose(student.m,new,atol=1.e-11,rtol=0.)
            np.testing.assert_allclose(student.L@student.L.T,updated,atol=1.e-11,rtol=0.)
            self.assertGreater(np.linalg.eigvalsh(updated)[0],0.)
            c = updated
        self.assertTrue(50. < ratio(-50.) < 50.021)

    def test_sign_invariant_trace_and_direct(self):
        rng = np.random.default_rng(32402)
        rows = list(rng.normal(size=(25,6)))
        target = transport(rows)
        for mode in (True,False):
            a = Axis(mode)
            for i,v in enumerate(rows):
                a.add(v*(-1)**i)
            self.assertAlmostEqual(np.trace(a.matrix()),6.)
            np.testing.assert_allclose(a.matrix(),target,atol=1.e-12)
            if not mode:
                self.assertEqual(np.count_nonzero(np.tril(a.factor,-1)),0)
        np.testing.assert_array_equal(transport(list(np.eye(6))),np.eye(6))

    def test_preconditioner_changes_the_second_response(self):
        a,b = Tracking([1,2,1,2]),Tracking([1,2,1,2],'reset')
        for m in (a,b):
            m.propose((0,1), np.eye(12)[0])
            m.settle(False)
            self.assertEqual(m.propose((2,3), np.ones(12))[0],0)
            m.settle(False)
        self.assertGreater(a.w[0],b.w[0])
        self.assertGreater(np.linalg.norm(a.w-b.w),.1)

    def test_fixed_share_probability_equals_path_sum(self):
        rng = np.random.default_rng(32403)
        s = Tracking([0,1,0,1],'full')
        likelihood = []
        for i in range(9):
            key = (0,1) if i<3 else (2,3)
            choice,ask,_ = s.propose(key,rng.normal(size=12))
            self.assertTrue(ask)
            probs = s.pending[-1][:2]
            likelihood.append(probs if choice==(i%2) else 1-probs)
            s.settle(bool(i%2))
        mass = 0.
        best = float('inf')
        for path in itertools.product((0,1),repeat=len(likelihood)):
            k = sum(x!=y for x,y in zip(path,path[1:]))
            weight = .5*RATE**k*(1-RATE)**(len(path)-1-k)
            joint = weight*np.prod([p[j] for j,p in zip(path,likelihood)])
            mass += joint
            best = min(best,-log(joint))
        self.assertAlmostEqual(exp(-s.loss[2]),mass,14)
        self.assertAlmostEqual(min(s.optimal),best,12)

    def test_receipt_and_freeze(self):
        s = Tracking([0,1,1,1])
        key = (0,1)
        x = np.arange(12,dtype=float)
        self.assertEqual(s.propose(key,x)[:2],(0,True))
        for action in (s.seal, lambda:s.settle(None),lambda:s.listen((2,3))):
            with self.assertRaises(ValueError):
                action()
        s.decline()
        self.assertEqual(s.paid,0)
        s.propose(key,x)
        s.settle(False)
        old = s.w.copy()
        s.propose((2,3),x)
        s.settle(True)
        self.assertFalse(s.listen(key))
        np.testing.assert_array_equal(old,s.w)
        self.assertFalse(s.propose(key,x)[1])
        with self.assertRaises(ValueError):
            s.settle(True)
        self.assertEqual(s.settle(None),0.)
        self.assertEqual(s.paid,2)

    def test_interruption_and_censoring(self):
        one,two = (schedule(32301,w) for w in ('related','interrupted'))
        flags = []
        for (a,u,review,_),(b,v,again,_) in zip(one,two):
            self.assertEqual((a,review),(b,again))
            if not review:
                flags.append(np.array_equal(u,v))
        self.assertEqual(flags,[True]*12+[False]*12+[True]*12)
        self.assertEqual(first(np.array([.6,.79])),33)
        self.assertEqual(first(np.array([.8,.79,.81]),True),2)


class Replay(unittest.TestCase):
    def encode(self, field, word):
        return np.eye(6)[field].tolist()

    def reply(self, board):
        return board.legal_moves(include_pass=False)[0]

    def test_restart_no_inference_or_duplicate_purchase(self):
        with TemporaryDirectory() as folder, patch.object(room,'whitening',return_value=np.eye(12)):
            path = Path(folder)/'test'
            j = room.Journal(path,32404,self)
            def send(op,**args):
                return j.handle(dict(op=op,version=j.version,**args))
            q = ['the same','the same']
            row = send('ask',text=q)
            self.assertTrue(row['pending'])
            self.assertEqual(row['paid'],0)
            self.assertEqual(row['last']['lag'],2)
            j = room.Journal(path,3,self)
            send('mark',correct=True)
            self.assertEqual(send('correct')['paid'],1)
            with self.assertRaises(ValueError):
                j.handle(dict(op='correct',version=row['version']))
            with self.assertRaises(ValueError):
                send('ask',text=['other','second'])
            record = send('seal')
            self.assertEqual(len(record['saved']),1)
            send('teach',text=['other','second'])
            send('mark',correct=False)
            old = j.tutor.student.w.copy()
            self.assertEqual(send('test',text=q)['paid'],2)
            np.testing.assert_array_equal(j.tutor.student.w,old)
            self.assertEqual(room.Journal(path,4,None).view(),j.view())

    def test_no_knowledge_from_declined_request(self):
        with TemporaryDirectory() as folder, patch.object(room,'whitening',return_value=np.eye(12)):
            j = room.Journal(Path(folder)/'test',32405,self)
            j.handle(dict(op='ask',text=['first','second'],version=j.version))
            row = j.handle(dict(op='skip',version=j.version))
            self.assertEqual(row['paid'],0)
            with self.assertRaises(ValueError):
                j.handle(dict(op='seal',version=j.version))


if __name__ == '__main__':
    unittest.main()
