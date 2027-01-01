"""Online semantic readout tests with deterministic local keys and simulated white moves."""
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np

from experiments.lagoon_live import Archive
from experiments.lagoon_study import courses,game
from mqr.studies.lagoon_agent import DIM,Readout,Student,decode,encode,outputs
from mqr.studies.lagoon_guard import StudentWithGuard,protect


class Dummy:
    full = False

    def reply(self,b):
        return b.legal_moves(include_pass=False)[0]

    def encode(self,text):
        return np.eye(1,DIM)[0].tolist()


class TestLagoon(unittest.TestCase):
    def test_cues_remain_unseen(self):
        for reverse in (True,False):
            tasks,test = courses(24709,False,reverse)
            altered,held = courses(24709,True,reverse)
            self.assertEqual([t.text for t in tasks],[t.text for t in altered])
            self.assertEqual(held,test)
            self.assertEqual(sum(t.exception for t in altered),12)
            self.assertFalse({s for t in tasks for s in t.text}&{s for t in test for s in t.text})
            self.assertEqual(len({t.lags for t in tasks+test}),64)
            for role in range(3):
                self.assertEqual(len({t.text[role] for t in tasks}),48)

    def test_scalar_policy_matches_posterior(self):
        for v in [random.Random(22+i).getrandbits(64) for i in range(8)]:
            choices = outputs(v)
            for a,b,c in np.ndindex(8,8,8):
                self.assertEqual(choices[a,b,c],decode(v,(a,b+8,c+24)))

    def test_orthogonal_growth_matches_minimum_norm(self):
        rng = np.random.default_rng(180)
        keys = rng.normal(size=(20,DIM))
        keys /= np.linalg.norm(keys,axis=1,keepdims=True)
        m = Readout('semantic')
        targets = np.eye(8)[np.arange(20)%8]
        for i,x in enumerate(keys):
            m.commit(m.propose(x,i%8),m.begin(x)[1],i%8)
        self.assertEqual(len(m.blocks),3)
        np.testing.assert_allclose(m.scores(keys),targets,atol=1.e-12)
        new = rng.normal(size=(5,DIM))
        reference = (new@keys.T)@np.linalg.solve(keys@keys.T,targets)
        np.testing.assert_allclose(m.scores(new),reference,atol=1.e-12)
        self.assertIsNone(m.propose(keys[0],1))
        self.assertTrue(m.propose(keys[0],0)[0] is None)

    def test_untrusted_reservation(self):
        tasks,_ = courses(24702)
        X = np.stack([encode(t.text) for t in tasks[:6]])
        for mode in ('semantic','ridge'):
            c = Readout(mode)
            c.commit(c.propose(X[0,0],5),c.begin(X[0,0])[1],5)
            before = c.scores(X[:2,0])
            w = c.weights.copy()
            self.assertTrue(protect(c,X[1,0]))
            self.assertEqual(c.certified,1)
            np.testing.assert_array_equal(c.weights,w)
            np.testing.assert_allclose(before,c.scores(X[:2,0]),atol=1.e-11)
            c.commit(c.propose(X[2,0],3),c.begin(X[2,0])[1],3)
            if mode=='semantic':
                np.testing.assert_allclose(before,c.scores(X[:2,0]),atol=1.e-11)

    def test_no_free_receipts(self):
        t = courses(24502)[0][0]
        s = StudentWithGuard()
        s.begin(encode(t.text))
        s.open_game()
        for i in range(32):
            s.push(i)
        before = s.mass.copy()
        pair = (52,94)
        o = s.act([pair])
        np.testing.assert_array_equal(s.mass,before)
        with self.assertRaises(ValueError):
            s.act([pair])
        with self.assertRaises(ValueError):
            s.finish()
        yes = s.pending[0].copy()
        s.receipt(bool(o.prediction))
        expected = before*(.06+.88*yes)
        np.testing.assert_allclose(s.mass,expected/expected.sum(),atol=1.e-12)
        s.finish()
        self.assertFalse(s.accepted)
        self.assertEqual(s.meter['constraints'],3)
        with self.assertRaises(ValueError):
            s.receipt(False)

    def test_all_or_none(self):
        s = StudentWithGuard()
        x = encode(courses(24503)[0][0].text)
        s.begin(x)
        s.q = (1,9,26)
        s._promote()
        self.assertTrue(s.accepted)
        prev = s.stored(x[None])
        y = encode(courses(24503)[0][1].text)
        y[1] = x[1]
        s.begin(y)
        s.q = (3,10,30)
        s._promote()
        self.assertFalse(s.accepted)
        self.assertEqual([c.certified for c in s.channels],[1]*3)
        np.testing.assert_array_equal(s.stored(x[None]),prev)

    def test_blocked_switch_and_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder)/'personal'
            a = Archive(f,54,Dummy())
            def send(op,**kw):
                return a.handle(dict(version=a.version,op=op,**kw))
            t = list(courses(24509)[0][0].text)
            t[2] = 'A new query from a teacher'
            def step():
                return send('play',signal='train',text=t)
            first = step()
            self.assertTrue(first['pending'])
            with self.assertRaises(ValueError):
                send('next')
            send('mark',correct=False)
            send('correct')
            self.assertEqual(Archive(f,99,Dummy()).view(),a.view())
            for j in range(3):
                for i in range(15 if j==0 else 16):
                    if step()['pending']:
                        send('skip')
                send('next')
            before = a.view()
            exam = send('play',signal='test',text=t)
            self.assertFalse(exam['pending'])
            self.assertEqual(before['paid'],exam['paid'])
            self.assertEqual(before['footprint'],exam['footprint'])
            self.assertEqual(Archive(f,54,Dummy()).view(),a.view())

    def test_fixed_queue_identical_ledger(self):
        rows = []
        for mode in ('semantic','queue'):
            t = courses(24505)[0][0]
            s = Student(mode)
            s.begin(encode(t.text))
            rows.append([game(s,t,110+j) for j in range(3)])
        self.assertEqual(*rows)


if __name__=='__main__':
    unittest.main()
