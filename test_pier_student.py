"""Offline tests of protected question selection and a cold explanation."""
import unittest

import numpy as np

from mqr.studies.loom_filter import unit
from mqr.studies.pier_student import Pier, Policy, acquisition, balanced
from mqr.studies.quay_late import Late
from mqr.studies.quay_memory import text_key


class PierTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(35020)
        self.x = np.stack([unit(row) for row in self.rng.normal(size=(28,12))])
        self.addr = {k:text_key(np.eye(6)[k[0]],np.eye(6)[k[1]]) for k in [(0,1),(2,3)]}
        self.p = Pier(np.arange(6),self.addr)
        self.p.listen((0,1))

    def test_mixture_information(self):
        for i in range(10):
            b = self.p.belief
            a,m,g = acquisition(b,self.x)
            np.testing.assert_allclose(m,b.value(self.x),atol=1.e-13)
            saved = b.pi.copy()
            b.pi[:] = np.arange(9)==0
            np.testing.assert_allclose(a,b.value(self.x),atol=1.e-13)
            b.pi[:] = saved
            self.assertTrue(np.all((g>=0)&(g<=1)))
            self.p.propose(self.x[i],force=True)
            chosen = self.p.select(self.x,i)
            self.assertGreaterEqual(a[chosen],.88*a.max()-1.e-12)
            self.p.settle(bool(i%3))

    def test_no_answer_has_no_effect(self):
        p = self.p
        before = (p.belief.pi.copy(),p.belief.m.copy(),p.belief.cov.copy())
        p.propose(self.x[0])
        p.select(self.x,0)
        self.assertEqual(p.settle(None),0)
        self.assertEqual(p.paid,0)
        for x,y in zip(before,(p.belief.pi,p.belief.m,p.belief.cov)):
            np.testing.assert_array_equal(x,y)
        p.seal()
        self.assertEqual(len(p.memory.keys),0)
        self.assertFalse(p.axes)
        np.testing.assert_array_equal(p.prior,np.full(4,.25))

    def test_compatibility(self):
        for name in ('aim','cold'):
            s = Pier(np.arange(6),self.addr,name)
            r = Late(np.arange(6),self.addr,name)
            for k in self.addr:
                for t in (s,r):
                    t.listen(k)
                for i in range(19):
                    self.assertEqual(s.propose(self.x[i],force=True),r.propose(self.x[i],force=True))
                    self.assertEqual(s.select(self.x,i),r.select(self.x,i))
                    self.assertEqual(s.settle(i%3==1),r.settle(i%3==1))
                    np.testing.assert_array_equal(s.w,r.w)
                for t in (s,r):
                    t.seal()
                np.testing.assert_array_equal(s.memory.rows,r.memory.rows)

    def test_quantized_snapshot(self):
        p = self.p
        p.propose(self.x[0])
        p.settle(True)
        w = p.w.copy()
        p.seal()
        p.listen((2,3))
        for i in range(7):
            p.propose(self.x[i],force=True)
            p.settle(i%3==0)
        p.seal()
        self.assertFalse(p.listen((0,1)))
        np.testing.assert_array_equal(w,p.w)
        self.assertFalse(p.propose(self.x[7])[1])
        with self.assertRaises(ValueError):
            p.settle(False)
        p.settle(None)
        self.assertEqual(p.memory.nbytes,18)

    def test_balance_guard(self):
        self.assertAlmostEqual(np.linalg.norm(balanced(self.x[0])[:6]),2**-.5)
        np.testing.assert_array_equal(balanced(np.zeros(12)),0.)
        with self.assertRaises(ValueError):
            Pier(np.arange(6),{},config=Policy(floor=1.01))


if __name__=='__main__':
    unittest.main()
