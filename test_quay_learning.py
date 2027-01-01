"""Deterministic E34 behavior and mathematical checks. No model weights or network."""
import copy
import unittest

import numpy as np

from mqr.studies.loom_filter import Posterior, unit
from mqr.studies.prism_model import Direction
from mqr.studies.prism_query import gain
from mqr.studies.quay_memory import Memory, pack, unpack, text_key
from mqr.studies.quay_student import Student, Belief


class QuayTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(340121)
        self.channel = np.arange(72)%6
        self.keys = [(i,i+36) for i in range(36)]
        self.address = {key:unit(self.rng.normal(size=36)) for key in self.keys}

    def test_marginals_and_coupling(self):
        s = Student(self.channel,self.address)
        self.assertTrue(s.listen(self.keys[0]))
        belief = s.belief
        np.testing.assert_allclose(belief.mass,np.sqrt(.5))
        self.assertAlmostEqual(belief.pi[(belief.signs!=0).all(1)].sum(),.5)
        np.testing.assert_allclose(belief.pi@belief.m,0.,atol=1.e-14)
        for _ in range(9):
            x = np.eye(12)[0]
            belief.learn(belief.predict(x),True)
        self.assertAlmostEqual(belief.mass[1],np.sqrt(.5))
        self.assertGreater(belief.mass[0],belief.mass[1])

    def test_joint_filter_matches_square_root(self):
        for mode in ('split','cold','coupled'):
            student = Student(self.channel,self.address,mode)
            student.listen(self.keys[0])
            f = student.belief
            refs = [Posterior(c) for c in f.cov]
            for ref,m in zip(refs,f.m):
                ref.m[:] = m
            for i in range(32):
                x = self.rng.normal(size=(28,12))
                np.testing.assert_allclose(f.value(x),gain(refs,f.pi,x),atol=1.e-10)
                q = unit(x[0])
                y = bool(i%2)
                f.learn(f.predict(q),y)
                for p in refs:
                    p.update(q,int(y))
                np.testing.assert_allclose(f.m,[p.m for p in refs],atol=1.e-11)
                np.testing.assert_allclose(f.cov,[p.L @ p.L.T for p in refs],atol=1.e-11)

    def test_direction_gram(self):
        axis = Direction()
        h = np.zeros((6,6))
        for _ in range(36):
            u,w = unit(self.rng.normal(size=6)),self.rng.uniform()
            axis.add(u,w)
            h += w*np.outer(u,u)
        np.testing.assert_allclose(axis.root.gram(),h,atol=1.e-13,rtol=0.)

    def test_bounded_growth(self):
        for mode in ('adaptive','packed','small','fixed','nearest'):
            mem = Memory(mode)
            for k in self.keys:
                old = mem.decoded()
                n = mem.nbytes
                p = mem.preview(unit(self.rng.normal(size=12)))
                self.assertEqual(mem.nbytes,n)
                mem.commit(k,p)
                self.assertLessEqual(mem.nbytes,360)
                if mode!='nearest':
                    np.testing.assert_array_equal(mem.decoded()[:-1],old)
                np.testing.assert_allclose(mem.read([k],self.address)[0],p.value,atol=1.e-12)
                with self.assertRaises(ValueError):
                    mem.commit(k,p)
            if mode=='packed':
                self.assertEqual(mem.nbytes,324)
            with self.assertRaises(ValueError):
                mem.preview(np.ones(12))

    def test_opposite_sign_reuses_a_row(self):
        mem = Memory('adaptive')
        v = unit(self.rng.normal(size=6))
        p = mem.preview(np.r_[v,-v])
        self.assertEqual(p.reuse,1)
        self.assertEqual(len(p.rows),1)
        self.assertEqual(p.codes.tolist(),[1,-1])
        mem.commit(self.keys[0],p)
        q = mem.preview(np.r_[-v,v])
        self.assertEqual(len(q.rows),0)
        np.testing.assert_array_equal(q.value,-p.value)

    def test_packed_error(self):
        for _ in range(100):
            w = unit(self.rng.normal(size=12))
            data = pack(w)
            self.assertEqual(data.nbytes,9)
            self.assertLessEqual(np.linalg.norm(unpack(data)-w),np.sqrt(12)/31.)

    def test_language_outer(self):
        x,y = self.rng.normal(size=(2,6))
        p,q = [np.exp(z)/np.exp(z).sum() for z in (x,y)]
        np.testing.assert_allclose(text_key(x,y),unit(np.kron(p,q)),atol=1.e-14)

    def test_no_label_leakage(self):
        s = Student(self.channel,self.address)
        s.listen(self.keys[0])
        x = self.rng.normal(size=12)
        self.assertEqual(s.propose(x),(0,True))
        s.design(self.rng.normal(size=(28,12)))
        t = copy.deepcopy(s)
        with self.assertRaises(ValueError):
            s.seal()
        s.settle(True)
        t.settle(False)
        np.testing.assert_allclose(s.w,-t.w,atol=1.e-12)
        self.assertEqual(s.paid,1)
        with self.assertRaises(ValueError):
            s.settle(False)

    def test_skip_and_revisit(self):
        s = Student(self.channel,self.address)
        for key in self.keys[:2]:
            s.listen(key)
            s.propose(self.rng.normal(size=12))
            s.settle(None)
            self.assertIsNone(s.stage)
            s.propose(self.rng.normal(size=12))
            s.settle(True)
            s.seal()
        self.assertFalse(s.listen(self.keys[0]))
        saved = s.w.copy()
        self.assertFalse(s.propose(self.rng.normal(size=12),force=True)[1])
        with self.assertRaises(ValueError):
            s.settle(True)
        s.settle(None)
        np.testing.assert_array_equal(saved,s.w)
        self.assertEqual(s.paid,2)
        self.assertEqual(len(s.memory.keys),2)


if __name__=='__main__':
    unittest.main()
