"""Exact moment matching, feasible-direction guarantees, and their counterexamples."""
import unittest
import numpy as np

from mqr.studies.pier_fold import Fold, correct, sigma
from mqr.studies.loom_filter import unit
from mqr.studies.quay_student import Belief


class ReflectionTests(unittest.TestCase):
    def test_sigma(self):
        b = Belief([(np.eye(6)[i],.92) for i in (0,1)],'packed')
        rng = np.random.default_rng(53489)
        for i in range(22):
            b.learn(b.predict(unit(rng.normal(size=12))),i%3==0)
        points,weights = sigma(b)
        self.assertEqual(points.shape,(216,12))
        for j,v in enumerate(points.reshape(9,24,12)):
            np.testing.assert_allclose(v.mean(0),b.m[j],atol=1.e-13)
            np.testing.assert_allclose(np.cov(v.T,bias=True),b.cov[j],atol=1.e-13)
        np.testing.assert_allclose(weights@points,b.pi@b.m,atol=1.e-13)

    def test_feasible_truth(self):
        rng = np.random.default_rng(531)
        for _ in range(35):
            y = unit(rng.normal(size=12))
            x = np.stack([unit(rng.normal(size=12)) for _ in range(32)])
            x *= np.sign(x@y)[:,None]
            cloud = rng.normal(size=(216,12))
            for flag in (True,False):
                fixed,_,_,_ = correct(cloud,np.ones(216)/216,x,flag)
                if flag:
                    np.testing.assert_allclose((fixed**2).sum(1),(cloud**2).sum(1),atol=1.e-12)
                self.assertTrue((((fixed-y)**2).sum(1)<=((cloud-y)**2).sum(1)+1.e-12).all())

    def test_norm_can_offset_gain(self):
        y = np.array([.1,np.sqrt(.99)])
        x = np.array([[1.,0.]])
        points = np.stack([y-x[0],y+x[0]])
        fixed,a,b,n = correct(points,np.array([.5,.5]),x,True)
        self.assertEqual((a,b,n),(.5,0.,1))
        self.assertGreater(y@fixed.mean(0),y@points.mean(0))
        self.assertLess(y@unit(fixed.mean(0)),y@unit(points.mean(0)))
        q = np.array([-.8,.6])
        self.assertGreater(y@q,0.)
        self.assertLess(fixed.mean(0)@q,0.)

    def test_noisy_evidence(self):
        v = np.array([[1.,0.]])
        fixed,*_ = correct(v,np.ones(1),-v,True)
        np.testing.assert_array_equal(fixed,-v)
        same,_,remaining,count = correct(v,np.ones(1),np.concatenate([v,-v]),True)
        self.assertEqual((remaining,count),(1.,4))
        np.testing.assert_array_equal(same,v)

    def test_halfspace_lifetime(self):
        s = Fold(np.arange(6),{(0,1):np.ones(36),(2,3):np.ones(36)},'fold')
        rng = np.random.default_rng(154)
        s.listen((0,1))
        x = rng.normal(size=(28,12))
        s.propose(x[0])
        j = s.select(x,1)
        s.settle(False)
        np.testing.assert_allclose(s.known[0],-unit(x[j]))
        v = s.w.copy()
        s.propose(x[1])
        s.settle(None)
        self.assertEqual(len(s.log),1)
        self.assertFalse(s.known[1:].any())
        s.seal()
        self.assertFalse(s.known.any())
        s.listen((2,3))
        s.propose(x[2])
        s.settle(True)
        s.seal()
        np.testing.assert_array_equal(v,s.memory.decoded()[0])


if __name__=='__main__':
    unittest.main()
