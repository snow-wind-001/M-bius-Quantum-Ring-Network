"""Offline E40A stopping and E40B temporal change checks."""
from __future__ import annotations

import unittest

import numpy as np

from experiments import inlet40_change as live
from analysis.inlet40_fit import fit
from mqr.studies.inlet40_change import Change, D, PRIOR, PRICE, RIDGE, unit, views
from mqr.studies.inlet40_features import describe
from mqr.studies.inlet40_student import Learner


class StoppingTest(unittest.TestCase):
    def test_hypothetical_flip_uses_only_prefix(self):
        s = Learner()
        s.begin(('lesson',))
        rng = np.random.default_rng(56)
        s.update(rng.normal(size=6),0)
        s.update(rng.normal(size=6),1)
        x = rng.normal(size=(16,6))
        prior = s.p.copy()
        v,d,prediction = describe(s,x,[0,1],.025)
        from mqr.studies.estuary38_student import HYP, likelihood
        y = (x[1]-x[0])
        p = s.p@s.cond
        flip = step = 0.
        for sign in (-1.,1.):
            prob = likelihood(sign*np.r_[y[:2],2*y[2:]@s.maps[s.key]])
            q = p*prob
            mu = (q/q.sum())@HYP
            flip += q.sum()*np.mean((d@mu>1.e-12)!=prediction)
            step += q.sum()*np.linalg.norm(mu-s.mean())
        np.testing.assert_allclose(v[9:11],[flip,step],atol=1.e-12,rtol=0.)
        np.testing.assert_array_equal(prior,s.p)

    def test_cap_keeps_action_and_resets(self):
        bank,keep = Learner('cap'),Learner('keep')
        rng = np.random.default_rng(153)
        for s in (bank,keep):
            s.begin(('course',))
        for _ in range(5):
            delta = .04*rng.normal(size=6)
            for s in (bank,keep):
                s.update(delta,1)
        data = rng.normal(size=(16,6))
        a,b = [s.choose(data,list(range(16))) for s in (bank,keep)]
        self.assertTrue(b[2] and not a[2])
        self.assertEqual(a[:2],b[:2])
        with self.assertRaises((AssertionError,ValueError)):
            bank.update(delta,0)
        bank.seal()
        bank.begin(('next',))
        self.assertIsNone(bank.stopped_at)
        self.assertEqual(bank.opportunities,0)

    def test_fit_excludes_constant_columns(self):
        x = np.column_stack((np.arange(10),np.ones(10)))
        w,b = fit(x,2*x[:,0]+3.)
        self.assertAlmostEqual(w[0],2/1.03)
        self.assertEqual(w[1],0.)
        self.assertAlmostEqual(b+4.5*w[0],12.)


class ChangeTest(unittest.TestCase):
    def test_metric_and_rotations_match_table(self):
        rng = np.random.default_rng(300)
        rotating,direct = Change(),Change(direct=True)
        h = RIDGE*np.eye(D)
        b = RIDGE*PRIOR.copy()
        for i in range(9):
            for s in rotating,direct:
                s.begin((i,))
            for _ in range(4):
                x = rng.normal(size=D)
                label = int(rng.integers(2))
                z = unit(x)
                h += np.outer(z,z)
                b += (2*label-1)*z
                for s in rotating,direct:
                    s.update(x,label)
                    self.assertTrue(all(row@s.w>=floor-1.e-9 for row,floor in s.rows))
                np.testing.assert_allclose(rotating.r.T@rotating.r,h,atol=1.e-12,rtol=0.)
                np.testing.assert_allclose(rotating.b,b,atol=1.e-12,rtol=0.)
                np.testing.assert_allclose(rotating.w,direct.w,atol=1.e-10,rtol=0.)
            for s in rotating,direct:
                s.seal()
            for j in range(i+1):
                np.testing.assert_allclose(rotating.recall((j,)),direct.recall((j,)),atol=1.e-10)
        self.assertEqual(len(rotating.blocks),2)

    def test_no_knowledge_from_unpaid_action(self):
        s = Change()
        s.begin(('old',))
        s.seal()
        s.begin(('new',))
        x = np.random.default_rng(43).normal(size=(16,D))
        s.r = 3.*np.eye(D)
        initial = s.w.copy()
        pair,_,buy,gain = s.choose(x)
        self.assertEqual(pair,[0,1])
        self.assertFalse(buy)
        self.assertLess(gain,PRICE)
        np.testing.assert_array_equal(s.w,initial)
        self.assertEqual(len(s.cards),0)
        self.assertFalse(s.choose(x,('old',))[2])

    def test_exact_history_and_views(self):
        rng = np.random.default_rng(87)
        x = rng.normal(size=(3,100,D))
        pts = list(range(16))
        for t,j in live.env.AXES:
            op = live.OPS[j,pts]/12.
            actual = views(x,(t,j),pts)
            expected = op@x[0] if t==0 else op@x[0]-op@x[t]
            np.testing.assert_allclose(actual,expected,atol=1.e-12,rtol=0.)

    def test_constraint_actually_blocks_reversal(self):
        s = Change()
        x = np.eye(D)[7]
        s.begin(('a',))
        s.update(x,1)
        s.seal()
        original = x@s.w
        s.begin(('b',))
        changes = [s.update(x,0) for _ in range(4)]
        self.assertGreater(changes[-1][2],0)
        self.assertAlmostEqual(x@s.w,.5*original)
        self.assertAlmostEqual(x@s.recall(('a',)),.75*original)


if __name__=='__main__':
    unittest.main()
