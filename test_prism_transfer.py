"""Offline unit checks for the five-branch evidence controller."""
from __future__ import annotations

import unittest

import numpy as np

from experiments.prism_trial import periods
from mqr.studies.loom_switch import Tracking
from mqr.studies.prism_model import Direction, Evidence
from mqr.studies.prism_threshold import Guarded


class Transfer(unittest.TestCase):
    def test_weighted_direct_equivalence(self):
        rng = np.random.default_rng(33001)
        a,b = Direction(),Direction(True)
        for _ in range(26):
            v = rng.normal(size=6)
            mass = rng.uniform()
            a.add(v,mass)
            b.add(-v,mass)
        np.testing.assert_allclose(a.root.gram(),b.root.gram(),atol=1.e-12)
        np.testing.assert_allclose(a.estimate(3)[0],b.estimate(3)[0],atol=1.e-12)
        self.assertAlmostEqual(np.trace(a.root.gram()),a.mass)
        with self.assertRaises(ValueError):
            a.add(v,2.)

    def test_opposites_cancel_and_budget_matches(self):
        s = Guarded([0,1])
        s.listen((0,1))
        self.assertEqual(s.weight,.5)
        self.assertFalse(s.active)
        self.assertTrue(np.array_equal(s.w,np.zeros(12)))
        m = np.stack([p.m for p in s.live])
        np.testing.assert_allclose(s.posterior@m,0.,atol=1.e-15)
        for p in s.live:
            self.assertAlmostEqual(p.m@p.m+(p.L**2).sum(),12.)

    def test_evidence_accounting(self):
        s = Guarded([1,2])
        p = np.array([.5]+[.125]*4)
        features = np.random.default_rng(33002).normal(size=(32,12))
        for x in features:
            c,ask,_ = s.propose((0,1),x)
            if not ask:
                old = s.w.copy()
                s.settle(None)
                np.testing.assert_array_equal(old,s.w)
                continue
            target = int(x[1]-x[8]>0.)
            p *= s.pending[-1] if target else 1.-s.pending[-1]
            s.settle(target==c)
            np.testing.assert_allclose(s.posterior,p/p.sum(),atol=1.e-13)
            self.assertAlmostEqual(s.loss[-1],-np.log(p.sum()),12)
            self.assertEqual(s.active,bool(p[1:].sum()>=10*p[0]))
        self.assertGreater(s.admissions,0)

    def test_unchanged_before_permission(self):
        rng = np.random.default_rng(33003)
        a,b = Guarded([0,0]),Tracking([0,0],'reset')
        for _ in range(32):
            x = rng.normal(size=12)
            self.assertEqual(a.propose((0,1),x)[:2],b.propose((0,1),x)[:2])
            if a.pending[2]:
                ok = bool(rng.integers(2))
                a.settle(ok)
                b.settle(ok)
            else:
                a.settle(None)
                b.settle(None)
            if a.active:
                break
            np.testing.assert_allclose(a.w,b.w,atol=1.e-12)

    def test_recall_has_no_update_or_repeated_contribution(self):
        x = np.ones(12)
        s = Guarded([0,1,0,1])
        for key in ((0,1),(2,3)):
            s.propose(key,x)
            s.settle(False)
        s.seal()
        a = s.axes[0,0].root.gram()
        w = s.saved[0,1].copy()
        self.assertFalse(s.propose((0,1),x)[1])
        with self.assertRaises(ValueError):
            s.settle(True)
        s.settle(None)
        np.testing.assert_array_equal(w,s.w)
        s.seal()
        np.testing.assert_array_equal(s.axes[0,0].root.gram(),a)
        self.assertEqual(s.paid,2)

    def test_omitted_receipt_does_not_enter_bank(self):
        s = Evidence([1,2])
        with self.assertRaises(ValueError):
            s.propose((0,1),np.full(12,np.nan))
        s.propose((0,1),np.ones(12))
        with self.assertRaises(ValueError):
            s.listen((1,0))
        s.decline()
        s.seal()
        self.assertFalse(s.axes or s.saved or s.paid)

    def test_hidden_regime_spacing(self):
        for seed in range(33201,33233):
            v = periods(seed,'break')
            changes = np.flatnonzero(np.diff(v.astype(int),prepend=0))
            self.assertEqual(len(changes),4)
            self.assertTrue(np.all(np.diff(changes)>=4))
            self.assertFalse(v[-3:].any())
            self.assertFalse(v[:7].any())


if __name__=='__main__':
    unittest.main()
