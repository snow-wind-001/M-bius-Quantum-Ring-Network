"""Offline, deterministic audit checks. No upstream dataset or pretrained weights required."""
from __future__ import annotations

from fractions import Fraction
from itertools import product
import unittest

from analysis.keel_theory import (clean_demo, false_alarm_probability, grid, verify_bayes,
                                  verify_grids)
from mqr.studies.keel_theory import Reserve, SignAudit, majority_error, plan


class TestHiddenChanges(unittest.TestCase):
    def test_exhaustive_masks(self):
        self.assertEqual(verify_grids(6),dict(max_period=6,masks=126,mask_width_pairs=642,
                                              tight_grid_checks=532))

    def test_every_phase_and_offset(self):
        for n in range(1,10):
            for p in range(1,n+1,2):
                for s in range(n):
                    expected = grid(n,p,s)*3
                    a = SignAudit(Reserve(n,p),s)
                    for i,v in enumerate(expected):
                        side,buy = a.offer(True)
                        self.assertEqual(side,1)
                        self.assertEqual(v,int(buy))
                        if buy:
                            a.settle(True)
                        self.assertLessEqual(a.paid,a.reserve.cap(i+1))
                        if i>=n-1:
                            self.assertEqual(sum(expected[i+1-n:i+1]),p)

    def test_no_observation_no_difference(self):
        a = SignAudit(Reserve(4,1),0)
        for _ in range(3):
            self.assertEqual(a.offer(True),(1,False))
        for _ in range(100):
            self.assertEqual(a.offer(False),(1,False))
        self.assertEqual(a.opportunities,3)
        self.assertEqual(a.offer(True),(1,True))
        self.assertEqual(a.side,1)
        a.settle(False)
        self.assertEqual(a.offer(True),(-1,False))

    def test_sign_relative_to_current_action(self):
        a = SignAudit(Reserve(3,3),0)
        for correct,expected in [(False,1),(False,1),(True,-1),(True,-1),(False,1)]:
            side,buy = a.offer(True)
            self.assertTrue(buy)
            self.assertEqual(side,a.side)
            a.settle(correct)
            self.assertEqual(a.side,expected)

    def test_double_update_rejected(self):
        a = SignAudit(Reserve(1,1),0)
        a.offer(True)
        with self.assertRaises(ValueError):
            a.offer(False)
        with self.assertRaises(ValueError):
            a.settle(None)
        a.settle(True)
        with self.assertRaises(ValueError):
            a.settle(True)

    def test_false_alarm_exact_against_brute_force(self):
        error = Fraction(1,10)
        for n in range(1,9):
            for window in (1,3,5):
                mass = Fraction(0)
                for bits in product((0,1),repeat=n):
                    a = SignAudit(Reserve(window,window),0)
                    for mistake in bits:
                        _,buy = a.offer(True)
                        self.assertTrue(buy)
                        a.settle(not mistake)
                        if a.side<0:
                            mass += error**sum(bits)*(1-error)**(n-sum(bits))
                            break
                self.assertEqual(false_alarm_probability(n,window,error),mass)

    def test_bayes_ties(self):
        errors = verify_bayes(Fraction(1,20),8)
        self.assertAlmostEqual(errors[0],.5,places=15)
        self.assertEqual(errors[1::2],errors[2::2])
        self.assertAlmostEqual(errors[5],majority_error(5,.05),places=15)

    def test_budget_and_infeasibility(self):
        a = plan(128,20,.05,.05,.01)
        self.assertEqual(a,Reserve(20,5))
        self.assertEqual(a.cap(128),32)
        alpha,beta = a.bounds(128,.05)
        self.assertAlmostEqual(alpha,.0324275,places=14)
        self.assertAlmostEqual(beta,.001158125,places=14)
        self.assertIsNone(plan(128,2,.05,.05,.01))
        self.assertEqual(plan(16,8,0.,0.,0.),Reserve(8,1))

    def test_rare_tail_cannot_certify_zero_risk(self):
        # Direct floating-point powers underflow at 513 and coefficients at
        # 2049 exceed the largest float, even though both risks are positive.
        self.assertGreater(majority_error(513,.05),1.e-200)
        self.assertGreater(majority_error(2049,.05),0.)
        self.assertIsNone(plan(2049,2049,.05,0.,.01))
        p = Fraction(1,20)
        exact = sum((p**sum(x)*(1-p)**(7-sum(x)) for x in product((0,1),repeat=7)
                     if sum(x)>3),Fraction(0))
        self.assertGreaterEqual(Fraction(majority_error(7,p)),exact)

    def test_observer_attack(self):
        s = clean_demo(4)
        self.assertEqual(s['mean'],2.5)
        self.assertEqual(s['adaptive_burst_errors'],[3]*4)

    def test_invalid_config(self):
        for span,window in [(0,1),(4,2),(1,3)]:
            with self.assertRaises(ValueError):
                Reserve(span,window)
        with self.assertRaises(ValueError):
            plan(64,100,.01,.05,.05)
        with self.assertRaises(ValueError):
            majority_error(3,.51)
        with self.assertRaises(ValueError):
            SignAudit(Reserve(8,1),8)


if __name__=='__main__':
    unittest.main()
