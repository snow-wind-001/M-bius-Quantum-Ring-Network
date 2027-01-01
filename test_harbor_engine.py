"""Offline invariants for E34. No live requests or experiment files are needed."""
from __future__ import annotations

from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from experiments import harbor_engine as sim
from experiments.harbor_engine_score import draw, passage
from mqr.studies.arc_engine import L, R, rank_receipt
from mqr.studies.harbor_engine import (
    AVERAGE, D, RIDGE, Field, features, operator, prior, proposal, select,
)
from mqr.studies.reef_engine import NEAR


class HarborTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(34169)
        self.b,self.d = sim.beginning(4420,0,None)
        self.x = features(self.b,self.d)
        self.w = prior(D)

    def trained(self):
        model = Field()
        for _ in range(12):
            x = self.rng.normal(size=(16,D))
            model.learn(x,rank_receipt(x@self.w))
        return model

    def test_geometry_and_boundaries(self):
        self.assertEqual(self.x.shape,(100,D))
        np.testing.assert_allclose(self.x@self.w,NEAR@self.b.board/4.,atol=1.e-12)
        np.testing.assert_allclose(AVERAGE.sum(1),np.ones(100),atol=1.e-12)
        np.testing.assert_allclose(operator(self.x,2)[0],self.x[[1,10]].mean(0))
        np.testing.assert_allclose(operator(self.x,2)[15],self.x[[5,14,16,25]].mean(0))

    def test_operator_intertwines_linear_score(self):
        w = self.rng.normal(size=D)
        np.testing.assert_allclose(operator(self.x,2)@w,AVERAGE@(self.x@w),atol=1.e-12)
        self.assertIs(self.x,operator(self.x,1))

    def test_history_spatial_separation(self):
        d = deepcopy(self.d)
        d.push(4)
        moved = features(self.b,d)
        np.testing.assert_array_equal(moved[:,:38],self.x[:,:38])
        self.assertGreater(np.linalg.norm(moved[:,38:]-self.x[:,38:]),1.e-5)

    def test_missing_information_in_point_card(self):
        x = np.zeros((100,1))
        y = x.copy()
        y[10,0] = 1.
        points = [0]+list(range(20,35))
        self.assertEqual(rank_receipt(x[points,0]),rank_receipt(y[points,0]))
        np.testing.assert_array_equal(operator(x,1)[[0,99]],operator(y,1)[[0,99]])
        self.assertNotEqual(operator(x,2)[0],operator(y,2)[0])

    def test_displaced_points_and_pair(self):
        source = np.arange(32)
        v = select(source,source)
        self.assertEqual(v,list(range(16)))
        v = select(source,source[::-1])
        self.assertEqual(v[:2],[0,1])
        self.assertEqual(len(set(v)),16)
        self.assertIn(31,v[2:9])
        self.assertEqual(v,select(source**3,source[::-1]**3))

    def test_tie_rule(self):
        x = np.zeros((16,D))
        self.assertEqual(proposal(x,self.w,[10,9]),(1,0.))
        self.assertEqual(proposal(x,self.w,[9,10]),(0,0.))

    def test_normal_equations(self):
        m = Field()
        x = self.rng.normal(size=(16,D))
        r = self.rng.integers(0,3,size=16)
        m.learn(x,rank_receipt(r))
        f = x[R]-x[L]
        y = np.sign(r[R]-r[L])
        mask = y!=0
        g = RIDGE*(m.w-self.w)+f[mask].T@(f[mask]@m.w-y[mask])/120
        np.testing.assert_allclose(g,np.zeros(D),atol=1.e-12)
        self.assertEqual(m.updates,1)

    def test_ties_are_uninformative(self):
        m = self.trained()
        prev = deepcopy(m)
        self.assertEqual(m.learn(self.x[:16],[0]*16),0.)
        for key in ('w','precision','rhs'):
            np.testing.assert_array_equal(vars(m)[key],vars(prev)[key])

    def test_transition_distinctions(self):
        original = self.trained()
        a,b,c = (deepcopy(original) for _ in range(3))
        a.transition('cold')
        b.transition('copy')
        c.transition('active')
        np.testing.assert_array_equal(a.w,self.w)
        np.testing.assert_array_equal(b.w,c.w)
        np.testing.assert_array_equal(a.precision,b.precision)
        np.testing.assert_array_equal(c.precision,original.precision)
        self.assertGreater(np.linalg.norm(b.precision-c.precision),.1)

    def test_exact_old_constraints_and_kkt(self):
        m = self.trained()
        m.transition('active')
        old = m.w.copy()
        self.assertEqual(m.fixed.shape,(3,D))
        for _ in range(4):
            x = self.rng.normal(size=(16,D))
            m.learn(x,rank_receipt(-x@self.w))
            np.testing.assert_allclose(m.fixed@(m.w-old),np.zeros(3),atol=1.e-11)
            g = m.precision@m.w-m.rhs
            v = np.linalg.lstsq(m.fixed.T,g,rcond=None)[0]
            np.testing.assert_allclose(m.fixed.T@v,g,atol=1.e-11)
        self.assertGreater(np.linalg.norm(m.w-old),.01)

    def test_budget_and_schedule(self):
        for mode in sim.ARMS:
            n = np.array([[sim.paid(j,k,mode) for k in range(8)] for j in range(23)])
            self.assertEqual(n[:14].sum(),48)
            self.assertEqual(n[14:].sum(),24 if mode=='full' else 12)
            self.assertFalse(n[[6,13,20,21,22]].any())
            if mode!='full':
                self.assertFalse(n[14:,:4].any())

    def test_commit_before_query_and_skip(self):
        m = self.trained()
        source = m.w.copy()
        m.transition('active')
        seen = []
        def receipt(engine,original,points,task):
            self.assertEqual(original.move_history,self.b.move_history[:-1])
            self.assertIn(self.b.move_history[-1],points[:2])
            self.assertEqual(task,2)
            seen.append(len(original.move_history))
            return rank_receipt(points)
        with patch.object(sim,'beginning',return_value=(self.b,self.d)), \
             patch.object(sim.teacher,'receipt',receipt):
            g = sim.game(35401,14,'active',m,None,source,None,None)
        self.assertEqual(seen,[24,40])
        self.assertEqual(g['history'][-2:],[100,100])
        self.assertEqual(sum(e['ranks'] is not None for e in g['events']),2)

    def test_audit_never_trains(self):
        m = self.trained()
        m.transition('active')
        prev = deepcopy(m)
        with patch.object(sim.teacher,'receipt',return_value=list(range(16))) as spy:
            g = sim.game(35401,21,'active',m,None,m.w,None,None)
        self.assertEqual(spy.call_count,8)
        self.assertTrue(all(not e['buy'] and not e['step'] for e in g['events']))
        np.testing.assert_array_equal(m.precision,prev.precision)
        np.testing.assert_array_equal(m.w,prev.w)

    def test_persistent_threshold_and_censoring(self):
        a,b = passage(np.array([[.8,.7,.8],[.1,.2,.3],[.9,.8,.8],[.5,.9,.7]]))
        np.testing.assert_array_equal(a,[0,25,0,1])
        np.testing.assert_array_equal(b,[2,25,0,25])

    def test_resampling_units(self):
        orders = np.array([sim.order(seed) for seed in sim.SEEDS])
        users,loose,panels = draw(orders)
        np.testing.assert_allclose(users[:,::2].sum(1),.5)
        np.testing.assert_allclose(loose.sum(1),1.)
        np.testing.assert_array_equal(panels.sum(1),sim.N)


if __name__=='__main__':
    unittest.main()
