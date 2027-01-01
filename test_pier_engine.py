"""E35 deterministic spatial residual, protection, purchase and paired evaluation tests."""
from __future__ import annotations

from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from analysis.pier_engine_dev import enriched
from experiments import pier_engine as sim
from experiments.pier_engine_score import draw, gates, passage
from mqr.studies.arc_engine import rank_receipt
from mqr.studies.harbor_engine import AVERAGE, features, prior
from mqr.studies.pier_engine import D, K, REG, Pupil, design, gradient, inputs


class PierEngineTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(355119)
        self.b,self.delay = sim.beginning(888301,0,None)
        self.points = sim.menu(self.b,sim.random.Random(11306),16)
        self.views = inputs(self.b,self.delay,self.points)

    def trained(self) -> Pupil:
        model = Pupil()
        for _ in range(6):
            x = self.rng.normal(size=(16,D))
            model.learn(x,rank_receipt(x[:,0]))
        return model

    def test_agreement_with_development_formula(self):
        x = enriched(self.b,self.delay)
        x[:,50:] *= .45
        self.assertEqual(self.views.shape,(2,16,D))
        np.testing.assert_allclose(self.views[0],x[self.points],atol=1.e-12)
        np.testing.assert_allclose(self.views[1],(AVERAGE@x)[self.points],atol=1.e-12)

    def test_legacy_embedding(self):
        old = features(self.b,self.delay)
        np.testing.assert_allclose(design(self.views,1,50),old[self.points],atol=1.e-12)
        np.testing.assert_allclose(design(self.views,2,50),(AVERAGE@old)[self.points],atol=1.e-12)

    def test_sign_of_difference(self):
        a = design(self.views,1,D+K)
        b = design(self.views,2,D+K)
        np.testing.assert_array_equal(a[:,D:],-b[:,D:])
        np.testing.assert_allclose(a[:,D:],2.*(a[:,:K]-b[:,:K]),atol=1.e-12)
        np.testing.assert_array_equal(design(np.stack([self.views]*3),1,D+K)[1],a)

    def test_gradient_hessian(self):
        x = self.rng.normal(size=(40,8))
        y = self.rng.choice([-1.,1.],40)
        center = prior(8)
        w = self.rng.normal(size=8)*.1
        a = self.rng.normal(size=8)
        h0 = REG*np.eye(8)
        f = lambda v: .5*REG*np.sum((v-center)**2)+np.logaddexp(0,-4*(x@v)*y).sum()/1920
        g,h = gradient(w,center,h0,x,y)
        step = 1.e-6
        diff = (f(w+step*a)-f(w-step*a))/(2*step)
        self.assertAlmostEqual(g@a,diff,places=9)
        left = gradient(w-step*a,center,h0,x,y)[0]
        right = gradient(w+step*a,center,h0,x,y)[0]
        np.testing.assert_allclose(h@a,(right-left)/(2*step),atol=1.e-10,rtol=0.)
        self.assertGreaterEqual(np.linalg.eigvalsh(h).min(),REG-1.e-12)

    def test_no_hidden_replay_on_switch(self):
        m = self.trained()
        w = m.w.copy()
        f,y = m.pairs()
        _,h = gradient(w,m.center,m.base,f,y)
        m.transition()
        self.assertEqual(m.cards,[])
        np.testing.assert_allclose(m.base[:D,:D],h,atol=1.e-12)
        np.testing.assert_array_equal(m.w[:D],w)
        np.testing.assert_array_equal(m.w[D:],np.zeros(K))

    def test_exact_half_displacement_constraints(self):
        m = self.trained()
        m.transition()
        self.assertEqual(m.fixed.shape,(3,D+K))
        for j in range(3):
            v = self.rng.normal(size=(2,16,D))
            m.learn(m.rows(v,2),rank_receipt(-v[1,:,0]))
            new = m.weights()
            recall = m.weights(True)
            np.testing.assert_allclose(recall-m.old,.5*(new[:D]-m.old),atol=1.e-12)
            np.testing.assert_allclose(m.fixed[:,:D]@(recall-m.old),np.zeros(3),atol=1.e-11)
        self.assertGreater(np.linalg.norm(m.weights(True)-m.old),.001)
        self.assertGreater(np.linalg.norm(m.w[D:]),.001)

    def test_private_new_head(self):
        m = self.trained()
        m.transition()
        base = m.weights(True)
        m.w[D:] += 3.
        np.testing.assert_array_equal(base,m.weights(True))
        self.assertEqual(m.rows(self.views,1,True).shape,(16,D))

    def test_cold_start_identity_and_isolation(self):
        src = self.trained()
        m = sim.start('cold',common=src)
        np.testing.assert_array_equal(m.w,prior(D+K))
        np.testing.assert_array_equal(m.base,REG*np.eye(D+K))
        m.learn(m.rows(self.views,2),rank_receipt(self.points))
        np.testing.assert_array_equal(m.weights(True),src.w)
        self.assertEqual(len(m.fixed),0)
        self.assertEqual(len(src.cards),6)

    def test_copy_and_transfer_differ_only_in_precision(self):
        src = self.trained()
        a,b = (sim.start(k,common=src) for k in ('copy','main'))
        np.testing.assert_array_equal(a.w,b.w)
        np.testing.assert_array_equal(a.fixed,b.fixed)
        self.assertGreater(np.linalg.norm(b.base-a.base),.1)

    def test_no_history_ablation(self):
        m = Pupil('muted')
        z = m.rows(self.views,1)
        self.assertEqual(np.linalg.norm(z[:,38:50]),0.)
        np.testing.assert_array_equal(z[:,:38],self.views[0,:,:38])
        np.testing.assert_array_equal(z[:,50:],self.views[0,:,50:])

    def test_zero_information_card(self):
        m = self.trained()
        old = deepcopy(m)
        step = m.learn(self.views[0],[0]*16)
        np.testing.assert_array_equal(m.w,old.w)
        self.assertEqual(step,0.)
        self.assertEqual(m.updates,old.updates)
        self.assertEqual(len(m.cards),len(old.cards)+1)

    def test_paid_mask(self):
        for mode in sim.LIVE:
            v = np.array([[sim.old.paid(j,k,mode) for k in range(8)] for j in range(22)])
            self.assertEqual(v[:7].sum(),24)
            self.assertEqual(v[14:].sum(),24 if mode=='full' else 12)
            self.assertFalse(v[[6,20,21]].any())
            if mode!='full':
                self.assertFalse(v[14:,:4].any())

    def test_teacher_after_move(self):
        m = self.trained()
        m.transition()
        times = []
        def fake(engine,original,points,task):
            self.assertEqual(original.move_history,self.b.move_history[:-1])
            self.assertIn(self.b.move_history[-1],points[:2])
            self.assertEqual(task,2)
            times.append(len(original.move_history))
            return rank_receipt(points)
        with patch.object(sim,'beginning',return_value=(self.b,self.delay)), \
             patch.object(sim.old.teacher,'receipt',fake):
            g = sim.game(36501,14,'main',m,None,None)
        self.assertEqual(times,[24,40])
        self.assertEqual(g['history'][-2:],[100,100])
        self.assertEqual(len(m.cards),2)

    def test_audit_never_updates(self):
        m = self.trained()
        m.transition()
        prev = m.w.copy()
        with patch.object(sim.old.teacher,'receipt',return_value=list(range(16))) as spy:
            g = sim.game(36501,21,'main',m,None,None)
        self.assertEqual(spy.call_count,8)
        self.assertTrue(all(e['step']==0. and not e['buy'] for e in g['events']))
        self.assertEqual(len(m.cards),0)
        np.testing.assert_array_equal(m.w,prev)

    def test_resampling_and_budget(self):
        orders = np.array([[1,2],[2,1]]*8)
        students,loose,panels = draw(orders)
        np.testing.assert_allclose(students[:,::2].sum(1),.5)
        np.testing.assert_allclose(loose.sum(1),1.)
        np.testing.assert_array_equal(panels.sum(1),sim.N)
        first,held = passage(np.array([[.8,.7,.8],[.1,.2,.3],[.9,.8,.8],[.5,.9,.7]]))
        np.testing.assert_array_equal(first,[0,25,0,1])
        np.testing.assert_array_equal(held,[2,25,0,25])

    def test_predeclared_gates(self):
        d = {k:{s:[.1,.01,.2] for s in ('early','joint','agreement','end','gain')}
             for k in ('legacy','plain','cold','matched','full','main')}
        self.assertTrue(all(gates(d,d).values()))
        d['legacy']['agreement'][1] = -.01
        self.assertFalse(gates(d,d)['package'])
        self.assertTrue(gates(d,d)['residual'])
        d['plain']['joint'][1] = 0.
        self.assertFalse(gates(d,d)['residual'])


if __name__=='__main__':
    unittest.main()
