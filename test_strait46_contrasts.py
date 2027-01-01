"""Small analytic and randomized fixtures for E46. No weights or teacher needed."""
from __future__ import annotations

import unittest

import numpy as np

from analysis import strait46_matched as matched
from analysis import strait46_shared_score as shared
from analysis import strait46_stream as stream
from analysis.strait46_guard_slack import step
from mqr.studies.strait46_probe import Probe, time_probabilities, variation
from mqr.studies.strait46_shared import SharedMap, key
from mqr.studies.strait46_student import MIX, Student, infer


class TestContrastiveQuery(unittest.TestCase):
    def test_two_sign_marginal_by_enumeration(self):
        rng = np.random.default_rng(46007)
        for y in (-1,1):
            first = y*rng.normal(size=9)
            candidates = rng.normal(size=(10,9))
            v = rng.dirichlet(np.full(3,.5))
            actual = time_probabilities(first,candidates,v)
            expected = np.empty((10,3))
            for j,row in enumerate(candidates):
                for t in range(3):
                    mass,total = 0.,0.
                    for s,p in enumerate(v):
                        k = t*3+s
                        for z in (-1,1):
                            prior = .5*p*(.5+z*.47*np.tanh(6*first[k]))
                            total += prior
                            mass += prior*(.5+z*.47*np.tanh(6*row[k]))
                    expected[j,t] = mass/total
            np.testing.assert_allclose(actual,expected,rtol=0.,atol=1.e-14)

    def test_questions_that_do_not_separate_clocks(self):
        score = variation(np.array([[.03,.03,.03],[.7,.7,.7],[.06,.94,.94],[.94,.06,.06]]))
        self.assertTrue(np.all(score[:2]<1.e-12))
        self.assertGreater(score[2],.40)
        self.assertAlmostEqual(score[2],score[3],places=14)

    def test_pricing_does_not_overwrite_belief_or_use_target(self):
        rng = np.random.default_rng(46008)
        a,b = Probe(),Student()
        x = rng.normal(size=(16,9))
        for m in (a,b):
            m.begin('x','same',np.zeros(3))
        self.assertEqual(a.choose(x,list(range(16))),b.choose(x,list(range(16))))
        for m in (a,b):
            m.update(x[1]-x[2],1)
        prev = a.post.copy()
        a.choose(x,list(range(16)))
        np.testing.assert_array_equal(prev,a.post)
        self.assertEqual(len(a.cards),1)
        b.choose(x,list(range(16)))
        for m in (a,b):
            m.update(x[6]-x[3],0)
        np.testing.assert_array_equal(a.post,b.post)
        self.assertEqual(a.choose(x,list(range(16))),b.choose(x,list(range(16))))

    def test_covariance_equivalence_at_every_prefix(self):
        rng = np.random.default_rng(46010)
        for n in range(5):
            for _ in range(8):
                q = rng.dirichlet(np.full(3,.4),3)
                scope = rng.dirichlet(np.ones(3))
                cards = list(rng.normal(size=(n,9)))
                p,r,shift = matched.marginal(q,scope,MIX,cards)
                for power,truth in enumerate((p,r)):
                    est,_ = infer(q,scope,MIX,cards,bool(power))
                    np.testing.assert_allclose(est.reshape(2,3,3).sum((0,2)),truth,atol=1.e-13,rtol=0.)
                self.assertAlmostEqual(float(shift.sum()),0.,places=13)
                if n<2:
                    self.assertLess(np.max(np.abs(shift)),1.e-12)
                _,_,flat = matched.marginal(np.tile(q[0],(3,1)),scope,MIX,cards)
                self.assertLess(np.max(np.abs(flat)),1.e-12)


class TestSharedPrediction(unittest.TestCase):
    def test_one_address_cannot_preserve_both_opposite_teachers(self):
        x = key(0,1,None)
        learner = SharedMap('preserve',step)
        t = np.eye(9)[1]
        learner.update(x,t)
        learner.seal(x,[t])
        cost = learner.update(x,-t)
        self.assertTrue(cost[4])
        self.assertGreaterEqual(learner.predict(x)[1],.75-1.e-9)
        self.assertGreater(cost[6],1.7)

    def test_preserve_does_not_freeze_compatible_component(self):
        x,y = key(0,0,1), key(0,0,2)
        learner = SharedMap('preserve',step)
        t = np.eye(9)[0]
        learner.update(x,t)
        learner.seal(x,[t])
        old = learner.predict(x)
        result = learner.update(y,-t+np.eye(9)[2])
        self.assertGreater(result[0],.5)
        self.assertGreater(result[2],0)
        self.assertGreater(learner.predict(y)[2],.1)
        self.assertGreaterEqual(learner.predict(x)[0],.75*old[0]-1.e-9)

    def test_full_teacher_map_and_canonical_direct_equivalence(self):
        rng = np.random.default_rng(1461)
        for mode in ('plain','replay','preserve'):
            ring,table = [SharedMap(mode,step,direct) for direct in (False,True)]
            for i in range(27):
                x = key(i%3,i%2,i+1)
                t = rng.normal(size=9)
                for m in (ring,table):
                    m.update(x,t)
                    m.seal(x,[t])
                np.testing.assert_array_equal(ring.theta,table.theta)
                np.testing.assert_array_equal(ring.rows(),table.rows())
                if mode=='plain':
                    np.testing.assert_allclose(ring.predict(x),t,rtol=0.,atol=1.e-12)
            self.assertEqual(len(ring.blocks),5)
            w = ring.predict(x).copy()
            ring.blocks.clear()
            np.testing.assert_array_equal(w,ring.predict(x))

    def test_raw_slots_do_not_include_padding_or_preclosure(self):
        paid = np.full((18,27),2,np.int64)
        hits = np.zeros((18,27,109,120),np.uint16)
        hits[:,:,:55] = 300
        hits[:,0,1] = 0
        hits[:,0,3] = 200
        hits[:,0,4] = 300
        new,old,index = shared.slots(hits,paid)
        self.assertTrue(np.all(new[:,0,:,0]==[300,0,300,300,300]))
        minimum = np.minimum.reduceat(old[:,0],index).reshape(18,21)
        self.assertTrue(np.all(minimum[:,0]==200))
        self.assertTrue(np.all(minimum[:,1:]==300))
        result = shared.aggregate(new,old,index,np.ones((1,18),int),np.ones((1,120)))
        self.assertEqual(result['drop'][0],18*100*120)
        self.assertEqual(result['max_loss'][0],18*100*120)


class TestCourseStatistics(unittest.TestCase):
    def test_curriculum_identity(self):
        m = stream.groups()
        self.assertEqual(np.flatnonzero(m['shock']).tolist(),[9,15])
        np.testing.assert_array_equal(m['following']|m['shock'],m['change'])
        self.assertTrue((sum(m[s].astype(int) for s in (
            'initial','stable','change','recovery','novel','wording'))==1).all())
        self.assertTrue((m['novel']==m['p8']).all())
        self.assertTrue((m['wording']==m['p9']).all())

    def test_threshold_recomputed_per_draw(self):
        hits = np.zeros((18,27,5,120),np.uint16)
        hits[:,:,1] = 288
        hits[:,:,3:] = 288
        hits[:,:,3:,0] = 287
        hits[:,:,3:,1] = 289
        users = np.ones((2,18),np.int64)
        boards = np.ones((2,120),float)
        boards[1,:2] = [2,0]
        observed = stream.bootstrap(dict(hits=hits,paid=np.full((18,27),3)),users,boards)
        fresh = observed['novel']
        self.assertEqual(fresh[:,0].tolist(),[162,162])
        self.assertEqual(fresh[:,1].tolist(),[54,54])
        self.assertEqual(fresh[:,2].tolist(),[162,270])
        self.assertEqual(fresh[:,4].tolist(),[54,0])

    def test_fixed_evidence_decomposition(self):
        rng = np.random.default_rng(46)
        aa,ba,ab,bb = rng.integers(0,1000,size=(4,5,7))
        ba[:,0],ab[:,0] = aa[:,0],bb[:,0]
        result = matched.effects(aa,ba,ab,bb)
        np.testing.assert_array_equal(result['rule']+result['path'],2*(aa-bb))
        self.assertTrue((result['rule'][:,0]==0).all())

    def test_benefit_conjunction(self):
        d = {'all':{'cost':[0,0,.25]},'stable':{'held':[0,-.05,.05]},
             'change':{'stable':[-.3,-.6,-.1]}}
        t = {'all':{'per_user':[-4,-6,-2]},
             'novel':{'stable':[-.3,-.6,-.01],'end':[.01,-.009,.03],'held':[0,-.05,.05]}}
        result = dict(change=d,transfer=t)
        self.assertTrue(all(stream.criteria(result,True).values()))
        self.assertFalse(all(stream.criteria(result,False).values()))
        t['novel']['end'][1] = -.01
        self.assertFalse(stream.criteria(result,True)['score'])
        d['change']['stable'][2] = 0.
        self.assertFalse(stream.criteria(result,True)['faster_shift'])


if __name__=='__main__':
    unittest.main()
