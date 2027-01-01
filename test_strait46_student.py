"""Deterministic checks for evidence routing without models or stored games."""
import unittest

import numpy as np

from mqr.studies.strait46_student import MIX, Student, infer
from mqr.studies.soundings45_fusion import Fusion, probability


class TestMovingNames(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(46100)
        self.time = self.rng.dirichlet(np.ones(3),3)
        self.scope = self.rng.dirichlet(np.ones(3))
        self.cards = list(self.rng.normal(size=(4,9)))

    def test_zero_or_one_reply_cannot_change_time_or_source(self):
        for n in (0,1):
            for power in (True,False):
                p,w = infer(self.time,self.scope,MIX,self.cards[:n],power)
                unsign = p[:9]+p[9:]
                np.testing.assert_allclose(unsign.reshape(3,3),np.outer(MIX@self.time,self.scope),atol=1.e-14)
                np.testing.assert_allclose(w,MIX,rtol=0.,atol=1.e-14)
                if n:
                    self.assertGreater(np.linalg.norm(p[:9]-p[9:]),.05)

    def test_route_evidence_within_each_branch_used_once(self):
        for square in (True,False):
            for n in range(1,5):
                p,w = infer(self.time,self.scope,MIX,self.cards[:n],square)
                branches = .5*np.tile(np.einsum('it,s->its',self.time,self.scope).reshape(3,9),(1,2))
                ratios = np.ones(3)
                for signed in self.cards[:n]:
                    weighted = branches*probability(signed)
                    z = weighted.sum(axis=1)
                    branches = weighted/z[:,None]
                    ratios *= z
                r = MIX*ratios**(1+int(square))
                r /= r.sum()
                np.testing.assert_allclose(w,r,rtol=0.,atol=1.e-14)
                np.testing.assert_allclose(p,r@branches,rtol=0.,atol=1.e-14)

    def test_no_power_is_single_bayes(self):
        p,w = infer(self.time,self.scope,MIX,self.cards,False)
        expected = np.tile(np.outer(MIX@self.time,self.scope).ravel(),2)
        for z in self.cards:
            expected *= probability(z)
        np.testing.assert_allclose(p,expected/expected.sum(),atol=1.e-14)
        _,r = infer(self.time,self.scope,MIX,self.cards,True)
        np.testing.assert_allclose(r,(w*w/MIX)/(w*w/MIX).sum(),atol=1.e-14)

    def test_two_agreeing_answers_can_favor_older_record(self):
        x = np.ones(9)
        y = np.repeat([-1.,1.,-1.],3)
        _,plain = infer(np.eye(3),self.scope,MIX,[x,y],False)
        _,strong = infer(np.eye(3),self.scope,MIX,[x,y],True)
        self.assertEqual(int(strong.argmax()),1)
        self.assertGreater(strong[1],plain[1])
        _,mistake = infer(np.eye(3),self.scope,MIX,[x,-y],True)
        self.assertGreater(mistake[0],mistake[1])

    def test_inactive_and_sealed_route(self):
        learner = Student()
        snapshot = learner.confidence()
        snapshot[:] = 0.
        np.testing.assert_array_equal(learner.confidence(),MIX)
        learner.begin('a','b',np.zeros(3))
        learner.update(self.cards[0],0)
        active = learner.confidence()
        learner.seal()
        np.testing.assert_array_equal(active,learner.confidence())
        self.assertIsNone(learner.active)
        self.assertFalse(hasattr(learner,'zone'))
        self.assertEqual(learner.memory(),1104+24)

    def test_fixed_and_reset_match_e45_at_identical_paid_prefixes(self):
        for mode,ref in (('fixed','both'),('reset','reset')):
            model,base = Student(mode),Fusion(ref)
            for i in range(13):
                s = self.rng.normal(size=3)
                for m in (model,base):
                    m.begin(str(i%3),str(i%4),s)
                for v in self.rng.normal(size=(2+i%3,9)):
                    np.testing.assert_allclose(model.post,base.post,rtol=0.,atol=2.e-14)
                    for m in (model,base):
                        m.update(v,i%2)
                for m in (model,base):
                    m.seal()
                np.testing.assert_allclose(model.read(i),base.read(i),rtol=0.,atol=1.e-12)

    def test_more_than_four_blocks_direct_retrieval_and_interference(self):
        ring,table = Student(),Student(direct=True)
        frozen = []
        for i in range(27):
            scores = self.rng.normal(size=3)
            for m in (ring,table):
                m.begin(str(i%3),str(i%5),scores)
            for j in range(4):
                menu = self.rng.normal(size=(16,9))
                points = self.rng.choice(100,16,replace=False).tolist()
                a,b = [m.choose(menu,points) for m in (ring,table)]
                self.assertEqual(a[:3],b[:3])
                if not a[2]:
                    break
                left,right = a[0]
                for m in (ring,table):
                    m.update(menu[right]-menu[left],j%2)
            frozen.append(ring.p.copy())
            for m in (ring,table):
                m.seal()
                for k,old in enumerate(frozen):
                    np.testing.assert_allclose(m.recall(k),old,rtol=0.,atol=1.e-12)
            self.assertEqual(ring.memory(),table.memory())
            np.testing.assert_allclose(ring.confidence(),table.confidence(),rtol=0.,atol=1.e-13)
        self.assertEqual(ring.memory(),5*1104+24)

    def test_paid_minimum_and_maximum_are_actual_replies(self):
        model = Student('fixed')
        model.begin('a','b',np.zeros(3))
        x = np.zeros((16,9))
        pts = list(range(16))
        for k in range(8):
            _,_,buy,_ = model.choose(x,pts)
            self.assertEqual(buy,k<6)
            if buy and k>=2:
                model.update(np.zeros(9),0)
        model.seal()
        for k in range(2):
            model.begin('a','new',np.array([50.,0.,0.]))
            model.update(np.ones(9),1)
            model.update(np.repeat([1.,-1.,-1.],3),1)
            model.seal()
        model.begin('a','new',np.array([50.,0.,0.]))
        self.assertTrue(model.choose(x,pts)[2])
        model.update(np.ones(9),1)
        self.assertGreater(model.post.max(),.80)
        self.assertTrue(model.choose(x,pts)[2])

    def test_unseen_words_reset_only_scope(self):
        m = Student()
        m.begin('a','old',np.array([0.,3.,-2.]))
        m.update(np.ones(9),0)
        m.update(np.repeat([1.,-1.,-1.],3),0)
        m.seal()
        m.begin('a','new',np.zeros(3))
        np.testing.assert_allclose(m.post.reshape(2,3,3).sum((0,1)),np.ones(3)/3,atol=1.e-14)
        self.assertGreater(m.post.reshape(2,3,3).sum((0,2))[0],.5)

    def test_wrong_retrieval_has_same_storage_but_rotated_clock(self):
        m = Student('shuffle')
        m.begin('id','old',np.zeros(3))
        m.update(np.ones(9),1)
        m.update(np.repeat([1.,-1.,-1.],3),1)
        m.seal()
        self.assertGreater(m.read(0)[9],.8)
        self.assertEqual(int(m.options('id')[0].argmax()),1)


if __name__=='__main__':
    unittest.main()
