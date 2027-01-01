"""Deterministic checks of paid prefixes, stratification, inference and score differences."""
import unittest

import numpy as np

from analysis import soundings45_stream as study
from analysis import soundings45_fusion_score as fusion
from analysis.soundings45_matched import decompose, movement
from mqr.studies.soundings45_fusion import Fusion, language_prior, utilities
from mqr.studies.crossing42_student import gain, probability


class TestProbability(unittest.TestCase):
    def test_covariance_and_smoothing(self) -> None:
        rng = np.random.default_rng(45011)
        for classes in (6,18):
            for smooth in (0.,.003):
                for _ in range(20):
                    p = rng.dirichlet(np.ones(classes))
                    a = rng.uniform(.03,.97,classes)
                    q = p*a/(p@a)
                    diff = movement(p,a,smooth)
                    self.assertAlmostEqual(float(diff.sum()),0.,places=13)
                    np.testing.assert_allclose(p+diff,(1.-smooth)*q+smooth/classes,atol=1.e-13)

    def test_one_reply_marginals_and_induced_dependence(self) -> None:
        student = Fusion('both')
        student.begin('blue','area',np.array([.25,-1.,-.75]))
        p = student.post.reshape(2,3,3)
        student.update(np.linspace(-.4,.4,9),1)
        new = student.post.reshape(2,3,3)
        np.testing.assert_allclose(new.sum(0),p.sum(0),rtol=0.,atol=1.e-14)
        self.assertGreater(np.abs(p-new).max(),.01)
        self.assertLessEqual(new.max(),.97*p.sum(0).max()+1.e-14)
        self.assertFalse(np.allclose(new,new.sum(0)[None]*new.sum((1,2))[:,None,None]))

    def test_joint_utilities_exclude_the_queried_pair(self) -> None:
        rng = np.random.default_rng(45116)
        x = rng.normal(size=(5,9))
        x[2] = 0.
        tie = rng.random(len(x))<.5
        p = np.tile(rng.dirichlet(np.ones(9)),2)/2
        def bit(w,j):
            z = x[j]@(w[:9]-w[9:])
            return tie[j] if abs(z)<=1.e-12 else z>0
        out = []
        for i in range(5):
            changed = 0.
            for answer in (-1,1):
                mass = p*probability(answer*x[i])
                post = mass/mass.sum()
                for j in range(5):
                    if i == j:
                        continue
                    a = 1 if bit(post,j) else -1
                    b = 1 if bit(p,j) else -1
                    changed += mass @ (probability(a*x[j])-probability(b*x[j]))/4
            out.append(changed)
        np.testing.assert_allclose(utilities(x,p,tie),out+.02*gain(x,p),rtol=0.,atol=1.e-13)

    def test_hard_zero_never_recovers(self) -> None:
        s = Fusion('hard')
        s.begin('red','area',np.array([5.,1.,-10.]))
        for _ in range(4):
            s.update(np.array([-.4,.4,.4]*3),1)
        np.testing.assert_array_equal(s.post.reshape(2,3,3)[:,:,1:],0.)

    def test_protected_blocks_and_two_prior_routes(self) -> None:
        rng = np.random.default_rng(45081)
        logits = np.array([.12,-.15,-.4])
        for mode in ('hard','reset','alias','both'):
            s = Fusion(mode)
            history = []
            for i in range(13):
                s.begin('red','scope',logits)
                if i:
                    post = history[-1]
                    expected = language_prior(logits,mode=='hard')
                    if mode=='both':
                        expected = .05*expected+.95*post.sum((0,1))
                    time = np.full(3,1/3)
                    if mode!='reset':
                        time = .05*time+.95*post.sum((0,2))
                    prior = s.post.reshape(2,3,3).sum(0)
                    np.testing.assert_allclose(prior,np.outer(time,expected),rtol=0.,atol=1.e-13)
                for k in range(3):
                    s.update(rng.normal(size=9),k%2)
                history.append(s.post.reshape(2,3,3))
                s.seal()
                for j,old in enumerate(history):
                    np.testing.assert_allclose(s.recall(j),(old[0]-old[1]).ravel(),rtol=0.,atol=1.e-13)
            self.assertEqual(s.memory(),3*6*23*8)


class TestMetrics(unittest.TestCase):
    def test_revisit_is_not_a_new_combination(self) -> None:
        groups = study.masks()
        self.assertEqual(groups['novel'].sum(),54)
        self.assertEqual(groups['change'].sum(),108)
        self.assertEqual(groups['recovery'].sum(),108)
        self.assertFalse((groups['recovery'] & groups['novel']).any())

    def test_first_and_sustained_failure(self) -> None:
        users = np.ones((1,18),np.int64)
        boards = np.ones((1,120))
        # Exactly on the boundary, then a relapse, then recovers only in late lessons.
        hits = np.zeros((18,9,5,120),np.uint16)
        hits[:,:,1] = 288
        hits[:,:,2] = 287
        hits[:,6:,3:] = 288
        paid = np.full((18,9),4,np.int64)
        samples = fusion.bootstrap(dict(hits=hits,paid=paid),users,boards)
        self.assertEqual(samples['late'][0,1],54)
        self.assertEqual(samples['late'][0,2],3*54)
        self.assertEqual(samples['all'][0,2],(5*6+3*3)*18)
        self.assertEqual(samples['all'][0,4],54)

    def test_matched_effects_are_additive(self) -> None:
        rng = np.random.default_rng(45186)
        values = rng.integers(1,100,(4,6,7))
        values[1,:,0] = values[0,:,0]
        values[3,:,0] = values[2,:,0]
        effects = decompose(*values)
        np.testing.assert_array_equal(effects['evidence']+effects['trajectory'],
                                      2*(values[0]-values[3]))
        np.testing.assert_array_equal(effects['evidence'][:,0],0)


if __name__=='__main__':
    unittest.main()
