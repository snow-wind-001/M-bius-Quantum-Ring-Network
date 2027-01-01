"""Offline tests of E39 information valuation, causal maps and capacity selection."""
from __future__ import annotations

import unittest

import numpy as np

from analysis.sound39_score import counts6, expanded
from mqr.studies.estuary38_general import Adaptive, SCALE
from mqr.studies.estuary38_student import HYP, L, R, likelihood, features
from mqr.studies.keel_agent import Delay
from mqr.studies.sound39_life import Private, Registry, select
from mqr.studies.sound39_risk import SEPARATE, gains
from mqr.studies.sound39_stream import Sequential, winner
from mqr.studies.sound39_student import Pupil, SnapshotRing, menu_data, transform
from mqr.go import GoBoard


class TestSound(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(392031)
        self.pts = list(range(16))
        self.x = self.rng.uniform(-.9,.9,(16,6))

    def test_disjoint_bayes_risk(self) -> None:
        self.assertTrue((SEPARATE.sum(1)==91).all())
        p = self.rng.dirichlet(np.ones(len(HYP)))
        x = self.x[:,:3]*SCALE
        result = gains(x,p)
        r = likelihood(x[R]-x[L])
        for i in (0,1,43,105,119):
            a,b = L[i],R[i]
            holdout = np.array([a not in (u,v) and b not in (u,v) for u,v in zip(L,R)])
            np.testing.assert_array_equal(holdout,SEPARATE[i])
            def risk(q):
                prob = r[holdout]@q
                return np.minimum(prob,1.-prob).mean()
            change = risk(p)
            for answer in (r[i],1.-r[i]):
                joint = p*answer
                change -= joint.sum()*risk(joint/joint.sum())
            self.assertAlmostEqual(change,result[i],places=12)
        np.testing.assert_allclose(gains(x,np.eye(len(p))[0]),0.,atol=1.e-14)

    def test_base_is_old_method(self) -> None:
        board,delay,ring = GoBoard(10),Delay(8,True),SnapshotRing()
        for i in range(16):
            p = int(self.rng.choice(board.legal_moves(include_pass=False)))
            board.play(p)
            delay.push(p)
            if i in (7,11,15):
                ring.push(board,delay)
        pts = board.legal_moves(include_pass=False)[:16]
        old,new = Adaptive(),Pupil('base')
        for i in range(9):
            q = divmod(i,3)
            new.begin(q)
            old.begin(q)
            x,z = menu_data(ring,q,pts),features(ring,q,pts)
            np.testing.assert_allclose(x[:,:3],z,atol=1.e-14,rtol=0.)
            for j in range(4):
                act,ctrl = new.choose(x,pts),old.choose(z,pts)
                self.assertEqual(act[:3],ctrl[:3])
                self.assertAlmostEqual(act[-1],ctrl[-1],places=12)
                a,b = act[0]
                np.testing.assert_allclose(new.update(x[b]-x[a],j%2),
                                           old.update(z[b]-z[a],j%2),atol=1.e-9)
            new.seal()
            old.seal()
            np.testing.assert_allclose(new.recall(q),old.recall(q),atol=1.e-10)

    def test_maps_learn_without_rewriting_old_tasks(self) -> None:
        s = Pupil()
        s.begin((0,))
        orig = s.maps[(0,)].copy()
        prior = s.p @ s.cond
        expected = np.tile(prior,(4,1))
        for i in range(5):
            d = self.x[i+1]-self.x[i]
            z = np.column_stack([np.tile(d[:2],(4,1)),d[2:]*2])
            expected *= likelihood((2*(i%2)-1)*z)
            s.update(d,i%2)
        logits = .5*np.log(expected.sum(1))
        np.testing.assert_allclose(s.logits,logits-logits.max(),atol=1.e-12)
        np.testing.assert_array_equal(s.maps[(0,)],orig)
        actual = s.select(self.x)
        s.seal()
        self.assertEqual(s.select(self.x,(0,)),actual)
        s.begin((1,))
        self.assertGreater(np.linalg.norm(s.maps[(1,)]-orig),1.e-5)
        for i in range(4):
            s.update(self.x[i+2]-self.x[i],i%2)
        np.testing.assert_array_equal(s.maps[(0,)],orig)
        self.assertTrue(np.all(s.a@s.p>=s.b-1.e-9))

    def test_six_score_and_counts(self) -> None:
        w,m = self.rng.normal(size=3),self.rng.dirichlet(np.ones(4))
        v = expanded(w,m)
        x = self.rng.normal(size=(360,16,6))
        expected = (transform(x,m)*SCALE)@w
        np.testing.assert_allclose(x@v,expected,atol=1.e-13)
        truth = expected[:,R]>expected[:,L]
        counts = counts6(x,np.stack([v,-v,np.zeros(6)]),truth)
        self.assertTrue((counts[0]==360).all())
        self.assertTrue((counts[1]==0).all())
        self.assertEqual(counts[2].sum(),(~truth).sum())

    def test_equivalence_and_when_it_breaks(self) -> None:
        for wins in range(9):
            for losses in range(9-wins):
                for both in range(9-wins-losses):
                    hits = np.zeros((2,8))
                    hits[1,:wins] = 1.
                    hits[0,wins:wins+losses] = 1.
                    hits[:,wins+losses:wins+losses+both] = 1.
                    self.assertEqual(select(hits,0,True)[0],select(hits,0,False)[0])
        pr = np.array([[.5,.5,.5],[.5,.6,.6]])
        self.assertEqual(winner(pr,np.ones(3),0,True)[0],-1)
        self.assertEqual(winner(pr,np.ones(3),0,False)[0],1)

    def test_rejection_retains_previous_behavior(self) -> None:
        s = Pupil('field')
        s.begin(('old',))
        s.update(self.x[3]-self.x[4],0)
        s.seal()
        model = Registry(s,'grow')
        old = model.recall(('old',))
        model.begin(('new',))
        model.update(self.x[1]-self.x[0],1)
        tentative = model.mean()
        row = model.commit(np.zeros((8,6)),lambda:np.ones(8))
        self.assertEqual(row['choice'],'freeze')
        np.testing.assert_array_equal(model.recall(('old',)),old)
        np.testing.assert_allclose(model.recall(('new',)),tentative,atol=1.e-12)
        self.assertIs(model.banks[0],s)
        self.assertEqual(len(model.banks),1)

    def test_prequential_predict_then_fit(self) -> None:
        model = Sequential(Pupil('field'),'grow')
        model.begin((1,))
        for bit in (0,1):
            pair,_,buy,_ = model.choose(self.x,self.pts)
            self.assertTrue(buy)
            saved = model.prob[:,model.t].copy()
            d = self.x[pair[1]]-self.x[pair[0]]
            for k,candidate in enumerate(model.shadows):
                r = likelihood(transform(d,candidate.maps[(1,)])*SCALE)
                self.assertAlmostEqual(saved[k],candidate.p@candidate.cond@r,places=12)
            model.update(d,bit)
            np.testing.assert_array_equal(saved,model.prob[:,model.t-1])
        row = model.commit()
        self.assertEqual((row['fees'],row['fits']),(0,4))

    def test_local_growth(self) -> None:
        a,b = Private(False),Private(True)
        for j in range(15):
            v = self.rng.normal(size=6)
            for store in (a,b):
                store.add((j,),v)
            for i in range(j+1):
                np.testing.assert_allclose(a.read((i,)),b.read((i,)),atol=1.e-13,rtol=0.)


if __name__=='__main__':
    unittest.main()
