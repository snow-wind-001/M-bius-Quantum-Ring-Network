"""E16 offline chronology, rank-one adaptation and protection tests. No data or weights."""
from __future__ import annotations

import unittest

import numpy as np

from experiments.keel_human import regular, simultaneous
from experiments.keel_human_later import Extended, staggered
from mqr.studies.keel_human import GainRing, LowerBound, Personalized, Selector


class TestHuman(unittest.TestCase):
    def setUp(self):
        self.variances = np.array([.15,.04,.08])
        self.moment = np.diag([1.,.5,.25])
        self.x = np.array([[1.,.25],[1.,-.5]])
        self.base = np.array([.4,.55])

    def learner(self):
        return Personalized(2,self.variances,self.moment)

    def test_implicit_filter_equals_reference_batch(self):
        rng = np.random.default_rng(160014)
        x = np.column_stack([np.ones(12),rng.normal(size=12)])
        times = np.array([1,1,4,6,16,16,20,60,185,210,270,301])
        y = rng.integers(2,size=12).astype(float)
        take = rng.random(12)>.3
        s = self.learner()
        for i,use in enumerate(take):
            mask = s.request(np.tile(x[i],(2,1)),np.full(2,times[i]),self.base,
                             'replay',np.full(2,use))
            s.settle(np.full(mask.sum(),y[i]))
        a,t = x[take],times[take]
        gram = (a*self.variances[:2])@a.T+.08*np.exp(-np.abs(t[:,None]-t)/120.)
        coefs = np.linalg.solve(np.eye(len(gram))+gram,y[take,None]-self.base)
        param = self.variances[:2,None]*(a.T@coefs)
        last = (.08*np.exp(-(times[-1]-t)/120.))@coefs
        np.testing.assert_allclose(s.mean,np.vstack((param,last)).T,atol=1.e-13,rtol=0.)
        np.testing.assert_allclose(s.cov,s.cov.transpose(0,2,1),atol=1.e-14,rtol=0.)
        self.assertTrue(np.all(np.linalg.eigvalsh(s.cov)>0.))

    def test_selection_never_depends_on_answers(self):
        a,b = self.learner(),self.learner()
        for j in range(48):
            t = np.full(2,j//3)
            masks = [m.request(self.x,t,self.base,'active') for m in (a,b)]
            np.testing.assert_array_equal(*masks)
            for k,m in enumerate((a,b)):
                m.settle(np.full(masks[k].sum(),float(k)))
        self.assertFalse(np.allclose(a.mean,b.mean))
        np.testing.assert_array_equal(a.cov,b.cov)

    def test_masked_labels_are_not_consumed(self):
        s = self.learner()
        s.request(self.x,np.ones(2),self.base,'frozen')
        with self.assertRaises(ValueError):
            s.settle(np.ones(2))
        out = s.settle(np.empty(0))
        self.assertEqual(out['asked'],0)
        np.testing.assert_array_equal(s.mean,np.zeros_like(s.mean))
        self.assertEqual(out['moved'],0)

    def test_no_blind_query_on_a_tie_or_pending_event(self):
        s = self.learner()
        y = (self.x[:,None],np.ones((2,1)),self.base[:,None])
        s.request(self.x,np.ones(2),self.base,'full')
        with self.assertRaises(ValueError):
            s.predict(*y)
        with self.assertRaises(ValueError):
            s.request(self.x,np.ones(2),self.base,'full')
        s.settle(np.ones(2))
        with self.assertRaises(ValueError):
            s.predict(*y)
        with self.assertRaises(ValueError):
            s.settle(np.ones(2))
        with self.assertRaises(ValueError):
            s.request(self.x,np.zeros(2),self.base,'full')

    def test_rank_one_trace_reduction(self):
        s = self.learner()
        c = s.cov.copy()
        use = s.request(self.x,np.zeros(2),self.base,'full')
        g = s.selector.ring.values[:,0].copy()
        s.settle(np.ones(use.sum()))
        exact = np.einsum('nij,ji->n',c-s.cov,self.moment)
        np.testing.assert_allclose(g,exact,atol=1.e-13,rtol=0.)

    def test_ring_equals_latest_eight(self):
        history = GainRing(2)
        for i in range(30):
            history.push(np.array([i,-i]))
            mean = np.arange(max(0,i-7),i+1).mean()
            np.testing.assert_allclose(history.average(),[mean,-mean])
            np.testing.assert_allclose(history.average(True),[i/2,-i/2])

    def test_hard_margin_and_independent_shadow(self):
        safe,free = self.learner(),self.learner()
        anchors = np.column_stack((np.ones(2),np.zeros(2)))[:,None]
        for s in (safe,free):
            s.anchors = LowerBound.register(s.live,anchors,np.array([[.56],[.44]]))
        for tick in range(10):
            for s in (safe,free):
                s.request(self.x,np.full(2,tick),self.base,'full')
                result = s.settle(np.array([0.,1.]),protected=s is safe)
                if s is safe:
                    self.assertEqual(result['violations'],0)
            np.testing.assert_allclose(safe.mean,free.mean,atol=0.,rtol=0.)
        self.assertFalse(np.allclose(safe.live,free.live))
        np.testing.assert_allclose(safe.anchors.margin(safe.live),.025,atol=1.e-13)

    def test_one_per_pair_and_resets(self):
        rng = np.random.default_rng(160442)
        for arm in ('active','lifetime','first','uniform'):
            chooser = Selector(3)
            chooser.choose(np.ones(3),np.ones(3),'replay',np.zeros(3,bool))
            actions = np.array([chooser.choose(rng.random(3),rng.random(3),arm,None)
                                for _ in range(48)])
            self.assertTrue(np.all(actions[::2]^actions[1::2]))
        for k in range(7):
            self.assertTrue(np.all(regular(3,k).reshape(3,8,6).sum(-1)==k))

    def test_continuous_budget_accumulator(self):
        rng = np.random.default_rng(161232)
        ratio = rng.random((48,3))
        for policy,cash in [('cube',np.cbrt(ratio)),('decay',np.sqrt(ratio)),
                            ('constant',np.full_like(ratio,.6))]:
            selector = Extended(3)
            actual = np.array([selector.choose(np.zeros(3),r,policy,None) for r in ratio])
            np.testing.assert_array_equal(actual.sum(0),np.floor(cash.sum(0)))

    def test_staggering_strict_ties(self):
        ledger = np.zeros((99,4),int)
        ledger[:,3] = np.arange(99)//3
        train,test = staggered(ledger,0,[5,7,5,7])
        self.assertEqual([len(a) for a in train],[5,7,5,7])
        time = 0
        for a,b in zip(train,test):
            self.assertGreater(a[0,3],time)
            self.assertGreater(b[0,3],a[-1,3])
            self.assertEqual(len(b),4)
            time = b[-1,3]

    def test_transfer_threshold_is_simultaneous(self):
        y = np.tile(np.arange(42)[::-1]*.001,(10,1))
        weights = np.full((500,10),.1)
        result = simultaneous(y,41,weights)
        self.assertEqual(result['minimum'][0],None)
        self.assertEqual(result['minimum'][-1],40)
        self.assertEqual(result['upper'][-1][-1],0.)


if __name__=='__main__':
    unittest.main()
