"""Finite evidence, readout and action-price checks independent of E45 logs."""
from collections import Counter
from itertools import product
import unittest

import numpy as np

from analysis.soundings45_fusion_audit import (
    axes, bound, check_bound, likelihood, moves, normalize, picks, posterior, prices,
    product as factorize, publish, signed, start_of,
)


class TestFusionAudit(unittest.TestCase):
    def test_sharp_bounds_and_one_reply(self):
        rng = np.random.default_rng(4601)
        start = np.tile(normalize(rng.random(9))/2.,2)
        cards = rng.uniform(-1,1,(4,9))
        for h in range(1,5):
            endpoints = np.array(list(product((.03,.97),repeat=h)))
            evidence = endpoints.prod(1)+(1.-endpoints).prod(1)
            self.assertAlmostEqual(evidence.max()/evidence.min(),bound(h),places=10)
            check_bound(start,posterior(start,cards[:h]),h)
        first = posterior(start,cards[:1])
        np.testing.assert_allclose(first[:9]+first[9:],2*start[:9],atol=1.e-14)
        self.assertGreater(np.max(abs(first-factorize(first))),.001)
        for peak,accepted in ((.80/.97-1.e-5,False),(.80/.97+1.e-5,True)):
            t = np.array([peak]+[(1.-peak)/8]*8)
            p = posterior(np.tile(t/2,2),[np.full(9,4.)])
            self.assertEqual(p.max()>=.80,accepted)

    def test_persistent_sign_disambiguates_only_after_two_replies(self):
        p = np.full(18,1./18)
        u = np.tile([1.,-1.,0.],3)
        card = np.ones(9)
        q = posterior(p,[u])
        self.assertLess(np.max(abs(signed(factorize(q)))),1.e-14)
        self.assertGreater(np.max(abs(signed(q))),.1)
        corrected = posterior(p,[u,card])
        self.assertGreater(axes(corrected)[1][0],.6)
        self.assertAlmostEqual(axes(corrected)[1][1],(1.-.94**2*np.tanh(6.)**2)/3,places=13)
        projected = posterior(factorize(q),[card])
        np.testing.assert_allclose(axes(projected)[1],np.full(3,1./3),atol=1.e-13)

    def test_distinct_posteriors_can_share_the_packet(self):
        p = np.full((2,3,3),1./18)
        q = p.copy()
        q[:,:2,:2] += .025*np.array([[1,-1],[-1,1]])
        p,q = p.ravel(),q.ravel()
        np.testing.assert_array_equal(signed(p),signed(q))
        for x,y in zip(axes(p),axes(q)):
            np.testing.assert_allclose(x,y,atol=1.e-14)
        card = np.arange(9)/9.
        self.assertGreater(np.max(abs(signed(posterior(p,[card]))-
                                     signed(posterior(q,[card])))),.01)

    def test_price_against_full_menu_enumeration(self):
        rng = np.random.default_rng(4417)
        d = rng.normal(size=(6,9))
        d[-1] = 0
        tie = np.arange(6)%2==0
        p = normalize(rng.random(18))
        q = likelihood(d)
        def accuracy(prob):
            return np.where(picks(d@signed(prob),tie),q@prob,1.-q@prob)
        expected = []
        for i in range(len(d)):
            before = accuracy(p)
            reward = 0.
            for chance in (q[i],1.-q[i]):
                post = normalize(chance*p)
                value = np.delete(accuracy(post)-before,i).mean()
                kl = post@np.log(post/p)
                reward += (p@chance)*(value+.02*kl)
            expected.append(reward)
        np.testing.assert_allclose(prices(d,p,tie),expected,rtol=0.,atol=1.e-13)

    def test_first_price_and_non_bayes_action(self):
        rng = np.random.default_rng(414)
        d = rng.uniform(-2.,2.,size=(120,9))
        q = np.kron(normalize(rng.random(3)),normalize(rng.random(3)))
        start = np.r_[q,q]*.5
        kernel = .94*np.tanh(6*d)
        corr = (kernel*q)@kernel.T
        gap = (kernel*q)@d.T
        sign = np.where(abs(gap)>1.e-12,np.sign(gap),0.)
        value = .5*corr*sign
        np.fill_diagonal(value,0.)
        r = .5*(1.+kernel)
        mi = np.log(2.) + (r*np.log(r)+(1-r)*np.log(1-r))@q
        exact = value.sum(1)/119+.02*mi
        np.testing.assert_allclose(prices(d,start,np.zeros(120,bool)),exact,atol=1.e-13,rtol=0.)
        # A large minority raw gap can outweigh the predictive majority.
        menu = np.array([[1.]*9,[2.]+[-.1]*8])
        p = np.kron([.5,.5],np.kron([.25,.5,.25],[.4,.3,.3]))
        price = prices(menu,p,np.zeros(2,bool))
        self.assertLess(price[0],0.)

    def test_hard_zero_and_archive_boundary(self):
        text = ('青','word',np.array([-.5,.2,.4]))
        p = start_of('hard',text,{})
        self.assertEqual(np.count_nonzero(p),6)
        q = posterior(p,np.ones((4,9)).tolist())
        self.assertTrue(np.all(q[p==0]==0))
        rng = np.random.default_rng(442)
        rows = rng.normal(size=(9,23))
        rows[:,-1] = (rows[:,:9]*rows[:,13:22]).sum(1)
        for n in range(1,10):
            np.testing.assert_allclose(publish(rows[:n])[0],rows[:n,:9],atol=1.e-13)
        rows[0,-1] += .001
        with self.assertRaisesRegex(ValueError,'archived margin'):
            publish(rows)

    def test_reject_fake_pre_reply_decisions(self):
        row = dict(points=list(range(16)), x=np.zeros((16,9)).tolist(),
                   ij=[0,1],act=1,buy=True,gain=0.)
        with self.assertRaisesRegex(ValueError,'pre-reply action'):
            moves(dict(events=[row],history=[1]*17),0,np.full(18,1./18),Counter(),False)


if __name__=='__main__':
    unittest.main()
