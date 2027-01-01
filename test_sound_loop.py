"""Synthetic frozen responses. No network or model files required."""
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from experiments.sound_loop import Stream
from experiments.sound_intent import additional
from experiments.sound_reword import templates
from mqr.studies.sound_intent import signed_order
from mqr.studies.jetty_loop import loss
from mqr.studies.sound_loop import Gated, contrast, mixture


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(183)
        self.net = Gated([7,8],6,True)
        self.text = SimpleNamespace(heading=torch.randn(2,6),value=torch.tensor([1.,-1.]),
                                    query=torch.randn(2,6),part=SimpleNamespace(x=torch.randn(2,6)),
                                    response=lambda q,h: 2*h)
        mail = torch.tensor([[[0,0,1],[1,0,0],[0,1,0],[1,1,1]]]*2)
        ids = torch.arange(2)
        self.inputs = (self.text,ids,mail,ids,ids)

    def test_involution(self):
        r = contrast(torch.randn(8,6))
        self.assertTrue(torch.allclose(r.norm(dim=-1),torch.ones(8)))
        self.assertTrue(torch.equal(r[1::2],-r[::2]))
        for x in [torch.ones(2,6),torch.randn(3,6)]:
            with self.assertRaises(ValueError):
                contrast(x)

    def test_live_grad_and_counterfactual(self):
        score,h,_ = self.net(*self.inputs,'live')
        d,v,_ = self.net.pending
        with torch.no_grad():
            self.assertTrue(torch.equal(self.net(*self.inputs,'cut')[0].double(),d))
            self.assertTrue(torch.equal(self.net(*self.inputs,'force')[0].double(),v))
        self.assertFalse(torch.equal(d,v))
        self.assertTrue(torch.allclose(score.double().sigmoid(),.5*(d.sigmoid()+v.sigmoid())))
        loss(score,torch.tensor([1,0])).sum().backward()
        self.assertTrue((self.net.w.grad[0].norm(dim=1)>0).all())
        self.assertEqual(float(self.net.w.grad[1].norm()),0.)
        self.assertEqual(float(self.net.odds.norm()),0.)
        with self.assertRaises(ValueError):
            self.net(*self.inputs,'live')
        self.net.settle(torch.tensor([1,0]))
        self.assertEqual(self.net.odds[1],0.)
        with self.assertRaises(ValueError):
            self.net.settle(torch.ones(2))

    def test_numerical_mixture(self):
        x = torch.tensor([1000.,-1000.],dtype=torch.float64)
        self.assertTrue(torch.isfinite(mixture(x,-x,x)).all())
        self.assertTrue(torch.equal(mixture(x,-x,torch.zeros_like(x)),torch.zeros_like(x)))

    def test_sequential_identity(self):
        weights = torch.zeros(4,dtype=torch.float64)
        costs = torch.zeros(4,3,dtype=torch.float64)
        for _ in range(80):
            d,v = torch.randn(2,4,dtype=torch.float64)*3
            y = torch.randint(-1,2,(4,))
            z = mixture(d,v,weights)
            costs += torch.stack([loss(t,y) for t in (d,v,z)],1)
            weights = costs[:,0]-costs[:,1]
        expected = -(torch.exp(-costs[:,:2]).mean(1)).log()
        self.assertTrue(torch.allclose(costs[:,2],expected,atol=1.e-10,rtol=0.))

    def test_reversal_changes_only_the_examiners_answer(self):
        s = Stream.__new__(Stream)
        fixed = (object(),object(),np.array([0,1]),np.array([1,0]),object())
        s.panels = {64:fixed}
        s.examine = lambda *args:s.panels[64]
        for i in range(4):
            fields = s.test_extra('live',i,True)
            for k in (0,1,2,4):
                self.assertIs(fields[k],fixed[k])
            np.testing.assert_array_equal(fields[3],fixed[3]^(i%2))
            self.assertIs(s.panels[64],fixed)
        questions = templates()+additional()
        self.assertEqual(len(set(questions)),48)
        for a,b in zip(questions[::2],questions[1::2]):
            self.assertEqual(a.replace('blue','@').replace('red','blue').replace('@','red'),b)

    def test_intent_margin_removes_position_preference(self):
        z = torch.tensor([[[5.,0.],[1.,0.]],[[1.,0.],[5.,0.]]])
        expected = torch.tensor([2.,-2.])
        self.assertTrue(torch.equal(signed_order(z),expected))
        self.assertTrue(torch.equal(signed_order(z+torch.tensor([3.,1.])),expected))
        self.assertTrue(torch.equal(signed_order(z.flip(1)),-expected))
        self.assertTrue(torch.equal(signed_order(z[:1].expand_as(z)),torch.zeros(2)))
        with self.assertRaises(ValueError):
            signed_order(z[:1])


if __name__=='__main__':
    unittest.main()
