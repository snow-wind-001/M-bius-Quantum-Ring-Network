"""Network-free tests of role assignment, propagation and counterfactual controls."""
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from experiments.delta_loop import balanced, phrases
from experiments.delta_loop_budget import purchase, settle
from experiments.delta_loop_compete import Candidates
from mqr.studies.delta_loop_cache import ExactOddCache
from mqr.studies.delta_loop import Coupled, Interface, PairedKeys, contrast, interpolate


class RoleTests(unittest.TestCase):
    def test_balanced_treatment(self):
        trial = object()
        rows = [[(a%8,a%2,a//16*2+a//2%2,a//4%2,trial)] for a in range(64)]
        out,roles = balanced(rows,(42,))
        for j in range(4):
            xyz = np.zeros((2,2,2),dtype=int)
            for i in range(16*j,16*j+16):
                m,k,q,t,g = out[i][0]
                self.assertEqual((m,k,t,g),(rows[i][0][0],rows[i][0][1],rows[i][0][3],trial))
                self.assertEqual(q//4,j)
                self.assertEqual(q%2,(rows[i][0][2]%2)^roles[0,i])
                xyz[k,q%2,roles[0,i]] += 1
            np.testing.assert_array_equal(xyz,np.full_like(xyz,2))
        self.assertEqual(len(phrases()),21)
        with self.assertRaises(ValueError):
            balanced(rows[:-1],(42,))

    def test_interpolation_is_exact_and_differentiable(self):
        a = torch.arange(32).float().view(2,2,2,4)
        t = torch.tensor([1.,-1.],requires_grad=True)
        b = a+8.
        z = interpolate(a,b,t)
        torch.testing.assert_close(z[0],a[0])
        torch.testing.assert_close(z[1],b[1])
        z.sum().backward()
        torch.testing.assert_close(t.grad,torch.tensor([-64.,-64.]))
        with self.assertRaises(ValueError):
            interpolate(a,b,t[:1])

    def test_no_cache_pollution(self):
        o = torch.arange(4).float().view(4,1,1,1)
        c = PairedKeys({10:(o,o)},torch.tensor([0,2]),torch.tensor([1.,-1.]))
        y = torch.full((2,1,1,1),-7.)
        k,v = c.update(y,y-2.,10,{})
        torch.testing.assert_close(k.flatten(),torch.tensor([0.,-7.,3.,-7.]))
        torch.testing.assert_close(v.flatten(),torch.tensor([0.,-9.,3.,-9.]))
        torch.testing.assert_close(o.flatten(),torch.arange(4).float())

    def test_odd_and_matched_endpoints(self):
        z = torch.tensor([[2.,3.],[7.,0.],[1.,7.],[7.,1.]])
        t = Interface(None,None,None,contrast(z))
        t.pulse = lambda q,u: .5*((z[q,0]+z[q,1])+(z[q,0]-z[q,1])*u**3)
        q = torch.arange(4)
        torch.testing.assert_close(t.response(q,torch.ones(4)),t.endpoints)
        h = torch.full((4,),.5)
        torch.testing.assert_close(t.response(q,h),t.endpoints*.125)
        torch.testing.assert_close(t.response(q,h),-t.response(q,-h))
        torch.testing.assert_close(t.response(q,h),-t.response(q^1,h))
        with self.assertRaises(ValueError):
            contrast(z[:3])

    def test_frozen_scalar_gradient_matches_full_graph(self):
        adapter = Interface(None,None,None,None)
        adapter.pulse = lambda q,x: (x*x+x.sin())*(q+1)
        q = torch.arange(34)
        g = torch.linspace(-1.,1.,34,requires_grad=True)
        factor = torch.arange(34).cos()
        expected = adapter.both(q,g)
        actual = adapter.response(q,g)
        torch.testing.assert_close(actual,expected)
        x, = torch.autograd.grad((factor*expected).sum(),g)
        y, = torch.autograd.grad((factor*actual).sum(),g)
        torch.testing.assert_close(x,y)

    def test_cache_is_exact_and_unused_for_learning(self):
        base = Interface(None,None,None,None)
        base.pulse = lambda q,v: (q+1)*(v.sin()+v*v)
        cached = ExactOddCache(base)
        q = torch.tensor([0,1,1,0,2,3,3,0])
        g = torch.tensor([.5,-.5,.5,.5,.8,.8,-.8,.6])
        with torch.no_grad():
            torch.testing.assert_close(cached.response(q,g),base.response(q,g))
            torch.testing.assert_close(cached.response(q,-g),base.response(q,-g))
            self.assertEqual(len(cached.cache),3)
        grad = g.requires_grad_()
        out = cached.response(q,grad)
        out.sum().backward()
        self.assertEqual(cached.requested,16)
        self.assertGreater(float(grad.grad.abs().sum()),0)

    def test_competing_interpretations(self):
        c = Candidates(dict(endpoints=[1.,-1.],
                            prefix=dict(mapping=[1.,-1.],header_cos=[1.,-1.])))
        mail = [[[0,0,0],[0,1,1],[1,0,1],[1,1,0]]]
        v = c.options(mail,[0],np.array([0]))[0]
        np.testing.assert_array_equal(v,[True,False,False,True])
        self.assertEqual(c.vote(v),.5)
        c.receive(v,0)
        self.assertEqual(c.vote(v),.5)
        c.receive(v,1)
        self.assertAlmostEqual(c.vote(v),.95)
        c.receive(v,-1)
        self.assertAlmostEqual(c.vote(v),.5)

    def test_actual_purchase_policy(self):
        ok = np.array([False,True])
        np.testing.assert_array_equal(purchase('audit',1,3,ok),[True,True])
        np.testing.assert_array_equal(purchase('audit',1,4,ok),[True,False])
        np.testing.assert_array_equal(purchase('audit',0,15,ok),[True,True])
        for policy,target in [('reset',64),('first',16),('flat',16),('full',64)]:
            counts = sum(purchase(policy,i//16,i%16,ok) for i in range(64))
            np.testing.assert_array_equal(counts,[target,target])

    def test_skip_finishes_but_never_requests_feedback(self):
        stage = []
        board = SimpleNamespace(play=lambda a:stage.append('black'),
                                reply=lambda:(np.zeros(32,dtype=int),None),
                                finish=lambda a:stage.append('end'),complete=32,paid=0)
        trial = SimpleNamespace(board=SimpleNamespace(fork=lambda:board),scores=np.ones((2,32)),
                                y=np.ones(32),follow=np.ones((32,2)))
        self.assertEqual(settle(trial,1,False),(0,None,32))
        self.assertEqual(stage,['black','end'])

    def test_context_intervention_and_training(self):
        g = torch.Generator().manual_seed(20162)
        x = Coupled([500],8)
        with torch.no_grad():
            x.read.fill_(1.)
        t = Interface(None,None,None,torch.tensor([1.,-1.,-2.,2.]))
        t.pulse = lambda q,u: t.endpoints[q]*u**3
        text = SimpleNamespace(value=torch.tensor([1.,-1.]),heading=torch.randn(2,8,generator=g),
                               adapter=t)
        idx = torch.zeros(4,dtype=torch.long)
        mail = torch.tensor([[[0,0,0],[0,1,1],[1,0,1],[1,1,0]]]*4)
        def run(mode):
            return x(text,idx,mail,idx,torch.arange(4),mode)[0]
        live = run('live')
        torch.testing.assert_close(run('zero'),torch.zeros_like(live))
        torch.testing.assert_close(run('swap'),-live)
        torch.testing.assert_close(run('fixed'),live[0].expand_as(live))
        torch.testing.assert_close(run('order'),live[:2].repeat(2))
        self.assertFalse(torch.allclose(run('direct'),live))
        live[0].backward()
        for param in x.parameters():
            self.assertGreater(float(param.grad.abs().sum()),0)


if __name__=='__main__':
    unittest.main()
