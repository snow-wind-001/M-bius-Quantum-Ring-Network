"""Offline E15 tests with a differentiable attention surrogate, no downloaded weights."""
from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from analysis.jetty_summary import times
from experiments.jetty_stream import mail, panels, Trial, draw
from experiments.jetty_pair import STRINGS
from mqr.studies.jetty_loop import Student, Online, read_mail, transport, loss
from mqr.studies.jetty_pair import Check, opposite, Paired


class Toy:
    def __init__(self):
        rand = torch.Generator().manual_seed(154)
        self.heading = F.normalize(torch.randn(4,8,generator=rand))
        self.query = F.normalize(torch.randn(4,8,generator=rand))
        self.part = SimpleNamespace(x=torch.randn(4,8,generator=rand))
        self.value = torch.tensor([1.,-1.])

    def response(self, q, pulse):
        return torch.tanh(pulse*(1+self.query[q]))


class JettyTests(unittest.TestCase):
    def setUp(self):
        self.text = Toy()
        self.x = torch.tensor([[[0,0,1],[0,1,0],[1,0,0],[1,1,0]],
                               [[0,0,0],[1,0,1],[1,1,0],[0,1,1]]])
        self.ids = torch.arange(2)
        self.student = Student([1,2],8)

    def test_orthogonal_and_causal_realization(self):
        x = torch.arange(64,dtype=torch.float64).view(2,32)
        for n in [-101,-5,0,3,6,1001]:
            self.assertTrue(torch.equal(transport(transport(x,n),-n),x))
            self.assertEqual(float(transport(x,n).square().sum()),float(x.square().sum()))
        with self.assertRaises(ValueError):
            transport(x[:,:-1],1)
        rng = np.random.default_rng(321)
        for length in [4,6,38,64]:
            rows = torch.tensor(mail(rng,length,1,0))[None]
            state = torch.zeros(2,2,dtype=torch.float64)
            weights = torch.tensor([[.9,.05]],dtype=torch.float64)
            for t,(k,h,m) in enumerate(rows[0].tolist(),1):
                state = transport(state,1)
                state[k] += transport(weights[0,h]*torch.tensor([1.-2*m,1.],dtype=torch.float64),t)
            out = transport(state,-length)
            for sender in (0,1):
                read = read_mail(rows,torch.tensor([sender]),weights,self.text.value.double())
                self.assertAlmostEqual(float(read),float(out[sender,0]/out[sender,1]),places=13)

    def test_mail_interventions(self):
        x,k,t,y,_ = panels(15303,64)
        rows = np.arange(128)
        self.assertTrue(np.array_equal(1-y,y[rows^1]))
        self.assertTrue(np.array_equal(1-y,y[rows^(8>>k)]))
        self.assertTrue(np.array_equal(y,y[rows^(4<<k)]))
        self.assertTrue(np.array_equal(x,x[rows^1]))
        self.assertTrue(np.array_equal(t^1,t[rows^1]))
        out = read_mail(torch.tensor(x),torch.tensor(k),torch.ones(128,2),self.text.value)
        torch.testing.assert_close(out,out[torch.tensor(rows^(4<<k))])
        self.assertEqual(int((x[:,:,1]==0).sum()),256)

    def test_real_two_decision_settlement(self):
        arena = draw(991426,8)
        a = np.array([np.ones(32,int),-np.ones(32,int)])
        g = Trial(arena,a,np.ones((32,2),int),a[1],7)
        self.assertEqual(g.submit(0),(1,False,0))
        self.assertEqual(g.submit(1),(1,True,32))
        g.scores = np.ones((2,32),int)
        self.assertEqual(g.submit(0),(0,False,0))
        self.assertEqual(arena.paid,0)

    def test_uniform_has_no_write_gradient(self):
        score,_,_ = self.student(self.text,self.ids,self.x,self.ids,self.ids,'even')
        score.sum().backward()
        self.assertFalse(self.student.w.grad[:,0].any())

    def test_live_and_cut_gradient(self):
        for mode in ['live','cut']:
            self.student.zero_grad(set_to_none=True)
            score,_,_ = self.student(self.text,self.ids,self.x,self.ids,self.ids,mode)
            score.sum().backward()
            norm = self.student.w.grad.norm(dim=-1)
            self.assertTrue((norm[:,:2]>0).all())
            if mode=='live':
                self.assertTrue((norm[:,2:]>0).all())
                self.assertTrue((self.student.gain.grad!=0).all())
            else:
                self.assertFalse(norm[:,2:].any())
                self.assertIsNone(self.student.gain.grad)

    def test_no_momentum_leak(self):
        opt = Online(self.student)
        for k in [1,0]:
            before = self.student.w.detach().clone()
            s,_,_ = self.student(self.text,self.ids,self.x,self.ids,self.ids,'live')
            e = torch.tensor([k,-1])
            loss(s,e).sum().backward()
            d = opt.update(e)
            self.assertTrue(d[1]>0)
            if not k:
                self.assertEqual(float(d[0]),0.)
                torch.testing.assert_close(self.student.w[0],before[0],rtol=0.,atol=0.)
        self.assertEqual(opt.steps.tolist(),[1,2])

    def test_same_row_isolation(self):
        s,_,_ = self.student(self.text,self.ids,self.x,self.ids,self.ids,'live')
        s[1].backward()
        self.assertFalse(self.student.w.grad[0].any())
        self.assertEqual(float(self.student.gain.grad[0]),0.)

    def test_role_exchange(self):
        for s in STRINGS:
            self.assertIn(opposite(s),STRINGS)
            self.assertNotEqual(opposite(s),s)
            self.assertEqual(opposite(opposite(s)),s)
        swap = torch.tensor([1,0,3,2])
        m = Paired([1,2],8,swap,torch.tanh)
        for mode in ('double','single','simple','relay','bypass','cut','sever'):
            a,b = [m(self.text,self.ids,self.x,self.ids,q,mode)[0] for q in (self.ids,swap[self.ids])]
            torch.testing.assert_close(a,-b)

    def test_flip_requires_new_confirmation(self):
        c = Check()
        for v in [-1,-1,0]:
            c.settle(v)
            self.assertIsNone(c.choice)
        c.settle(-1)
        self.assertEqual((c.choice,c.paid),(1,4))
        with self.assertRaises(ValueError):
            c.settle(-1)
        c = Check(True)
        c.settle(-1)
        c.settle(-1)
        self.assertEqual((c.choice,c.paid),(1,2))

    def test_failed_budget_retained(self):
        c = Check()
        for _ in range(8):
            c.settle(0)
        self.assertIsNone(c.choice)
        with self.assertRaises(ValueError):
            c.settle(1)
        a = np.zeros((4,5,32))
        a[:,0,0] = 1.
        a[:,2,1] = .8
        self.assertEqual(times(a)[0,:3].tolist(),[0,8,17])


if __name__=='__main__':
    unittest.main()
