"""Small offline tests for the E38 delayed Qwen3 intervention."""
from copy import deepcopy
from itertools import product
import unittest

import numpy as np
import torch

from analysis.estuary38_loop_score import acquired, contrast, panel
from mqr.studies.estuary38_loop_woz import Online, Readout, quarter, initial


class Polynomial:
    """Response surrogate with derivative one at zero. Only used in offline tests."""

    def __init__(self):
        self.count = 0

    def response(self, ids, x):
        self.count += len(ids)
        return x-.1*x.square()


class TestClosedLoop(unittest.TestCase):
    def setUp(self):
        self.reader = Readout(torch.tensor([.8,-.7,.4,-.2]),torch.tensor([1.,-1.,1.,1.]),
                              torch.ones(4),torch.ones(4),Polynomial())
        self.pairs = torch.tensor([[0,1],[1,0],[3,2],[2,3]])
        self.theta = initial(4,'cpu')
        self.theta[:,5] = 1.  # the second event score, read at the third tick

    def test_exact_quarter(self):
        x = torch.randn(20,4,generator=torch.Generator().manual_seed(38073),dtype=torch.float64)
        r = quarter(x)
        torch.testing.assert_close(x.norm(dim=1),r.norm(dim=1))
        self.assertTrue(torch.equal(quarter(r),-x))
        self.assertTrue(torch.equal(quarter(quarter(quarter(r))),x))

    def test_path_and_first_order(self):
        q = self.reader
        x = self.theta.clone().requires_grad_()
        a,pulse,_ = q.score(self.pairs,x,'live')
        expected = (q.query[self.pairs[:,1]]+.25*(pulse-.1*pulse.square())).tanh()
        torch.testing.assert_close(a,expected)
        gradient = torch.autograd.grad(a.sum(),x)[0]
        self.assertTrue((gradient[:,0].abs()>0).all())
        c,_,_ = q.score(self.pairs,x,'cut')
        torch.testing.assert_close(c,q.query[self.pairs[:,1]].tanh())
        self.assertTrue((torch.autograd.grad(c.sum(),x)[0][:,:2]==0).all())
        self.assertEqual(q.engine.count,len(x))
        x = self.theta.clone()
        x[:,:2] = 0
        x.requires_grad_()
        live = q.score(self.pairs,x,'live')[0]
        tangent = q.score(self.pairs,x,'linear')[0]
        torch.testing.assert_close(live,tangent)
        torch.testing.assert_close(torch.autograd.grad(live.sum(),x)[0],
                                   torch.autograd.grad(tangent.sum(),x)[0])

    def test_online_contract(self):
        model = Online(self.reader,'live',4)
        prediction = model.decide(self.pairs)
        theta = model.theta.clone()
        self.assertTrue((prediction==-1).all())
        with self.assertRaises(RuntimeError):
            model.seal()
        with self.assertRaises(RuntimeError):
            model.decide(self.pairs)
        with self.assertRaises(ValueError):
            model.update(torch.zeros(4))
        self.assertTrue(torch.equal(model.theta,theta))
        info = model.update(-prediction)
        self.assertTrue((info['norm']>0).all())
        with self.assertRaises(RuntimeError):
            model.update(prediction)
        self.assertEqual(model.seal(),4)
        for _ in range(6):
            model.decide(self.pairs)
            model.update(prediction)
            self.assertGreaterEqual(float(model.slack(model.theta).min()),-1.e-6)

    def test_rejection_preserves_optimizer(self):
        model = Online(self.reader,'cut',4)
        model.theta[:,2] = .1
        model.saved.append((self.pairs,torch.ones(4),torch.full((4,),.0999),
                            torch.ones(4,dtype=torch.bool)))
        before = [x.clone() for x in (model.theta,model.t,model.m,model.v)]
        model.decide(self.pairs)
        result = model.update(-torch.ones(4))
        self.assertTrue((result['factor']==0).all())
        for x,y in zip(before,(model.theta,model.t,model.m,model.v)):
            self.assertTrue(torch.equal(x,y))

    def test_isolated_students(self):
        m1 = Online(self.reader,'live',4)
        m2 = deepcopy(m1)
        for _ in range(4):
            for s,sign in ((m1,1),(m2,-1)):
                s.decide(self.pairs)
                s.update(torch.tensor([sign,1,1,1]))
        self.assertTrue(torch.equal(m1.theta[1:],m2.theta[1:]))
        self.assertFalse(torch.equal(m1.theta[0],m2.theta[0]))

    def test_balanced_held_questions(self):
        tags = []
        def add(s):
            tags.append(s)
            return len(tags)-1
        def unique():
            return [(add(a),add(b)) for a,b in product((1,-1),repeat=2)]
        def crossed():
            return list(product([add(1),add(-1)],[add(1),add(-1)]))
        streams = [[(unique(),crossed()+crossed()) for _ in range(3)] for _ in range(6)]
        natural = [unique()]
        panel(tags,streams,natural,'cpu')
        streams[0][0][1][0] = streams[0][0][0][0]
        with self.assertRaises(ValueError):
            panel(tags,streams,natural,'cpu')

    def test_failure_accounting(self):
        h = np.array([[[4,7,6,7,7],[5,6,6,6,6],[8,8,7,7,7]]])
        s = acquired(h)
        self.assertEqual(s['first']['counts'],[1,2,2,2,2])
        self.assertEqual(s['stable']['counts'],[1,1,1,2,2])
        self.assertEqual(s['stable']['mean'],8/3)
        self.assertEqual(contrast(np.ones(6))['p'],1/64)
        self.assertEqual(contrast(np.zeros(6))['p'],1.)


if __name__=='__main__':
    unittest.main()
