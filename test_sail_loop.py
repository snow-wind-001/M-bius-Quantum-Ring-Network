"""E17 causal replay, geometry and retirement tests without language checkpoints."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from experiments.sail_scope import cases, closed, QUESTIONS
from mqr.studies.jetty_loop import Student
from mqr.studies.sail_loop import (Compact, Transfer, approve, distill, flatten,
                                   orthogonalize, steer)


class DirectionTests(unittest.TestCase):
    def test_isolated_rows_and_matched_length(self):
        x = torch.tensor([[1.,1.],[-1.,1.],[0.,0.]],dtype=torch.double)
        u = torch.tensor([[1.,0.]],dtype=torch.double).repeat(3,1)
        result = steer(x,[u])
        torch.testing.assert_close(result.norm(dim=1),x.norm(dim=1),rtol=1.e-12,atol=1.e-12)
        self.assertTrue(result[0,0]>1. and abs(result[1,0])<1.)
        self.assertEqual(float(result[2].norm()),0.)
        torch.testing.assert_close(steer(x,[]),x)

    def test_degenerate_skill_and_orientation(self):
        x = torch.randn(8,12,generator=torch.Generator().manual_seed(17),dtype=torch.double)
        y = x.roll(1,1)
        u = orthogonalize(x,[])
        v = orthogonalize(y,[u])
        self.assertLess(float((u*v).sum(1).abs().max()),1.e-12)
        self.assertEqual(int(orthogonalize(x,[u]).count_nonzero()),0)

    def test_zero_information_cannot_move_momentum(self):
        s = Student([1,2],8)
        online = Transfer(s,'skill')
        for i in range(2):
            s.w.grad = torch.ones_like(s.w)
            online.update(torch.tensor([1,1-i]))
            if i==0:
                online.seal()
                state = flatten(s)
        torch.testing.assert_close(flatten(s)[1],state[1],atol=0.,rtol=0.)
        self.assertTrue((flatten(s)[0]!=state[0]).any())

    def test_no_holdout_labels_in_fit(self):
        x = torch.randn(2,6,10,generator=torch.Generator().manual_seed(13))
        y = torch.ones(2,6)
        valid = y.bool()
        valid[:,4:] = False
        w = distill(x,y,valid)
        y[:,4:] = -30.
        torch.testing.assert_close(distill(x,y,valid),w,rtol=0.,atol=0.)

    def test_retirement_requires_both_partitions(self):
        y = torch.ones(4,5)
        z = y.clone()
        z[1,-1] = -1.
        z[3,0] = float('nan')
        use = torch.ones_like(y,dtype=torch.bool)
        use[2,-1] = False
        ok = approve(y,z,use,torch.arange(5)==4)
        self.assertEqual(ok.tolist(),[True,False,False,False])
        c = Compact(y,y).release(ok)
        y.zero_()
        self.assertEqual(c.read.sum(),5.)

    def test_compiled_scope_validation(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'test.npz'
            np.savez(path,seeds=[9],gate=[[1.,.001]],value=[-1.,1.],read=np.ones((1,8)))
            n = 0
            for length in (4,64):
                a,b = cases(length)
                n += len(b)
                for m in (a[0],a[-1]):
                    out = closed(path,9,QUESTIONS[0],m[::-1],0)
                    self.assertEqual(out,m[0,2])
            self.assertEqual(n,544)
            with self.assertRaises(ValueError):
                closed(path,9,QUESTIONS[8],m,0)
            with self.assertRaises(ValueError):
                closed(path,9,QUESTIONS[0],m[:8],0)
            with self.assertRaises(ValueError):
                closed(path,9,QUESTIONS[0],np.zeros_like(m),0)


if __name__=='__main__':
    unittest.main()
