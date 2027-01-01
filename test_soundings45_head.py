"""Offline checks of E45 cross-frame calibration, numerical invariants and stopping gates."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from analysis import soundings45_head_audit as audit
from analysis import soundings45_head_score as score
from experiments.inlet40_change import OPS
from mqr.studies.soundings45_head import Readout, local_features
from mqr.studies.strait41_space import SYMMETRY


class TestLocalHead(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(4545)
        self.x = torch.randn(3,3,100,dtype=torch.float64)
        self.ops = torch.tensor(OPS.reshape(300,100),dtype=torch.float64)/12.

    def local(self, maps: torch.Tensor) -> torch.Tensor:
        return local_features(maps,self.ops)

    def test_corner_and_time_order(self) -> None:
        a = self.local(self.x)
        for j in range(3):
            torch.testing.assert_close(a[:,0,3*j],self.x[:,j,0])
            torch.testing.assert_close(a[:,0,3*j+1],.5*(self.x[:,j,1]+self.x[:,j,10]))
            torch.testing.assert_close(a[:,0,3*j+2],self.x[:,j,11])
        with self.assertRaises(ValueError):
            self.local(self.x[:,:2])
        with self.assertRaises(ValueError):
            local_features(self.x,self.ops[:100])

    def test_linear_factors_collapse_and_activation_matters(self) -> None:
        a = self.local(self.x)
        linear = Readout(False).double()
        nonlinear = Readout(True).double()
        nonlinear.load_state_dict(linear.state_dict())
        matrix = linear.layers[4].weight @ linear.layers[2].weight @ linear.layers[0].weight
        plain = (a@matrix.T).transpose(1,2)
        torch.testing.assert_close(linear.residual(a),plain,atol=1.e-14,rtol=0.)
        self.assertGreater((nonlinear.residual(2*a)-2*nonlinear.residual(a)).abs().max().item(),
                           1.e-4)
        self.assertEqual(sum(p.numel() for p in linear.parameters()),2930)

    def test_identity_and_color_reversal(self) -> None:
        for mode in (False,True):
            net = Readout(mode).double()
            pred = net(self.x,self.local(self.x))
            torch.testing.assert_close(pred[:,0],self.x[:,0],atol=0.,rtol=0.)
            torch.testing.assert_close(net(-self.x,self.local(-self.x)),-pred,atol=1.e-14,rtol=0.)
            with torch.no_grad():
                net.layers[4].weight.zero_()
            torch.testing.assert_close(net(self.x,self.local(self.x)),self.x,atol=0.,rtol=0.)

    def test_permutation_equivariance(self) -> None:
        net = Readout(True).double()
        pred = net(self.x,self.local(self.x))
        for perm in SYMMETRY:
            q = self.x[:,:,perm]
            torch.testing.assert_close(net(q,self.local(q)),pred[:,:,perm],atol=1.e-14,rtol=0.)

    def test_update_does_not_modify_maps(self) -> None:
        net = Readout(True).double()
        original = self.x.clone()
        loss = net(self.x,self.local(self.x))[:,1:].square().mean()
        loss.backward()
        self.assertGreater(net.layers[0].weight.grad.abs().max().item(),0.)
        torch.testing.assert_close(original,self.x,atol=0.,rtol=0.)


class TestHeadScore(unittest.TestCase):
    def test_integer_stencil_and_ties_both_signs(self) -> None:
        rng = np.random.default_rng(4510)
        maps = rng.integers(-1000000,1000001,size=(3,3,100))
        maps[0,0] = maps[0,1]
        points = np.stack([rng.choice(100,16,replace=False) for _ in range(3)])
        a = audit.fields(maps)
        maps[:,1:] = maps[:,:1]-maps[:,1:]
        np.testing.assert_array_equal(a,(maps@OPS.reshape(300,100).T).reshape(3,9,100)
                                      .transpose(1,0,2))
        maps[:,1:] = maps[:,:1]-maps[:,1:]
        positive,tie,_ = audit.compare(maps,points,1)
        negative,_,_ = audit.compare(maps,points,-1)
        self.assertTrue(tie[3:6,0].all())
        np.testing.assert_array_equal(positive==negative,tie)
        i,j = np.triu_indices(16,1)
        np.testing.assert_array_equal(positive[3,0],points[0,j]<points[0,i])

    def test_all_six_required_and_paired(self) -> None:
        ref = np.full((9,120),288,dtype=np.uint16)
        changed = ref.copy()
        changed[3:6] += 10
        counts = dict(more_correct=ref,linear_correct=ref,nonlinear_correct=changed)
        stats = score.summarize(counts)
        self.assertTrue(stats['gates']['primary'])
        self.assertEqual(stats['gates']['fixed'],['nonlinear'])
        self.assertEqual(stats['four']['delta']['linear-more'],[0.,0.,0.])
        changed[6] -= 1
        self.assertFalse(score.summarize(counts)['gates']['fixed'])

    def test_level_preserved_during_scoring(self) -> None:
        x = np.random.default_rng(4555).standard_normal((3,3,100))
        net = Readout(True)
        got = score.predict(x,{'nonlinear':[net]})['nonlinear']
        np.testing.assert_array_equal(x[:,0],got[:,0])
        self.assertGreater(float(np.max(np.abs(x-got))),0.)


if __name__ == '__main__':
    unittest.main()
