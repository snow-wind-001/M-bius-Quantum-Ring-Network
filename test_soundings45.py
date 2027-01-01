"""E45. Offline predictive-risk, feature symmetry and old-behavior checks."""
import unittest

import numpy as np
import torch

from experiments.soundings45_run import SEEDS, curriculum
from experiments.soundings45_fit import encode, fit
from mqr.studies.crossing42_student import probability
from mqr.studies.soundings45_readout import Difference, features
from mqr.studies.soundings45_student import actor, action_gain


class TestAcquisition(unittest.TestCase):
    def test_pre_answer_expectation_by_enumeration(self) -> None:
        rng = np.random.default_rng(45102)
        delta = rng.normal(size=(9,3))
        delta[3] = 0.
        tie = rng.random(9) < .5
        for p in (np.full(6,1/6), rng.dirichlet(np.ones(6))):
            expected = []
            def utility(w,j,h):
                gap = delta[j] @ (w[:3]-w[3:])
                q = probability(delta[j])[h]
                picked = tie[j] if abs(gap) <= 1.e-12 else gap > 0.
                return q if picked else 1.-q
            for i in range(9):
                gain = 0.
                for b in (-1,1):
                    joint = p * probability(b*delta[i])
                    after = .997*joint/joint.sum() + .003/6.
                    for h in range(6):
                        for j in range(9):
                            if i != j:
                                gain += joint[h]*(utility(after,j,h)-utility(p,j,h))/8.
                expected.append(gain)
            np.testing.assert_allclose(action_gain(delta,p,tie),expected,atol=1.e-13,rtol=0.)
        with self.assertRaises(ValueError):
            action_gain(delta[:1],p,tie[:1])

    def test_reordering_and_flipping_pairs(self) -> None:
        rng = np.random.default_rng(45103)
        p = rng.dirichlet(np.ones(6))
        d = rng.normal(size=(32,3))
        flags = rng.random(32) < .5
        idx = rng.permutation(32)
        np.testing.assert_allclose(action_gain(d,p,flags)[idx],
                                   action_gain(-d[idx],p,~flags[idx]),atol=1.e-14,rtol=0.)

    def test_final_combinations_are_unseen(self) -> None:
        for seed in SEEDS:
            tasks = curriculum(seed)
            maps = []
            for t in range(6):
                group = tasks[3*t:3*t+3]
                maps.append({label:truth[axis] for truth,(axis,label,_) in group})
                self.assertEqual(set(maps[-1].values()),set(range(3)))
                self.assertEqual(len({truth[1-axis] for truth,(axis,_,_) in group}),3)
            self.assertEqual(sum(a != b for a,b in zip(maps,maps[1:])),4)
            self.assertEqual(maps[0],maps[-1])
            self.assertFalse({r[:2] for r,_ in tasks[:-3]} & {r[:2] for r,_ in tasks[-3:]})

    def test_old_responses_and_matched_control(self) -> None:
        for mode in ('memory','joint','fresh','reset'):
            rng = np.random.default_rng(45104)
            a,b = actor(mode),actor(mode,True)
            sealed = []
            for k in range(14):
                for student in (a,b):
                    student.begin(str(k%3))
                for _ in range(8):
                    x = rng.normal(size=(16,3))
                    opt = a.choose(x,list(range(16)))
                    self.assertEqual(opt[:3],b.choose(x,list(range(16)))[:3])
                    if opt[2]:
                        i,j = opt[0]
                        y = int(rng.integers(2))
                        for student in (a,b):
                            student.update(x[j]-x[i],y)
                self.assertIn(len(a.cards),range(2,5))
                sealed.append(a.p.copy())
                for student in (a,b):
                    student.seal()
                    for idx,w in enumerate(sealed):
                        np.testing.assert_allclose(student.recall(idx),w,rtol=0.,atol=1.e-12)
            self.assertEqual(len(a.blocks),3)


class TestReadout(unittest.TestCase):
    def test_zero_start_and_cache_orientations(self) -> None:
        torch.manual_seed(45105)
        torch.set_num_threads(1)
        net = fit.Comparison().eval()
        x = torch.randn(3,3,32,10,10)
        table = encode(net,x)
        for j,permutation in enumerate(fit.SYMMETRY):
            z = x.flatten(-2)[...,permutation].reshape_as(x)
            torch.testing.assert_close(table[:,j],features(net,z),atol=2.e-6,rtol=1.e-5)
        for mode in ('point','pair'):
            out = Difference(mode)(features(net,x))
            torch.testing.assert_close(out,net(x),rtol=0.,atol=0.)

    def test_swap_and_cocycle(self) -> None:
        torch.manual_seed(45106)
        h = torch.randn(3,4,49,10,10,dtype=torch.float64)
        a,b,c = h
        for mode in ('point','pair'):
            head = Difference(mode).double()
            with torch.no_grad():
                head.net[-1].weight.normal_()
            d = head.correction
            torch.testing.assert_close(d(a,b),-d(b,a),rtol=0.,atol=1.e-12)
            self.assertLess(float(d(a,a).detach().abs().max()),1.e-12)
            cycle = float((d(a,b)+d(b,c)+d(c,a)).detach().abs().max())
            if mode == 'point':
                self.assertLess(cycle,1.e-12)
            else:
                self.assertGreater(cycle,1.e-4)


if __name__=='__main__':
    unittest.main()
