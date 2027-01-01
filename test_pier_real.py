"""E35 synthetic checks. CPU only, no access to data or language model."""
import unittest

import numpy as np
import torch

from analysis.pier_real_recode import orient
from analysis.pier_real_replay import compare
from experiments.pier_real_source import FIELDS, allocate
from mqr.studies.pier_real import Questions, canonical, evidence, fit, margin, start, turn


class Native:
    """One-dimensional nonlinear score with a unit derivative at zero."""
    def __init__(self, logits: torch.Tensor):
        self.clean = logits

    def forward(self, ids: torch.Tensor, dx: torch.Tensor) -> torch.Tensor:
        return self.clean[ids] + torch.tanh(dx[:, 0])


def synthetic() -> Questions:
    """Each example has three independent questions and two answer orders."""
    g = torch.Generator().manual_seed(3512)
    clean = torch.randn(12*6, dtype=torch.float64, generator=g)
    index = torch.arange(len(clean)).view(12,3,2)
    ones = torch.ones_like(clean)
    return Questions(Native(clean), ones[:,None], ones, ones, index, canonical(clean[index]))


class TestPierReal(unittest.TestCase):
    def setUp(self) -> None:
        self.q = synthetic()
        self.ids = torch.tensor([[0,1,2,3], [4,5,6,7]])
        self.y = torch.tensor([[0,0,1,1], [0,1,0,1]])

    def test_option_debias(self) -> None:
        data = torch.tensor([[2.,-3.], [1.,2.]])
        torch.testing.assert_close(canonical(data+4), canonical(data))
        torch.testing.assert_close(canonical(data.flip(-1)), -canonical(data))

    def test_rotation_exact_two_writes(self) -> None:
        u, v = self.q.score[:2,0], self.q.score[:2,1]
        h = turn(torch.zeros_like(self.q.score[:2,:2]), u)
        torch.testing.assert_close(turn(h,v), torch.stack([v,u], -1))
        torch.testing.assert_close(turn(h, torch.zeros_like(v)).norm(), h.norm())

    def test_live_and_cut_observe_clean_agent(self) -> None:
        initial = start(2, self.q.score, 'live')
        for mode in ('live', 'cut'):
            path = []
            z = margin(self.q, self.ids, initial.clone().requires_grad_(), mode, path)
            upstream, final = torch.autograd.grad(z.sum(), path, allow_unused=True)
            self.assertEqual(upstream is None, mode == 'cut')
            self.assertGreater(float(final.norm()), 0.)
            if mode == 'live':
                self.assertGreater(float(upstream.norm()), 0.)
            else:
                a,u,_ = self.q.score[self.ids].unbind(-1)
                direct = self.q.ask(self.ids,2,.5*(evidence(a)+evidence(u)))
                torch.testing.assert_close(z,direct)
                self.assertGreater(float((z.detach()-self.q.ask(self.ids,2,.5*evidence(u))).norm()), 0.)

    def test_pulse_is_bounded_and_forward_is_nonlinear(self) -> None:
        request = torch.full(self.ids.shape, 100., dtype=torch.float64)
        shift = self.q.ask(self.ids,1,request)-self.q.score[self.ids,1]
        torch.testing.assert_close(shift, torch.tanh(torch.ones_like(request)))
        torch.testing.assert_close(self.q.ask(self.ids,2,0.*request), self.q.score[self.ids,2])

    def test_each_student_and_paid_prefix_isolated(self) -> None:
        for mode in ('live', 'cut', 'linear'):
            seed = start(2, self.q.score, mode)
            before = seed.clone()
            a, _ = fit(self.q, self.ids[:,:2], self.y[:,:2], seed, mode)
            changed = 1-self.y
            changed[0,:2] = self.y[0,:2]
            b, _ = fit(self.q, self.ids[:,:2], changed[:,:2], seed, mode)
            torch.testing.assert_close(a[0], b[0], atol=1.e-14, rtol=0.)
            self.assertGreater(float((a[1]-b[1]).norm()), 0.)
            torch.testing.assert_close(before, seed)
        with self.assertRaises(ValueError):
            fit(self.q, self.ids, self.y-1, seed, 'live')

    def test_dialogue_and_context_disjoint(self) -> None:
        r = [(FIELDS[0][0], 'X', ('turn', 'one'), None),
             (FIELDS[0][1], 'X', ('turn', 'two'), None),
             (FIELDS[1][1], 'Y', ('turn', 'one'), None),
             (FIELDS[2][1], 'Z', ('turn', 'three'), None)]
        picked = [v for items in allocate(r).values() for v in items]
        self.assertEqual(len(picked), len({item[1] for item in picked}))
        self.assertEqual(len(picked), len({item[2] for item in picked}))
        self.assertTrue(2 <= len(picked) <= 3)

    def test_unknown_code_alignment(self) -> None:
        evidence = np.array([[1.,-1.],[1.,-2.]])
        labels = np.array([[1,0],[1,1]])
        empty = orient(evidence[:,:0],labels[:,:0],evidence,False)
        np.testing.assert_array_equal(empty, np.zeros_like(labels))
        np.testing.assert_array_equal(orient(evidence,labels,evidence,False), [[1,0],[0,0]])
        np.testing.assert_array_equal(orient(evidence,labels,evidence,True), [[1,0],[0,1]])

    def test_replay_fails_for_decision_or_excessive_drift(self) -> None:
        a = dict(grad=.25,right=[1,0],score_hash="old")
        out = compare(a,dict(a,grad=.250001,score_hash="new"))
        self.assertEqual(out['raw_hash_differences'],1)
        with self.assertRaises(ValueError):
            compare(a,dict(a,grad=.28))
        with self.assertRaises(ValueError):
            compare(a,dict(a,right=[0,1]))


if __name__ == '__main__':
    unittest.main()
