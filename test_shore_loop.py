"""CPU-only structural checks for E19's independent writeback experiment."""
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from experiments.shore_loop import Mediator, changed_context, panel_scores


class MediatorTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19191)
        self.net = Mediator([5], 8).double()
        self.text = SimpleNamespace(
            heading=torch.randn(2, 8, dtype=torch.double),
            value=torch.tensor([1., -1.], dtype=torch.double),
            part=SimpleNamespace(x=torch.randn(4, 8, dtype=torch.double)),
            response=lambda q, h: (q + 1)[:, None] * h)
        self.q = torch.arange(4)
        self.ids = torch.zeros_like(self.q)
        self.mail = torch.tensor([[[0, 0, 0], [1, 0, 0], [0, 1, 1], [1, 1, 1]]] * 4)

    def run_path(self, mode, text=None):
        return self.net(text or self.text, self.ids, self.mail, self.ids, self.q, mode)

    def test_no_direct_features_or_scale_leak(self):
        for mode in ('single', 'paired'):
            y, h, path = self.run_path(mode + '_live')
            torch.testing.assert_close(h, h[0].expand_as(h))
            torch.testing.assert_close(path[0], path[0][:1].expand_as(path[0]))
            with torch.no_grad():
                self.net.w[:, 1].fill_(float('nan'))
                self.net.w[:, 4].fill_(float('nan'))
                self.text.part.x[1:] *= 100
            torch.testing.assert_close(y, self.run_path(mode + '_live')[0])
            fixed = self.run_path(mode + '_first')[0]
            torch.testing.assert_close(fixed, fixed[0].expand_as(fixed))
            self.assertEqual(self.run_path(mode + '_zero')[0].count_nonzero(), 0)

    def test_context_only_intervention_and_symmetry(self):
        swap = changed_context(self.text)
        y, h, path = self.run_path('paired_live')
        self.assertGreater(float(y.detach().abs().max()), 1.e-8)
        torch.testing.assert_close(y, -y[self.q ^ 1])
        ys, hs, paths = self.run_path('paired_live', swap)
        torch.testing.assert_close(ys, -y)
        torch.testing.assert_close(hs, h)
        torch.testing.assert_close(paths[0], path[0])
        torch.testing.assert_close(self.run_path('single_tone')[0],
                                   self.run_path('single_live')[0][self.q % 2])
        self.text.response = lambda q, h: 2 * h
        self.assertEqual(self.run_path('paired_live')[0].count_nonzero(), 0)

    def test_gradient_reaches_only_available_path(self):
        for mode in ('single_live', 'paired_live'):
            self.net.zero_grad(set_to_none=True)
            score = self.run_path(mode)[0]
            score[0].backward()
            active = self.net.w.grad[0].norm(dim=1) > 1.e-12
            self.assertEqual(active.tolist(), [True, False, True, True, False])
            self.assertGreater(float(self.net.gain.grad.abs().max()), 1.e-12)

    def test_templates_averaged_within_seed(self):
        exams = dict(extra=[dict(hit=[1., .4]), dict(hit=[.2, .1])], A=dict(hit=[0., .1]))
        p = panel_scores(exams, 'hit')
        np.testing.assert_allclose(p['extra'], [.6, .25])
        np.testing.assert_allclose(p['A'], [0., .1])


if __name__ == '__main__':
    unittest.main()
