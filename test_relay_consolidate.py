"""Offline E6 consolidation invariants. Requires neither weights nor CUDA."""
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn

from experiments import relay_consolidate as core
from experiments.relay_consolidate_validate import gate


class Suffix(nn.Module):
    def forward(self, x: torch.Tensor, **_kwargs) -> torch.Tensor:
        return x + 1


class RelayConsolidateTests(unittest.TestCase):
    def test_compact_observations(self) -> None:
        observed = core.compact(np.array([[0, 99, 8, 18]]), 'Which half?')
        self.assertEqual(observed, ['Moves in order: Black A1; White K10; Black J1; White J2. Which half?'])

    def test_full_vocabulary_loss_includes_non_answers(self) -> None:
        x = torch.tensor([[5., 1., 2.], [3., 2., 4.]], requires_grad=True)
        p = torch.tensor([1., 0.])
        loss = core.full_loss(x, [2, 1], p)
        torch.testing.assert_close(loss, nn.functional.cross_entropy(x, torch.tensor([2, 1])))
        loss.backward()
        self.assertTrue((x.grad[:, 0] > 0).all())
        scores = core.grades(x.detach(), [2, 1], np.array([1, -1]))
        self.assertEqual(scores['binary'], .5)
        self.assertEqual(scores['full'], 0.)
        self.assertEqual(scores['ab_top'], .5)

    def test_suffix_reads_whole_sequence_at_last_live(self) -> None:
        x = torch.arange(12, dtype=torch.float32).view(2, 3, 2)
        mask = torch.tensor([[0, 1, 1], [1, 1, 0]])
        trunk = SimpleNamespace(layers=[Suffix() for _ in range(28)], norm=nn.Identity())
        model = SimpleNamespace(model=trunk, lm_head=nn.Identity())
        torch.testing.assert_close(core.replay(model, (x, {}, mask)), x[[0, 1], [2, 1]] + 3)

    def test_conjunctive_gate(self) -> None:
        scores = {f'{fam}-{q}': dict(teacher_binary=.92,
                                      distill={'full': .9}, hard={'full': .85}, frozen={'full': .5})
                  for fam in ['standard', 'H0', 'H1', 'H2'] for q in core.RULES}
        sentinels = dict(distill={'flips': 1, 'mean_kl': .05})
        verdict = gate(scores, sentinels)
        self.assertTrue(verdict['pass_all'])
        self.assertFalse(verdict['deployed'])
        sentinels['distill']['flips'] = 2
        self.assertFalse(gate(scores, sentinels)['pass_all'])
        sentinels['distill']['flips'] = 0
        scores['H2-10']['distill']['full'] = .79
        self.assertFalse(gate(scores, sentinels)['pass_all'])


if __name__ == '__main__':
    unittest.main()
