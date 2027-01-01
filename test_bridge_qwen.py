"""Offline invariants for the middle-layer Qwen bridge. No weights or network required."""
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn

from experiments import bridge_qwen_feedback as trial
from experiments import bridge_qwen_lora as lora


class TinyDecoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([nn.Identity() for _ in range(trial.READ + 1)])
        self.layers[trial.INJECT + 1] = nn.Tanh()
        self.emb = nn.Embedding(10, 8)
        self.seen = []

    def forward(self, input_ids, attention_mask, position_ids, use_cache, return_dict):
        assert not use_cache and return_dict
        x = self.emb(input_ids)
        for i, block in enumerate(self.layers):
            x = block(x)
            if i == trial.INJECT:
                self.seen.append(x.clone())
        return SimpleNamespace(last_hidden_state=x)


def tokenize(texts: list[str], **kwargs) -> dict:
    """The first row uses right padding, the second row left padding."""
    assert len(texts) == 2 and kwargs['padding']
    return dict(input_ids=torch.tensor([[1, 2, 0], [0, 1, 3]]),
                attention_mask=torch.tensor([[1, 1, 0], [0, 1, 1]]))


class QwenFeedbackTests(unittest.TestCase):
    def test_quarter_turn_projection_and_cap(self) -> None:
        p = trial.projection(12, 4)
        torch.testing.assert_close(p.T @ p, torch.eye(4), atol=1e-6, rtol=0)
        x = torch.tensor([[1.] * 12] * 3)
        h = torch.tensor([[0.] * 4, [0.2] * 4, [3.] * 4])
        torch.testing.assert_close(trial.rotate(trial.rotate(h)), -h)
        d = trial.pulse(x, h, p, 0.05)
        torch.testing.assert_close(d.norm(dim=1) / x.norm(dim=1), torch.tensor([0., .02, .05]))
        torch.testing.assert_close(trial.pulse(x, h, p, 0.), torch.zeros_like(x))
        with self.assertRaises(ValueError):
            trial.projection(12, 7)

    def test_hook_position_cleanup_and_future_dependence(self) -> None:
        torch.manual_seed(45)
        model = SimpleNamespace(model=TinyDecoder(), lm_head=nn.Linear(8, 7, bias=False))
        p = trial.projection(8, 4)
        h = torch.ones(2, 4)
        args = model, tokenize, ['a', 'b'], h, p
        off = trial.intervene(*args, 0.)
        on = trial.intervene(*args, .05)
        difference = model.model.seen[1] - model.model.seen[0]
        current = torch.tensor([[False, True, False], [False, False, True]])
        torch.testing.assert_close(difference[current], on['delta'])
        self.assertEqual(int(difference[~current].count_nonzero()), 0)
        self.assertGreater(float((off['u'] - on['u']).norm()), 0)
        self.assertGreater(float((off['logits'] - on['logits']).norm()), 0)
        self.assertFalse(model.model.layers[trial.INJECT]._forward_pre_hooks)
        self.assertFalse(model.model.layers[trial.READ]._forward_hooks)
        # The readout is the only carrier of this intervention across isolated calls.
        states = [trial.update(h, value['u'], p) for value in (off, on, off)]
        future = [trial.intervene(model, tokenize, ['a', 'b'], s, p, .05)['logits']
                  for s in states]
        self.assertGreater(float((states[0] - states[1]).norm()), 1e-6)
        self.assertGreater(float((future[0] - future[1]).norm()), 1e-6)
        torch.testing.assert_close(future[0], future[2], atol=0, rtol=0)

    def test_separate_native_and_full_vocab_changes(self) -> None:
        a = torch.tensor([[3., 1., 0.], [0., 3., 2.]])
        b = torch.tensor([[3., 0., 1.], [0., 1., 3.]])
        changes = trial.compare(a, b, [1, 2])
        self.assertEqual(changes['binary_flips'], 2)
        self.assertEqual(changes['full_flips'], 1)
        self.assertEqual(changes['changed_distribution'], 2)
        self.assertEqual(trial.compare(a, a, [1, 2])['max_abs_logit_difference'], 0.)

    def test_distillation_prompts_and_restore(self) -> None:
        prompt = lora.prompts(np.array([[0, 99, 51, 13]]), 10)[0]
        self.assertEqual(prompt.splitlines(), ['Black plays at A1', 'White plays at K10',
                         'Black plays at B6', 'White plays at D2', lora.QUESTIONS[10]])
        torch.manual_seed(5101)
        linear = nn.Linear(8, 4, bias=False)
        adapter = lora.LoRALinear(linear, rank=4, alpha=8.)
        params = [p for p in adapter.parameters() if p.requires_grad]
        initial = lora.snapshot(params)
        x = torch.randn(4, 8)
        torch.testing.assert_close(adapter(x), linear(x), atol=0, rtol=0)
        adapter(x).sum().backward()
        self.assertGreater(float(adapter.lora_B.grad.norm()), 0)
        with torch.no_grad():
            adapter.lora_B.add_(adapter.lora_B.grad)
        self.assertGreater(float((adapter(x) - linear(x)).detach().norm()), 0)
        lora.restore(params, initial)
        torch.testing.assert_close(adapter(x), linear(x), atol=0, rtol=0)

    def test_admission_requires_consolidation_and_old_floor(self) -> None:
        scores = {str(q): dict(frozen={'accuracy': .84}, hard={'accuracy': .86},
                               distill={'accuracy': .89}) for q in (0, 1, 10, 12, 13, 22)}
        self.assertTrue(lora.admission(scores))
        scores['22']['distill']['accuracy'] = .86
        self.assertFalse(lora.admission(scores))
        scores['22']['distill']['accuracy'] = .89
        scores['13']['distill']['accuracy'] = .78
        self.assertFalse(lora.admission(scores))


if __name__ == '__main__':
    unittest.main()
