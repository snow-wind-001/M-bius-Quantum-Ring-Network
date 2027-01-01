"""E18 closed-form updates and native deployment checks on CPU, no checkpoints."""
from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from experiments import sound_early, sound_lora, sound_margin, sound_transfer
from mqr.minicpm import LoRALinear
from mqr.studies.sound_lora import Retained, install, residual, row_basis
from mqr.studies.sound_margin import step


class ProjectionTests(unittest.TestCase):
    def test_sequential_increment_and_frozen_anchor(self) -> None:
        rng = torch.Generator().manual_seed(180061)
        x = torch.randn(9, 16, dtype=torch.float64, generator=rng)
        y = torch.randn(6, 3, dtype=torch.float64, generator=rng)
        initial = Retained.begin(x[:3], 3)
        first = initial.proposal(x[3:6], y[:3])
        delta = first.proposal(x[6:], y[3:])
        self.assertFalse(initial.right.any())
        change = delta.right-first.right
        torch.testing.assert_close(x[:6] @ change.T, torch.zeros_like(y), atol=1e-11, rtol=0.)
        torch.testing.assert_close(x[6:] @ change.T, y[3:], atol=1e-11, rtol=0.)
        torch.testing.assert_close(x[3:6] @ delta.right.T, y[:3], atol=1e-11, rtol=0.)
        identity = torch.eye(9, dtype=torch.float64)
        torch.testing.assert_close(delta.basis @ delta.basis.T, identity, atol=1e-11, rtol=0.)

    def test_minimum_norm_on_coordinate_complement(self) -> None:
        x = torch.tensor([[5., 3., 4., 0.]])
        state = Retained.begin(torch.eye(4)[:1], 1)
        next_state = state.proposal(x, torch.tensor([[25.]]))
        torch.testing.assert_close(next_state.right, torch.tensor([[0., 3., 4., 0.]], dtype=torch.float64))
        free = state.proposal(x, torch.tensor([[25.]]), protect=False)
        self.assertGreater(abs(free.right[0, 0].item()), 1.)
        # A protected exact row need not protect a nearby unsaved observation.
        self.assertAlmostEqual(float(next_state.right @ torch.tensor([1., .1, 0., 0.], dtype=torch.float64)), .3)

    def test_reject_conflicting_rows_without_partial_update(self) -> None:
        state = Retained.begin(torch.eye(3)[:1], 1)
        rows = torch.tensor([[0., 1., 0.], [0., 2., 0.]])
        before = deepcopy(state)
        with self.assertRaises(ValueError):
            state.proposal(rows, torch.tensor([[1.], [1.]]))
        with self.assertRaises(ValueError):
            state.proposal(torch.eye(3)[:1], torch.ones(1, 1))
        torch.testing.assert_close(state.right, before.right)
        torch.testing.assert_close(state.basis, before.basis)
        feasible = state.proposal(rows, torch.tensor([[1.], [2.]]))
        self.assertEqual(feasible.basis.shape, (2, 3))
        self.assertIs(state.proposal(rows[:0], torch.empty(0, 1)), state)

    def test_fitted_ill_conditioned_direction_cannot_be_reused(self) -> None:
        x = torch.diag(torch.tensor([1e6, 5e-4], dtype=torch.float64))
        initial = Retained.begin(x[:0], 1)
        target = torch.ones(2, 1, dtype=torch.float64)
        first = initial.proposal(x, target)
        self.assertEqual(first.basis.size(0), 2)
        torch.testing.assert_close(x @ first.right.T, target)
        with self.assertRaises(ValueError):
            first.proposal(torch.tensor([[0., 1.]]), torch.tensor([[2000.]]))
        torch.testing.assert_close(x @ first.right.T, target)

    def test_threshold_identical_in_anchors_and_fit(self) -> None:
        # Equality is excluded by the pinv cutoff. A slightly larger singular
        # value is retained and unavailable to an incompatible later edit.
        x = torch.diag(torch.tensor([1e6, 1.01e-4, 1e-4], dtype=torch.float64))
        state = Retained.begin(x, 1)
        self.assertEqual(state.basis.shape, (2, 3))
        fresh = Retained.begin(x[:0], 1)
        solved = fresh.proposal(x, torch.tensor([[1.], [1.], [0.]]))
        torch.testing.assert_close(state.basis, solved.basis)
        self.assertAlmostEqual(state.remainder_bound, 1e-4)
        with self.assertRaises(ValueError):
            fresh.proposal(x, torch.ones(3, 1))

    def test_truncated_tail_cannot_be_amplified_or_accumulate(self) -> None:
        anchor = torch.tensor([[5e-10, 5e-10]], dtype=torch.float64)
        state = Retained.begin(anchor, 1)
        self.assertEqual(state.basis.shape, (0, 2))
        with self.assertRaisesRegex(ValueError, 'coefficient drift'):
            state.proposal(torch.eye(2)[:1], torch.tensor([[3000.]]))
        first = state.proposal(torch.eye(2)[:1], torch.tensor([[900.]]))
        self.assertGreater(first.drift_bound, 0.)
        self.assertLessEqual(float((anchor @ first.right.T).abs().max()), first.drift_bound)
        # Two individually small steps exceed the cumulative conservative bound.
        with self.assertRaisesRegex(ValueError, 'coefficient drift'):
            first.proposal(torch.eye(2)[1:], torch.tensor([[900.]]))
        next_state = first.proposal(torch.eye(2)[1:], torch.tensor([[200.]]))
        self.assertLessEqual(next_state.drift_bound, 1e-6)
        self.assertLessEqual(float((anchor @ next_state.right.T).abs().max()), next_state.drift_bound)

    def test_unrepresentable_increment_cannot_be_accepted(self) -> None:
        state = Retained.begin(torch.empty(0, 1), 1)
        huge = state.proposal(torch.ones(1, 1), torch.tensor([[1e20]]), protect=False)
        with self.assertRaises(ValueError):
            huge.proposal(torch.ones(1, 1), torch.ones(1, 1), protect=False)

    def test_rank_filter_and_bad_input(self) -> None:
        self.assertEqual(row_basis(torch.empty(0, 4)).shape, (0, 4))
        self.assertEqual(row_basis(torch.zeros(2, 4)).shape, (0, 4))
        self.assertEqual(row_basis(torch.diag(torch.tensor([1., 1e-11]))).shape, (1, 2))
        for x, rank in ((torch.ones(3), 1), (torch.eye(2), 0), (torch.full((1, 3), torch.inf), 1)):
            with self.assertRaises(ValueError):
                Retained.begin(x, rank)
        state = Retained.begin(torch.eye(2), 2)
        with self.assertRaises(ValueError):
            state.proposal(torch.eye(2), torch.zeros(2, 1))
        with self.assertRaises(ValueError):
            state.proposal(torch.eye(2), torch.full((2, 2), torch.nan))


class MarginTests(unittest.TestCase):
    def test_vocabulary_gap_and_minimality(self) -> None:
        rng = torch.Generator().manual_seed(180062)
        raw = torch.randn(13, 29, generator=rng, dtype=torch.float64)
        direction = torch.randn(raw.shape, generator=rng, dtype=torch.float64)
        targets = torch.arange(13)*2
        direction[torch.arange(13), targets] = direction.amax(1)+.4
        margins = torch.linspace(.1, 2., 13, dtype=torch.float64)
        scales = step(raw, direction, targets, margins)
        for i, target in enumerate(targets.tolist()):
            expected = max([0.] + [float((raw[i, j]-raw[i, target]+margins[i]) /
                                          (direction[i, target]-direction[i, j]))
                                    for j in range(29) if j != target])
            self.assertAlmostEqual(float(scales[i]), expected, places=12)
            logits = raw[i]+scales[i]*direction[i]
            gap = logits[target]-max(x for j, x in enumerate(logits) if j != target)
            self.assertGreaterEqual(float(gap)+1e-12, float(margins[i]))
            if expected > 0:
                self.assertAlmostEqual(float(gap), float(margins[i]), places=12)

    def test_noop_strict_exposure_and_bad_margin(self) -> None:
        raw, y = torch.tensor([[9., 2., 1.]]), torch.tensor([0])
        self.assertEqual(float(step(raw, raw, y, torch.tensor([1.]))), 0.)
        for response in (torch.ones_like(raw), -raw):
            with self.assertRaises(ValueError):
                step(raw, response, y, torch.ones(1))
        for m in (0., float('nan'), -1.):
            with self.assertRaises(ValueError):
                step(raw, raw, y, torch.tensor([m]))

    def test_margin_before_positive_shared_scale(self) -> None:
        # The numerator gap is exactly two. A larger post-edit RMS shrinks
        # the gap while keeping the identity of the winning token.
        x = torch.tensor([[0., 1.]])
        response = torch.tensor([[1., .99]])
        alpha = step(x, response, torch.tensor([0]), torch.tensor([2.]))
        result = x + alpha[:, None]*response
        self.assertAlmostEqual(float(result[0, 0]-result[0, 1]), 2., places=4)
        logits = result / result.square().mean().sqrt()
        self.assertEqual(logits.argmax().item(), 0)
        self.assertLess(float(logits[0, 0]-logits[0, 1]), .01)


class NativeTests(unittest.TestCase):
    def test_real_lora_adapter_batches_and_rollback(self) -> None:
        rng = torch.Generator().manual_seed(180063)
        mlp = nn.Module()
        base = nn.Linear(11, 7, bias=True).eval().requires_grad_(False)
        mlp.down_proj = base
        right = torch.randn(3, 11, generator=rng).double()
        left = torch.randn(7, 3, generator=rng)
        x = torch.randn(2, 5, 11, generator=rng)
        before = base(x)
        original = install(mlp, right, left)
        self.assertIs(original, base)
        self.assertIsInstance(mlp.down_proj, LoRALinear)
        self.assertEqual(mlp.down_proj.scaling, 1.)
        self.assertFalse(mlp.down_proj.training)
        self.assertFalse(any(p.requires_grad for p in mlp.parameters()))
        torch.testing.assert_close(mlp.down_proj(x), residual(x, before, right, left), atol=1e-6, rtol=1e-5)
        with self.assertRaises(ValueError):
            install(mlp, right, left)
        mlp.down_proj = original
        torch.testing.assert_close(mlp.down_proj(x), before, atol=0., rtol=0.)
        with self.assertRaises(ValueError):
            install(mlp, right, torch.full_like(left, torch.nan))
        self.assertIs(mlp.down_proj, base)

    def test_engine_restores_layer_on_native_failure(self) -> None:
        engine = sound_lora.Engine.__new__(sound_lora.Engine)
        layer = nn.Linear(4, 3, bias=False).requires_grad_(False)
        engine.mlp = SimpleNamespace(down_proj=layer)
        engine.left = torch.zeros(3, 2)
        engine.model = engine.tokenizer = None
        state = Retained.begin(torch.zeros(1, 4), 2)
        with patch.object(sound_lora, 'inputs', side_effect=RuntimeError('forced failure')):
            with self.assertRaises(RuntimeError):
                engine.verify_native(state, torch.zeros(1))
        self.assertIs(engine.mlp.down_proj, layer)

    def test_relative_training_with_full_nondigit_competitor(self) -> None:
        class Norm(nn.Module):
            weight = torch.ones(9)

            def forward(self, x):
                return x/(x.square().mean(-1, keepdim=True)+1e-6).sqrt()

        engine = sound_margin.Relative.__new__(sound_margin.Relative)
        engine.device = 'cpu'
        engine.x = torch.eye(128)
        engine.z = torch.zeros(128, 9)
        engine.z[:, 8] = 1.
        engine.digits = list(range(8))
        engine.norm = Norm()
        engine.head = nn.Linear(9, 10, bias=False).requires_grad_(False)
        engine.head.weight[:9].copy_(torch.eye(9))
        engine.head.weight[9].zero_()
        engine.head.weight[9, [0, 8]] = torch.tensor([.99, 3.])
        engine.left = torch.eye(9)[:, :8]
        engine.zero = Retained.begin(engine.x[80:96], 8)
        data = dict(zip(sound_lora.WORDS, range(8)))
        result, old, ref = engine.train(data, 'protected')
        scores = engine.scores(result, slice(None))
        self.assertEqual(scores[:32].argmax(1).tolist(), list(range(8))*4)
        torch.testing.assert_close(scores[old].argmax(1), ref)
        torch.testing.assert_close(scores[80:96], engine.scores(engine.zero, slice(80, 96)))
        self.assertEqual(scores[32:48].argmax(1).tolist(), [9]*16)
        permuted, _, _ = engine.train(data, 'permuted')
        self.assertEqual(engine.scores(permuted, slice(8)).argmax(1).tolist(), [1, 2, 3, 4, 5, 6, 7, 0])


class ProtocolTests(unittest.TestCase):
    def test_gate_and_blind_behavior_are_separate(self) -> None:
        row = dict(known=8, fit=32, dev=13, old_flips=0, anchor_gap=.01, check=dict(flips=1, kl=.05))
        self.assertTrue(sound_lora.gate(row))
        for key, bad in (('known', 7), ('fit', 31), ('dev', 12), ('old_flips', 1), ('anchor_gap', .011),
                         ('check', dict(flips=2, kl=.01)), ('check', dict(flips=0, kl=.051))):
            self.assertFalse(sound_lora.gate({**row, key: bad}))
        before = torch.tensor([[3., 1.], [2., 1.]])
        after = torch.tensor([[3., 1.], [1., 2.]])
        behavior = sound_lora.behavior(before, after)
        self.assertEqual(behavior['flips'], 1)
        self.assertGreater(behavior['kl'], 0.)

    def test_early_single_and_two_piece_dictionary(self) -> None:
        # Two distinct names. The second has a prefix
        # slot which must be replaced by space, not by another digit token.
        ids = [[1, 4, 2], [1, 5, 6, 2]]
        spans = [[1], [1, 2]]
        tok = SimpleNamespace(pad_token_id=0, encode=lambda text, **_: [3] if text == ' ' else [1, 2])
        engine = SimpleNamespace(model=None, tokenizer=tok, device='cpu', digits=list(range(7, 15)))

        def synthetic_first(model, rows, pad):
            width = max(map(len, rows))
            token = torch.tensor([row+[pad]*(width-len(row)) for row in rows])
            x = torch.nn.functional.one_hot(token, 16).float()
            z = torch.stack([token, token**2], dim=-1).float()
            return x, z, token != pad

        with patch.object(sound_early, 'encoded_forms', return_value=(ids, spans)), \
                patch.object(sound_early, 'first', side_effect=synthetic_first), \
                patch.object(sound_early, 'chat', side_effect=lambda _, s: s):
            right, effects, groups, _ = sound_early.dictionary(engine)
        self.assertEqual(set(groups), {(0, 0), (1, 1), (1, 0)})
        self.assertFalse(right[:, [1, 2]].any())
        for i, digit in enumerate(engine.digits):
            for src, dst in ((4, digit), (5, 3), (6, digit)):
                actual = effects[i] @ right[:, src]
                expected = torch.tensor([dst-src, dst**2-src**2], dtype=torch.float32)
                torch.testing.assert_close(actual, expected)

    def test_direct_actions_report_invalid_native_tokens(self) -> None:
        scores = torch.tensor([[3., 1., 9.], [1., 4., 0.], [2., 1., 0.], [2., 1., 0.]])
        out = sound_transfer.actions(scores, [0, 1, 1, 0], [0, 1])
        self.assertEqual(out, dict(full=2, valid=3, choice=3, paired=1))

    def test_transfer_input_pair_and_template_splits(self) -> None:
        ordinary, digits, labels = sound_transfer.prompts(sound_lora.SEEDS[0])
        self.assertEqual(len(ordinary), 16)
        for i, word in enumerate(sound_lora.WORDS):
            self.assertEqual(labels[2*i]+labels[2*i+1], 1)
            self.assertIn(word, ordinary[2*i])
            self.assertNotIn(word, digits[2*i])
        self.assertEqual(len(sound_lora.texts()), 128)
        self.assertEqual(len(set(sound_lora.texts())), 128)
        self.assertEqual(len(set(sound_early.EXTRA+sound_early.NEG)), 9)
        self.assertEqual(sound_lora.index([3, 4], 4, 6), [35, 36, 43, 44])


if __name__ == '__main__':
    unittest.main()
