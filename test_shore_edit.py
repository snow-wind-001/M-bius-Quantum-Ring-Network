"""Offline E19 tests, no checkpoint or user logs required."""
from __future__ import annotations

import unittest

import torch
from torch import nn

from experiments import shore_edit as study, shore_edit_probe as probe, shore_edit_role as role
from mqr.studies.shore_edit import WindowEdit, amplitude, key, write
from mqr.studies.shore_edit_role import endpoints, ridge
from mqr.studies.sound_lora import Retained


def factors() -> WindowEdit:
    emb = torch.eye(4)
    x = torch.stack([key(emb[:1]), key(emb[1:3])])
    state = write(Retained.begin(x[:0], 2), x, torch.tensor([1, 0]))
    return WindowEdit(state.right.float(), emb[:, :2], 5.)


class WindowTest(unittest.TestCase):
    def test_one_and_two_tokens(self) -> None:
        m = factors()
        emb = torch.eye(4)
        x = emb[torch.tensor([[0, 3], [1, 2], [2, 1]])]
        y, _ = m.read(x, torch.ones(3, 2, dtype=torch.bool))
        torch.testing.assert_close(y, torch.tensor([[0., 1.], [1., 0.], [0., 0.]]))
        self.assertEqual(set(m.state_dict()), {'right', 'left'})
        self.assertFalse(list(m.parameters()))

    def test_padding_and_broken_spans(self) -> None:
        x = torch.eye(4)[[0, 1, 2]][None]
        m = factors()
        for mask in ([[False, False, True]], [[False, True, False]], [[False]*3]):
            self.assertFalse(m.read(x, torch.tensor(mask))[0].any())
        with self.assertRaises(ValueError):
            m.read(x, torch.ones(1, 3))
        with self.assertRaises(ValueError):
            key(torch.eye(4))

    def test_frozen_prior_and_incompatible_update(self) -> None:
        x = torch.eye(4)
        state = write(Retained.begin(x[:0], 3), x[:2], torch.tensor([1, 2]))
        next_state = write(state, x[2:], torch.tensor([0, 0]))
        torch.testing.assert_close(state.right[:, :2], next_state.right[:, :2])
        with self.assertRaises(ValueError):
            write(next_state, x[:1], torch.tensor([0]))

    def test_scope_and_orthogonal_endpoint_choice(self) -> None:
        m = factors()
        x = torch.eye(4)[[0, 3, 1, 2]][None]
        a, b = endpoints(m, x, torch.ones(1, 4, dtype=torch.bool))
        torch.testing.assert_close(a, torch.tensor([[0., 1.]]))
        torch.testing.assert_close(b, torch.tensor([[1., 0.]]))
        z = torch.tensor([[1., 2., 3., 4.]])
        self.assertTrue(torch.equal(m(z, a, torch.tensor([False])), z))
        self.assertEqual(int(m(z, a, torch.tensor([True])).argmax(1)), 1)
        self.assertEqual(int(m(z, b, torch.tensor([True])).argmax(1)), 0)

    def test_transformer_hooks_and_rollback(self) -> None:
        decoder = nn.Module()
        decoder.embed_tokens = nn.Embedding.from_pretrained(torch.eye(4))
        decoder.norm = nn.Identity()
        m = factors()
        tokens = torch.tensor([[0, 3], [0, 3]])
        before = decoder.embed_tokens(tokens)
        active = torch.tensor([True, False])
        with m.attached(decoder, tokens >= 0, active):
            result = decoder.norm(decoder.embed_tokens(tokens))
        self.assertTrue(torch.equal(before[:, 0], result[:, 0]))
        self.assertTrue(torch.equal(before[1], result[1]))
        self.assertEqual(int(result[0, -1].argmax()), 1)
        with self.assertRaises(RuntimeError):
            with m.attached(decoder, tokens >= 0, active):
                decoder.embed_tokens(tokens)
                raise RuntimeError('interrupted')
        self.assertTrue(torch.equal(decoder.norm(decoder.embed_tokens(tokens)), before))
        self.assertFalse(decoder.embed_tokens._forward_hooks)
        self.assertFalse(decoder.norm._forward_pre_hooks)

    def test_gain_against_every_competitor(self) -> None:
        left = torch.eye(3)[:, :2]
        head = torch.cat([torch.eye(3), torch.tensor([[.99, .6, 3.]])])
        gain = amplitude(head, left, torch.tensor([0, 1]))
        editor = WindowEdit(torch.zeros(2, 6), left, gain)
        z = torch.randn(80, 3, generator=torch.Generator().manual_seed(19081))
        y = torch.arange(len(z)) % 2
        out = editor(z, torch.eye(2)[y], torch.ones(len(z), dtype=torch.bool))
        self.assertTrue(torch.equal((out @ head.T).argmax(1), y))
        head[3, 0] = 1.
        with self.assertRaises(ValueError):
            amplitude(head, left, torch.tensor([0, 1]))

    def test_dense_relabel_equals_linear_readout(self) -> None:
        x = torch.eye(32).reshape(8, 4, 32)
        targets = [3, 2, 1, 0, 2, 5, 6, 7]
        data = dict(zip(study.WORDS, targets))
        p = torch.nn.functional.one_hot(torch.tensor(targets), 8).double()
        _, normal, _ = study.fit(dict(zip(study.WORDS, range(8))), x)
        _, adapter, _ = study.fit(data, x)
        torch.testing.assert_close(p.T @ normal.right, adapter.right)


class ProtocolTests(unittest.TestCase):
    def test_request_coverage_and_no_overlap(self) -> None:
        text, spans = study.questions()
        self.assertEqual(len(text), 280)
        self.assertEqual(len(set(text)), 280)
        self.assertEqual(spans['blind_zh'].stop-spans['blind_en'].start, 64)
        self.assertEqual(len(set(role.corpus())), 256)

    def test_direct_scanner_refuses_ambiguous_match(self) -> None:
        table = {(1, 2): 'first', (3,): 'second'}
        self.assertEqual(probe.scan([0, 1, 2], table), 'first')
        self.assertIsNone(probe.scan([1, 2, 3], table))
        self.assertIsNone(probe.scan([2, 1], table))

    def test_unavailable_and_duplicate_addresses(self) -> None:
        items = {w: 1 for w in study.WORDS}
        row = probe.paired([1]*16, items)
        self.assertEqual(row['pairs'], 0)
        outcome = study.scores([1, 2, 3], [1, -1, 0], [1, 0, 3])
        self.assertEqual(outcome, dict(fit=1, real=2, n=2, absent=1, digit=2))

    def test_gate_not_controlled_by_blind_scores(self) -> None:
        example = dict(complete=True, fit=32, dev_en=13, dev_zh=13, old_flips=0,
                       anchor_gap=.01, ordinary=0, check=dict(flips=1, kl=.05))
        self.assertTrue(study.gate(example))
        for name, value in (('complete', False), ('ordinary', 1), ('dev_zh', 12),
                            ('old_flips', 1), ('check', dict(flips=0, kl=.051))):
            self.assertFalse(study.gate({**example, name: value}))

    def test_public_ridge_only_fits_labelled_prefix(self) -> None:
        x = torch.tensor([[1., 0.], [0., 1.], [1., 0.], [0., 1.]])
        labels = torch.tensor([-1, 1])
        self.assertEqual(ridge(x, labels).tolist(), [False, True])
        self.assertEqual(ridge(x.flip(0), labels).tolist(), [False, True])


if __name__ == '__main__':
    unittest.main()
