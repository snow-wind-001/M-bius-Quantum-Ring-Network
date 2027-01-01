"""Offline MiniCPM bridge tests using small local tensors, no model download."""
import unittest

import numpy as np
import torch
from torch import nn

from experiments import bridge_minicpm as bridge


class TinyNorm(nn.Module):
    def __init__(self, gain: torch.Tensor, eps: float) -> None:
        super().__init__()
        self.gain = gain
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.gain * x / torch.sqrt(x.square().mean(-1, keepdim=True) + self.eps)


class BridgeTests(unittest.TestCase):
    def test_coordinate_order(self) -> None:
        self.assertEqual(len(set(bridge.EVENT_TEXT)), 200)
        for idx, prompt in [(0, 'Black plays at A1'), (8, 'Black plays at J1'),
                            (99, 'Black plays at K10'), (102, 'White plays at C1')]:
            self.assertEqual(bridge.EVENT_TEXT[idx], prompt)

    def test_last_live_both_padding_sides(self) -> None:
        x = torch.arange(2 * 4 * 3).view(2, 4, 3)
        mask = torch.tensor([[0, 0, 1, 1], [1, 1, 1, 0]])
        torch.testing.assert_close(bridge.last_live(x, mask), x[[0, 1], [3, 2]])
        with self.assertRaises(ValueError):
            bridge.last_live(x, torch.zeros_like(mask))

    def test_pair_context_check(self) -> None:
        class Tokenizer:
            def encode(self, text, add_special_tokens=True):
                table = {' A': [1], ' B': [2], 'A': [3], 'B': [4], '?': [5],
                         '? A': [6], '? B': [5, 2], '?A': [5, 3], '?B': [5, 4]}
                return table[text]
        forms, ids = bridge.token_pair(Tokenizer(), ['?'])
        self.assertEqual(forms, ['A', 'B'])
        np.testing.assert_array_equal(ids, [3, 4])

    def test_score_full_vocab_and_numerator(self) -> None:
        h = torch.tensor([[2., 1., 4.], [-1., 3., 1.]], dtype=torch.float64)
        g = torch.tensor([0.5, 2., 1.], dtype=torch.float64)
        w = torch.tensor([[0., 0., 4.], [1., 2., 0.], [-1., 0., 0.]], dtype=torch.float64)
        eps = 1e-6
        ids = np.array([2, 1])
        v = bridge.numerator_vector(w, g, ids)
        q, s = np.array([0, 1, 0]), np.array([0., 40., -50.])
        rows = bridge.score_rows(h, v, TinyNorm(g, eps), w, ids, eps, q, s, 2)
        z = h.numpy()[q] + np.outer(s, v.numpy()) / float(v.dot(v))
        full = ((z * g.numpy()) / np.sqrt(np.mean(z ** 2, axis=1, keepdims=True) + eps)) @ w.numpy().T
        probs = np.exp(full - full.max(1, keepdims=True))
        probs /= probs.sum(1, keepdims=True)
        np.testing.assert_array_equal(rows['native'], full[:, ids].argmax(1))
        np.testing.assert_array_equal(rows['argmax'], full.argmax(1))
        np.testing.assert_array_equal(rows['is_ab'], np.isin(full.argmax(1), ids))
        np.testing.assert_allclose(rows['mass'], probs[:, ids].sum(1), rtol=1e-12)
        np.testing.assert_allclose(rows['delta'], full[:, 2] - full[:, 1], atol=1e-12)
        self.assertFalse(rows['is_ab'][0])
        self.assertLess(rows['audit']['max_abs_delta_error'], 1e-12)
        self.assertEqual(rows['audit']['native_vs_analytic_disagreements'], 0)

    def test_no_broadcasting_or_negative_index(self) -> None:
        for q, s in [([-1], [0]), ([2], [0]), ([1.], [0]), ([1], [np.nan]),
                     ([1], [[0]]), ([1], [0, 1]), ([], [])]:
            with self.assertRaises(ValueError):
                bridge.validate_shifts(np.asarray(q), np.asarray(s), 2)


if __name__ == '__main__':
    unittest.main()
