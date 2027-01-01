"""Offline CPU tests for differentiable relay mechanics, no checkpoint or downloads."""
from types import SimpleNamespace
import unittest

import torch
from torch.nn import functional as F

from mqr.studies.relay_feedback import advance, EVENT_CAP, FinalKeys, Relay, WIDTH


class DummyEngine:
    """Use a tiny, explicitly differentiable residual response in place of Qwen."""

    def __init__(self):
        rng = torch.Generator().manual_seed(3)
        self.zero = torch.randn(200, WIDTH, generator=rng)
        self.inject = torch.eye(WIDTH)
        self.event = SimpleNamespace(x=self.zero, forward=self.forward)
        self.model = SimpleNamespace(model=None)

    def forward(self, _, ids: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        return self.zero[ids] + delta + .1*delta.tanh()

    def write(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x)


class RelayTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = DummyEngine()
        self.s = Relay(44)
        self.moves = torch.arange(64).reshape(-1, 4)
        self.q = F.normalize(torch.arange(1., 13.), dim=0)

    def test_orthogonal_base(self) -> None:
        init = torch.eye(2*WIDTH)
        rot = advance(init, torch.zeros(2*WIDTH, WIDTH))
        torch.testing.assert_close(rot @ rot.T, init)
        torch.testing.assert_close(rot @ rot, -init)

    def test_frozen_cache_and_last_token_gradient(self) -> None:
        block = torch.arange(24.).reshape(2, 2, 2, 3)
        keys = FinalKeys({10: (block, block + 1)}, torch.tensor([1, 0, 1]))
        x = torch.zeros(3, 2, 1, 3, requires_grad=True)
        k, v = keys.update(x, 2*x, 10, {})
        torch.testing.assert_close(k[0, :, :2], block[1])
        torch.testing.assert_close(k[:, :, -1:], x)
        (k+v).sum().backward()
        torch.testing.assert_close(x.grad, 3*torch.ones_like(x))
        self.assertEqual(block.shape[-2], 2)

    def test_native_loss_can_reach_move_two(self) -> None:
        h, gates, pulses = self.s.events(self.engine, self.moves, "live")
        self.assertEqual(len(gates), 3)
        logits = self.s.score(h, self.q)
        F.softplus(-logits).mean().backward()
        for t, p in enumerate(pulses, 1):
            bound = EVENT_CAP*self.engine.zero[self.moves[:, t]+100*(t % 2)].norm(dim=1)
            self.assertTrue((p.norm(dim=1) <= bound).all())
            self.assertGreater(float(p.grad.norm()), 0.)
        self.assertGreater(float(self.s.mapping.grad.norm()), 0.)
        self.assertGreater(float(self.s.gate.grad.norm()), 0.)

    def test_cut_stops_gradient_and_preserves_ordinary_writes(self) -> None:
        h, _, _ = self.s.events(self.engine, self.moves, "cut")
        muted, _, _ = self.s.events(self.engine, self.moves, "mute")
        torch.testing.assert_close(h, muted)
        self.s.score(h, self.q).sum().backward()
        self.assertIsNone(self.s.mapping.grad)
        self.assertIsNone(self.s.gate.grad)
        self.assertGreater(float(self.s.readout.grad.norm()), 0.)

    def test_later_moves_do_not_reach_earlier_pulses(self) -> None:
        other = self.moves.clone()
        other[:, 3] = (other[:, 3]+17) % 100
        h, _, p = self.s.events(self.engine, self.moves, "live")
        h1, _, p1 = self.s.events(self.engine, other, "live")
        for before, after in zip(p[:2], p1[:2]):
            torch.testing.assert_close(before, after)
        # The fourth pulse uses the current token norm but not its content direction.
        torch.testing.assert_close(F.normalize(p[2]), F.normalize(p1[2]))
        self.assertFalse(torch.equal(h, h1))


if __name__ == "__main__":
    unittest.main()
