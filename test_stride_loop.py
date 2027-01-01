"""Offline checks of E11's trained path. No downloaded weights."""
from types import SimpleNamespace
import unittest

import torch

from mqr.studies.relay_feedback import WIDTH
from mqr.studies.stride_loop import Channel, retain


class Block:
    def __init__(self, zero: torch.Tensor):
        self.zero = zero
        self.calls = 0
        self.x = zero+1

    def forward(self, base, index, dx):
        self.calls += 1
        return self.zero[index]+torch.sin(dx)


class TestChannel(unittest.TestCase):
    def setUp(self) -> None:
        gen = torch.Generator().manual_seed(2103)
        zero = torch.randn(200, WIDTH, generator=gen)
        self.engine = SimpleNamespace(zero=zero, inject=torch.eye(WIDTH), gain=torch.ones(WIDTH),
            proj=torch.eye(WIDTH), event=Block(zero), model=SimpleNamespace(model=None))
        self.model = Channel(1112)
        self.idx = torch.arange(16)
        self.atoms = (2*torch.randint(2, (16, 4), generator=gen)-1).float()
        self.q = self.idx % 4

    def test_conditional_response_and_cut(self) -> None:
        live, pulse = self.model(self.engine, self.idx, self.atoms, self.q, 'live')
        live.sum().backward()
        self.assertGreater(pulse.grad.norm().item(), 0)
        self.assertGreater(self.model.encoder.grad.norm().item(), 0)
        self.assertEqual(self.engine.event.calls, 1)
        for mode in ('local', 'mux', 'cut'):
            result, _ = self.model(self.engine, self.idx, self.atoms, self.q, mode)
            if mode == 'cut':
                torch.testing.assert_close(result, self.atoms @ self.model.direct)
            if mode == 'mux':
                torch.testing.assert_close(result, self.atoms[self.idx, self.q])
        self.assertEqual(self.engine.event.calls, 1)
        self.assertFalse(torch.allclose(live, result))

    def test_blind_and_swap(self) -> None:
        def run(mode, q):
            return self.model(self.engine, self.idx, self.atoms, q, mode)[0]
        rotated = (self.q+1) % 4
        torch.testing.assert_close(run('blind', self.q), run('blind', rotated))
        torch.testing.assert_close(run('swap', self.q), run('live', rotated))

    def test_single_bit_survives_arbitrary_lags(self) -> None:
        for lag in range(65):
            torch.testing.assert_close(retain(torch.tensor([1., 0., -2.4]), lag),
                                       torch.tensor([1., 1., -1.]))
        with self.assertRaises(ValueError):
            retain(torch.ones(3), -1)
        with self.assertRaises(ValueError):
            self.model(self.engine, self.idx+100, self.atoms, self.q, 'live')


if __name__ == '__main__':
    unittest.main()
