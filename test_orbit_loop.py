"""Offline credit, timing, instruction isolation and sparse routing invariants."""
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from experiments.orbit_query import deploy, route
from experiments.orbit_arena import draw
from mqr.studies.orbit_loop import SwitchWriter, WIDTH
from mqr.studies.orbit_state import Encoder
from test_factor_loop import TinyEngine
from test_orbit_state import full_width


class LoopTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = TinyEngine()
        self.words = SimpleNamespace(engine=self.engine, p=torch.eye(WIDTH), g=torch.ones(WIDTH),
                                     events=self.engine.write(self.engine.zero[:100]),
                                     neutral=self.engine.write(self.engine.zero[[34]]))
        self.writer = SwitchWriter(4, 10101)
        self.cue = torch.eye(4).repeat(4, 1)
        self.moves = torch.tensor(draw(20098, 30).moves)

    def test_sparse_rollout_equals_shadow_and_receives_gradient(self) -> None:
        s, pos, bit, pulse = self.writer(self.words, self.cue, self.moves, 'live')
        self.assertTrue((bit.abs() == 1).all())
        self.assertEqual(len(pulse), 48)
        s.sum().backward()
        for grad in (pulse.grad, self.writer.feedback.grad, self.writer.when.grad, self.writer.how.grad):
            self.assertTrue(grad.isfinite().all() and grad.norm() > 0)
        self.writer.eval()
        future, chosen, symbol, effect = self.writer(self.words, self.cue, self.moves, 'live')
        self.assertEqual(len(effect), 16)
        for a, b in ((s, future), (pos, chosen), (bit, symbol)):
            torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_inactive_moves_and_cut(self) -> None:
        self.writer.eval()
        with torch.no_grad():
            self.writer.when.zero_()
        v, k, _, _ = self.writer(self.words, self.cue, self.moves, 'live')
        self.assertEqual(int(k.sum()), 0)
        s, _, _, _ = self.writer(self.words, self.cue, self.moves[:, :12], 'live')
        torch.testing.assert_close(s, v)
        calls = self.engine.calls
        x = self.writer(self.words, self.cue, self.moves, 'cut')[0]
        y = self.writer(self.words, self.cue.flip(0), self.moves, 'cut')[0]
        self.assertEqual(self.engine.calls, calls)
        torch.testing.assert_close(x, y)
        self.assertEqual(x.unique().numel() <= 2, True)

    def test_counterfactual_credit_uses_only_paid_rows(self) -> None:
        votes = np.zeros((18, 3, 4))
        counts = np.zeros(18, int)
        keys = np.eye(18)[[0, 1, 2, 0, 1, 2]+list(range(3, 18))]
        for i in range(3):
            votes[i, i, i+1] = 16
            counts[i] = 16
        for policy in ('nearest', 'cue', 'split'):
            z = route(keys, votes, counts, policy)
            np.testing.assert_array_equal(z[:6], [1, 6, 11]*2)
            votes[3:] += 100
            np.testing.assert_array_equal(z, route(keys, votes, counts, policy))

    def test_clock_rotation_in_physical_coordinates(self) -> None:
        event = np.random.default_rng(901).normal(size=(2, 100, 32))
        enc = Encoder(full_width(), event)
        for delay in range(0, 32, 2):
            moves = draw(15003, delay).moves
            physical = np.zeros((16, 2, 32))
            for t, p in enumerate(moves.T):
                physical = np.stack((-physical[:, 1], physical[:, 0]), 1)
                if t < 4:
                    physical[:, 0] += event[t % 2, p]
            for _ in range(len(moves.T) % 4):
                physical = np.stack((physical[:, 1], -physical[:, 0]), 1)
            state = enc.encode(moves, (0, 1, 2))
            np.testing.assert_array_equal(state.base, physical[:, ::-1])
            for j in range(12):
                v = deploy(enc.book, event, moves, j)
                np.testing.assert_array_equal(v, state.bits[:, j//4, j % 4])


if __name__ == '__main__':
    unittest.main()
