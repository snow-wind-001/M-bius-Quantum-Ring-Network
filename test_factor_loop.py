"""Offline tests of the E8 bottleneck, counterfactuals and signed orthogonal transport."""
from __future__ import annotations

from itertools import product
import json
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from experiments import factor_loop as study
from mqr.studies.factor_loop import (
    ARMS, CAP, WIDTH, Dictionary, Writer, board_of, commit, material, quantize, target,
)


class TinyEngine:
    """No actual model in unit tests. Expose a nonlinear cached residual path."""

    def __init__(self):
        rng = torch.Generator().manual_seed(217)
        self.zero = torch.randn(200, WIDTH, generator=rng)
        self.inject = torch.eye(WIDTH)
        self.event = SimpleNamespace(x=self.zero, forward=self.run)
        self.model = SimpleNamespace(model=None)
        self.calls = 0

    def run(self, model, ids, pulse):
        self.calls += 1
        return self.zero[ids]+.5*pulse+torch.tanh(self.zero[ids]*pulse)

    @staticmethod
    def write(x):
        return F.normalize(x)


class TaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.batches, cls.test = material(8100)

    def test_split_and_factorial_balance(self) -> None:
        self.assertEqual(len(self.batches), 32)
        self.assertEqual(self.test.shape, (48, 18))
        tuples = [set(map(tuple, np.vstack(self.batches[t:t+8]))) for t in range(0, 32, 8)]
        self.assertEqual(len(tuples[0]), 128)
        self.assertTrue(all(rows == tuples[0] for rows in tuples))
        self.assertFalse({row[1] for row in tuples[0]} & set(self.test[:, 1]))
        for panel in [*self.batches, self.test]:
            b, w = panel[:, :2].T
            code = 4*(b == 0)+2*(w >= 50)+(w % 10 >= 5)
            np.testing.assert_array_equal(np.bincount(code), len(panel)//8)
            np.testing.assert_array_equal(commit(panel, target(panel)), True)
            np.testing.assert_array_equal(commit(panel, -target(panel)), False)

    def test_terminal_boards_masks_and_suffix_cannot_distinguish_order(self) -> None:
        groups = {}
        for row, y in zip(self.test, target(self.test)):
            b = board_of(row)
            key = (b.position_key(), tuple(b.legal_moves()), tuple(row[4:]))
            groups.setdefault(key, []).append(int(y))
        self.assertEqual(len(groups), 12)
        for y in groups.values():
            self.assertEqual(sorted(y), [-1, -1, 1, 1])
        actual = np.array([target(np.array([[b, w]]))[0]
                           for b, w in product((0, 99), (13, 16, 63, 66))])
        np.testing.assert_array_equal(actual, [-1, -1, 1, 1, -1, 1, -1, 1])

    def test_blind_binary_upper_bound_and_two_bit_witness(self) -> None:
        # Every possible binary code for the four quadrants and every two-context decoder.
        domain = np.array(list(product((0, 1), repeat=2)))
        values = []
        for encoder in product((0, 1), repeat=4):
            for decoder in product((0, 1), repeat=4):
                pred = np.array(decoder).reshape(2, 2)[:, list(encoder)].T
                values.append((pred == domain).mean())
        self.assertEqual(max(values), .75)
        np.testing.assert_array_equal(np.array([row[c] for row in domain for c in (0, 1)]),
                                      domain.ravel())


class BottleneckTests(unittest.TestCase):
    def setUp(self) -> None:
        self.m = Writer(11)
        self.engine = TinyEngine()
        self.bank = Dictionary(self.engine)
        self.rows = torch.tensor([[b, w, 99-b, 99-w] for w in (12, 17, 82, 87)
                                  for b in (0, 99)])

    def test_quantizer_has_no_continuous_forward_channel(self) -> None:
        z = torch.linspace(-10., 10., 201, requires_grad=True)
        hard = quantize(z)
        self.assertTrue(torch.all(hard.abs() == 1))
        hard.sum().backward()
        torch.testing.assert_close(z.grad, 1-z.detach().tanh().square())

    def test_context_controls_pulse_and_not_suffix(self) -> None:
        before, bits, pulse = self.m(self.bank, self.rows, 'live')
        self.assertEqual(self.engine.calls, 1)
        self.assertTrue(torch.all((pulse[::2]-pulse[1::2]).norm(dim=1) > 0))
        self.assertTrue(torch.all(bits[:, 0] == bits[:, 1]))
        bound = CAP*self.engine.event.x[self.rows[:, 1]+100].norm(dim=1)
        torch.testing.assert_close(pulse.norm(dim=1), bound)
        changed = torch.cat((self.rows, torch.zeros((8, 14), dtype=torch.long)), dim=1)
        changed[:, 2:] = 3
        after, moved, later = self.m(self.bank, changed, 'live')
        torch.testing.assert_close(before, after)
        torch.testing.assert_close(moved, bits)
        torch.testing.assert_close(later, pulse)
        before.sum().backward()
        self.assertGreater(float(pulse.grad.norm()), 0.)
        self.assertGreater(float(self.m.feedback.grad.norm()), 0.)

    def test_cut_and_swap_are_causal_interventions(self) -> None:
        _, _, live = self.m(self.bank, self.rows, 'live')
        _, _, swap = self.m(self.bank, self.rows, 'swap')
        torch.testing.assert_close(live[::2], swap[1::2])
        for arm in ('blind', 'constant', 'cut', 'wide'):
            _, bits, pulse = self.m(self.bank, self.rows, arm)
            torch.testing.assert_close(bits[::2], bits[1::2])
            torch.testing.assert_close(pulse[::2], pulse[1::2])
            if arm == 'cut':
                self.assertTrue(torch.all(pulse == 0))
        original = self.engine.calls
        self.m(self.bank, self.rows, 'local')
        self.assertEqual(self.engine.calls, original)


class AuditTests(unittest.TestCase):
    def test_optional_gpu_record_regrades_offline(self) -> None:
        path = study.RESULTS/'factor_loop.json'
        if not path.exists():
            self.skipTest('Optional GPU results not installed')
        record = json.loads(path.read_text())
        self.assertEqual(record['plan_sha256'], study.LOCK)
        self.assertEqual(record['seeds'], list(study.SEEDS))
        self.assertEqual(study.summary(record['rows']), record['summary'])
        for row in record['rows']:
            test = np.asarray(row['test_rows'])
            y = target(test)
            self.assertFalse(set(test[:, 1]) & {e[1] for e in row['train_rows']})
            # A student's decoder is held fixed for the live-arm interventions.
            # Given the same question, context and emitted symbol it must act identically.
            decoder = {}
            for name, arm in row['arms'].items():
                s = arm['test']
                self.assertEqual(s['hits'], int(np.sum(y == s['actions'])))
                ids = np.array(record['tokens'])[(y < 0).astype(int)]
                self.assertEqual(s['exact_hits'], int(np.sum(ids == s['winners'])))
                if name in ('live', 'cut', 'constant', 'swap'):
                    for b, (z, other), action, winner in zip(test[:, 0], s['bits'],
                                                            s['actions'], s['winners']):
                        self.assertEqual(z, other)
                        key = (int(b), z)
                        self.assertEqual(decoder.setdefault(key, (action, winner)), (action, winner))
                if name in ('cut', 'blind', 'constant'):
                    self.assertLessEqual(s['forced'], .75)
                    self.assertEqual(s['changed_code'], 0)
                if name in ARMS:
                    self.assertEqual(len(arm['trace']), 32)


if __name__ == '__main__':
    unittest.main()
