"""Offline checks for E22 state dependence, intervention symmetry, gradients and real receipts."""

from __future__ import annotations

import json
import unittest

import numpy as np
import torch

from experiments.fjord_loop import OUT
from experiments.fjord_loop_audit import OUT as AUDIT
from experiments.fjord_loop_budget import OUT as BUDGET
from experiments.delta_loop import digest
from experiments.fjord_loop_stream import PLAN, STRESS, heldout, secret, words
from mqr.studies.fjord_loop import Loop, integrate, quarter


class Toy:
    def __init__(self):
        # Two imperfect but nonidentical language observations per title.
        self.header = torch.tensor([[0.62, 0.92], [-0.51, -0.88]], dtype=torch.double).repeat(6, 1)
        self.cue = torch.tensor([1.0, -1.0, -1.0, 1.0], dtype=torch.double).repeat(6)

    def response(self, row, gate, kind):
        t = gate + 0.05 * gate**3 if kind == 'live' else gate
        return self.cue[row] * t


class FjordTest(unittest.TestCase):
    def test_balance_and_causality(self):
        for seed in (15301, 15308, 15315):
            x, q, label = heldout(seed)
            self.assertEqual(x.shape, (128, 2, 2, 16, 2))
            who, j, k = q.T
            _, goal, hard, location = label.T
            valid = x[..., 0] % 2 == 0
            self.assertEqual(set(valid.sum(-1).ravel()), {1, 8})
            vote = ((1 - 2 * x[..., 1]) * valid).sum(-1) < 0
            a = vote[np.arange(128), 0, who].astype(int)
            dest = a ^ (j % 2) ^ ((j // 2) % 2) ^ secret(seed)
            y = vote[np.arange(128), 1, dest].astype(int) ^ (k % 2) ^ ((k // 2) % 2)
            np.testing.assert_array_equal(y, goal)
            np.testing.assert_array_equal(dest, location)
            other = np.arange(128) ^ 4
            np.testing.assert_array_equal(x, x[other])
            np.testing.assert_array_equal(j ^ 2, j[other])
            np.testing.assert_array_equal(k, k[other])
            np.testing.assert_array_equal(y ^ hard, y[other])
        for a, b in zip(words(PLAN), words(STRESS)):
            self.assertFalse(set(a) & set(b))

    def test_orthogonal_propagation(self):
        v = torch.randn((2, 2, 16, 2), generator=torch.Generator().manual_seed(901), dtype=torch.double)
        self.assertTrue(torch.equal(v, quarter(quarter(quarter(quarter(v))))))
        self.assertTrue(torch.equal(integrate(v), integrate(v, plain=True)))
        with self.assertRaises(ValueError):
            integrate(v[:, :, :15])

    def test_paired_cut_upper_bound_and_student_isolation(self):
        x, q, label = heldout(15302)
        news, cues = torch.tensor(x), torch.tensor(q)
        net = Loop(2).double()
        idx = torch.arange(128) // 64
        with torch.no_grad():
            net.theta[:, 4] = 1.7 if not secret(15302) else -1.7
        logits, states = net(Toy(), idx, news, cues, 'live')
        self.assertTrue(torch.equal(logits > 0, torch.tensor(label[:, 1]).bool()))
        other = torch.arange(128) ^ 4
        blind, _ = net(Toy(), idx, news, cues, 'blind')
        self.assertTrue(torch.equal(blind, blind[other]))
        self.assertTrue(torch.equal(logits, net(Toy(), idx, news, cues, 'plain')[0]))
        grad, bridge = torch.autograd.grad(logits[:64].square().sum(), [net.theta, states['back']])
        self.assertGreater(float(bridge.norm()), 0.0)
        self.assertGreater(float(grad[0, :4].norm()), 0.0)
        self.assertEqual(float(grad[1].norm()), 0.0)
        old = net.theta.detach().clone()
        net.step(grad + 1, torch.tensor([True, False]))
        self.assertTrue(torch.equal(old[1], net.theta[1]))
        self.assertEqual(float(net.history[1].norm()), 0.0)

    def test_end_to_end_derivatives(self):
        x, q, _ = heldout(15303)
        idx = torch.zeros(16, dtype=torch.long)
        args = (Toy(), idx, torch.tensor(x[:16]), torch.tensor(q[:16]), 'live')
        net = Loop(1).double()
        net.theta.data[0, 4] = 0.55

        def value():
            return net(*args)[0].square().mean()

        (grad,) = torch.autograd.grad(value(), net.theta)
        with torch.no_grad():
            for j in range(net.theta.size(1)):
                step = 1.0e-5
                net.theta[0, j] += step
                hi = value()
                net.theta[0, j] -= 2 * step
                lo = value()
                net.theta[0, j] += step
                self.assertAlmostEqual(float(grad[0, j]), float((hi - lo) / (2 * step)), places=8)

    @unittest.skipUnless(AUDIT.exists() and BUDGET.exists(), 'GPU audit records are optional')
    def test_audited_replay(self):
        probe = json.loads(AUDIT.read_text())
        prices = json.loads(BUDGET.read_text())
        for data in (probe, prices):
            self.assertEqual(data['source'], digest(OUT.read_bytes()))
        grad = probe['derivatives']
        a, b = (np.asarray(grad[k]) for k in ('recorded', 'numerical'))
        self.assertEqual(a.shape, (16, 8))
        self.assertLess(np.linalg.norm(a - b) / np.linalg.norm(a), 0.01)
        self.assertEqual(grad['changed'], 0)
        self.assertEqual(prices['diff'], 0)
        good = np.array(prices['curve']) >= 0.8
        self.assertEqual(good.shape, (65, 32))
        np.testing.assert_array_equal(np.maximum.accumulate(good).sum(1), prices['cumulative'])
        np.testing.assert_array_equal(
            np.minimum.accumulate(good[::-1])[::-1].sum(1), prices['sustained']
        )

    @unittest.skipUnless(OUT.exists(), 'Full Qwen run is optional')
    def test_protected_receipts(self):
        runs = json.loads(OUT.read_text())['runs']
        records = runs['live']['train']['rows']
        self.assertEqual(len(records), 64)
        for name, arm in runs.items():
            if 'train' not in arm:
                continue
            for row, live in zip(arm['train']['rows'], records, strict=True):
                self.assertEqual(row['evidence'], live['evidence'])
                self.assertEqual(len(row['bit']), 32)
                for step, y in zip(row['step'], row['evidence']):
                    self.assertTrue(y or step == 0)
        self.assertEqual(runs['live']['new']['decision'], runs['live_plain']['new']['decision'])
        for name in ('blind', 'live_blind'):
            self.assertEqual(set(runs[name]['new']['hard']), {0.5})
            self.assertLessEqual(max(runs[name]['new']['route']), 0.75)
        for row in records:
            for sign, bit, pick in zip(row['evidence'], row['bit'], row['picks'], strict=True):
                self.assertIn(sign, (0, (2 * pick - 1) * (2 * int(bit) - 1)))


if __name__ == '__main__':
    unittest.main()
