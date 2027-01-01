"""Offline E24 fold-target tests. No language model or network access."""

from __future__ import annotations

import json
import unittest
from hashlib import sha256

import torch

from experiments.lagoon_fold import eligible
from experiments.lagoon_rescue import PLAN, RESULT, ORIGINAL, corrected, native_step, ridge
from experiments.lagoon_rescue_audit import AUDIT
from mqr.studies.sound_lora import Retained


class RescueTests(unittest.TestCase):
    def test_joint_minimum_norm_and_carry(self):
        generator = torch.Generator().manual_seed(24031)
        features = torch.randn(19, 26, dtype=torch.double, generator=generator)
        x, y = features[3:], torch.randn(16, 3, dtype=torch.double, generator=generator)
        base = Retained.begin(features[:3], 3)
        first = corrected(base, x[:8], y[:8])
        final = corrected(first, x[8:], y[8:])
        full = base.proposal(x, y)
        torch.testing.assert_close(full.right, final.right, atol=1.0e-10, rtol=0.0)
        torch.testing.assert_close(x @ final.right.T, y, atol=1.0e-10, rtol=0.0)
        # If the previous projection is not removed, the second batch inherits it.
        additive = first.proposal(x[8:], y[8:])
        torch.testing.assert_close(x[8:] @ additive.right.T - y[8:], x[8:] @ first.right.T)
        self.assertGreater((x[8:] @ additive.right.T - y[8:]).norm().item(), 0.1)
        for s in (final, ridge(base, x, y)):
            self.assertLess(float((features[:3] @ s.right.T).abs().max()), 1.0e-9)

    def test_competitor_slope(self):
        # A larger initial competitor gap does not imply a larger final constraint.
        gap = torch.tensor([[0.0, 2.0, 1.0]])
        direction = torch.tensor([[torch.inf, 2.0, 0.01]])
        rms = torch.tensor([1.5])
        amount = native_step(gap, direction, rms)
        self.assertAlmostEqual(float(amount), 165.0, places=4)
        self.assertTrue(((amount / rms)[:, None] * direction - gap >= 0.09999).all())
        with self.assertRaises(ValueError):
            native_step(gap, -direction, rms)

    def test_unchanged_acceptance(self):
        board = dict(known=10, fit=20, dev=9, check={'flips': 1, 'kl': 0.05})
        self.assertTrue(eligible(board))
        self.assertFalse(eligible(dict(board, fit=19)))
        self.assertFalse(eligible(dict(board, dev=8)))
        self.assertFalse(eligible(dict(board, check={'flips': 2, 'kl': 0.05})))
        self.assertFalse(eligible(dict(board, check={'flips': 1, 'kl': 0.051})))

    @unittest.skipUnless(RESULT.exists() and AUDIT.exists(), 'Optional GPU measurements missing')
    def test_frozen_fits_and_replay(self):
        obs = json.loads(RESULT.read_text())
        for p in (PLAN, ORIGINAL):
            self.assertEqual(obs['inputs'][p.name], sha256(p.read_bytes()).hexdigest())
        for person in obs['rows'].values():
            for r in person['margin']['curve']:
                self.assertEqual(r['fit'], 2 * r['known'])
            for branch in person.values():
                for r in branch['curve']:
                    self.assertEqual(r['pass_gate'], eligible(r))
                    self.assertFalse(r['safe'] and not r['pass_gate'])
        audit = json.loads(AUDIT.read_text())
        self.assertEqual(audit['source'], sha256(RESULT.read_bytes()).hexdigest())
        self.assertEqual(audit['failure_prediction_errors'], 0)
        self.assertEqual(audit['native']['changes'], 0)
        self.assertLess(audit['joint_max_error'], 1.0e-8)
        self.assertGreater(audit['actual_min_margin'], 0.0)


if __name__ == '__main__':
    unittest.main()
