"""CPU tests for the public bit table and the serial Qwen replay, without model weights."""

from __future__ import annotations

import itertools
import json
import unittest
from hashlib import sha256
from unittest.mock import patch

import numpy as np
import torch

from experiments.inlet_loop import ALPHA, SELECTED
from experiments.inlet_loop_audit import OUT as AUDIT, PLAN, summary, wording
from experiments.inlet_loop_trace import OUT as TRACE, SOURCE, follow
from mqr.studies.inlet_loop import Live, PAIRS, TABLE, load


class Block:
    """Mock the input-independent logit bias and an odd nonlinear decoder residual."""

    def __init__(self):
        self.axis = torch.zeros(2)
        self.endpoints = torch.tensor([[1.0, 7.0]])

    def pulse(self, rows: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return 4 + 2 * t + t**3


class Model:
    def __init__(self, *args, **kwargs):
        self.totals = []

    def prepare(self, texts, style):
        self.totals.append(dict(prompts=2, tokens=8, kv=120))
        return Block()


class History:
    def __init__(self):
        self.calls = []

    def score(self, text, bit, mode='live'):
        self.calls.append((text, bit))
        return (2 * bit - 1) * (-1 if text == 'negative' else 1)


class InletTest(unittest.TestCase):
    def test_table_matches_frozen_model_observations(self):
        public = load()
        measured = json.loads(TABLE.read_text())
        texts = wording()['official']
        self.assertEqual(len(public), len(PAIRS) * 2)
        self.assertEqual(set(public), set(texts))
        self.assertEqual(ALPHA, measured['levels'])
        self.assertEqual(set(SELECTED), set(map(int, measured['raw'])))
        for i, t in enumerate(texts):
            rows = public[t]
            self.assertEqual(rows['cut'], [0.0, 0.0])
            for k in ('live', 'direct'):
                self.assertEqual(rows[k][0], -rows[k][1])
                self.assertTrue(all(np.isfinite(rows[k])))
            raw = measured['raw'].values()
            expected = np.mean([0.5 * (v['scores'][i][5] - v['scores'][i][1]) for v in raw])
            self.assertAlmostEqual(rows['live'][1], expected, places=10)
            expected = np.mean([0.5 * (v['native'][i][1] - v['native'][i][0]) for v in raw])
            self.assertAlmostEqual(rows['direct'][1], expected, places=10)

    @patch('experiments.inlet_loop.Qwen', Model)
    def test_live_api_uses_measured_contexts_and_bounded_prefix_cache(self):
        backend = Live(device='cpu', capacity=1)
        first = 'A user-provided arbitrary command.'
        second = 'Another free-text command.'
        self.assertAlmostEqual(backend.score(first, 1), 2 * ALPHA + ALPHA**3, places=6)
        self.assertAlmostEqual(backend.score(first, 0), -2 * ALPHA - ALPHA**3, places=6)
        self.assertEqual(backend.stats['decoder_rows'], 8)
        self.assertEqual(backend.stats['cache_hits'], 1)
        self.assertEqual(backend[second]['direct'], [-3.0, 3.0])
        self.assertEqual(backend.stats['prefix_bytes'], 240)
        self.assertEqual(backend.stats['encoded_prompts'], 8)
        self.assertEqual(backend.score(first, 0, 'cut'), 0.0)
        self.assertEqual(backend.stats['encoded_prompts'], 12)
        backend.clear()
        self.assertEqual(backend.stats['prefix_bytes'], 0)
        self.assertEqual(len(backend._active), 0)
        with self.assertRaises(ValueError):
            backend.score(first, -1)
        with self.assertRaises(ValueError):
            backend.score(first, 0, 'invalid')
        with self.assertRaises(ValueError):
            backend.score('', 0)

    def test_actual_chain_with_selected_address_only(self):
        for x in itertools.product((0, 1), repeat=3):
            for w in itertools.product((1, -1), repeat=2):
                model = History()
                keep_first = 'positive'
                flip_second = 'negative'
                result = follow(model, keep_first, flip_second, x, w)
                route = x[2] ^ int(w[0] < 0)
                expected = x[route] ^ int(w[1] > 0)
                self.assertEqual((result['route'], result['action']), (route, expected))
                self.assertEqual(model.calls, [(keep_first, x[2]), (flip_second, x[route])])

    def test_interventions(self):
        audit = json.loads(AUDIT.read_text())
        self.assertEqual(audit['source'], sha256(TABLE.read_bytes()).hexdigest())
        self.assertEqual(audit['plan'], sha256(PLAN.read_bytes()).hexdigest())
        for group, v in audit['results'].items():
            self.assertEqual(v['texts'], wording()[group])
            recovered = summary(v['raw'])
            self.assertEqual(recovered['live']['both_correct'], v['summary']['live']['both_correct'])
            np.testing.assert_allclose(
                recovered['direct']['score'], recovered['endpoint']['score'], atol=0.002
            )
            np.testing.assert_allclose(recovered['cut']['score'], 0.0, atol=2.0e-5)
        self.assertLess(audit['max_error'], 0.002)

    @unittest.skipUnless(TRACE.exists() and SOURCE.exists(), 'Optional GPU trace not present')
    def test_measured_replay(self):
        report = json.loads(TRACE.read_text())
        rows = json.loads(SOURCE.read_text())
        self.assertEqual(report['input_digest'], sha256(SOURCE.read_bytes()).hexdigest())
        self.assertEqual(report['table'], sha256(TABLE.read_bytes()).hexdigest())
        self.assertEqual(report['stats']['decoder_rows'], 8 * len(rows))
        self.assertLess(report['max_error'], 0.002)
        for p, q in zip(rows, report['outputs'], strict=True):
            self.assertEqual(p['x'][2], q['input'])
            self.assertEqual(p['x'][p['route']], q['selected'])
            self.assertEqual((p['route'], p['action']), (q['route'], q['action']))


if __name__ == '__main__':
    unittest.main()
