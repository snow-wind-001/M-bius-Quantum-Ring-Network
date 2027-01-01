"""E11 rendering checks on deterministic synthetic logits and the frozen score archive."""
from __future__ import annotations

import json
import unittest

import numpy as np

from experiments import stride_render as renderer


class StrideRenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bias = np.array([.1, -.2])
        self.ids = np.array([41, 52])
        self.baseline = dict(top=[[52, 98, 98], [98, 52, 41]],
                             top_sign=[[-1, 0, 0], [0, -1, 1]],
                             forced=[[-1, 1, 1], [-1, -1, 1]])

    def score(self, rows: np.ndarray, signed: np.ndarray) -> dict:
        delta = self.bias[rows]+signed
        ab = (delta < 0).astype(int)
        # A non-monotone hit at 1.50 for row 0 positive. Row 1 negative never hits.
        ok = (((rows == 0) & ((signed == 1.5) | (signed < 0))) |
              ((rows == 1) & (signed >= 0)))
        return dict(native=ab, argmax=np.where(ok, self.ids[ab], 98), mass=np.full(len(rows), .4),
                    delta=delta, analytic_delta=delta.copy())

    def test_first_hit_no_zero_retry_and_unresolved_is_explicit(self) -> None:
        result = renderer.calibrate(self.bias, self.ids, self.score, self.baseline)
        self.assertEqual(result['attempts'], [[1, 1, 3], [8, 1, 1]])
        self.assertEqual(result['multipliers'], [[1., 1., 1.5], [8., 1., 1.]])
        self.assertEqual(result['unresolved_signed'], [3])
        self.assertEqual(result['evaluations'], 15)
        self.assertEqual(result['native']['top_sign'], [[-1, 0, 1], [0, -1, 1]])
        self.assertEqual(result['native']['forced'], self.baseline['forced'])
        self.assertEqual([row['indices'] for row in result['trace'][1:]], [[2,3], [2,3]]+[[3]]*5)

    def test_changed_primary_or_flipped_decision_rejected(self) -> None:
        wrong = dict(self.baseline, top=[[52, 98, 41], [98, 52, 41]])
        with self.assertRaises(ValueError):
            renderer.calibrate(self.bias, self.ids, self.score, wrong)

        def flip(rows: np.ndarray, shifts: np.ndarray) -> dict:
            return self.score(rows, -shifts if np.max(shifts) > 1 else shifts)

        with self.assertRaises(ArithmeticError):
            renderer.calibrate(self.bias, self.ids, flip, self.baseline)
        with self.assertRaises(ValueError):
            renderer.calibrate(np.array([.2, -1.]), self.ids, self.score, self.baseline)

    def test_supplement_preserves_primary_and_all_zeros(self) -> None:
        report = json.loads(renderer.REPORT.read_text())
        primary = json.loads(renderer.PRIMARY.read_text())
        self.assertEqual(report['sources']['analysis/results/stride_language.json'],
                         renderer.sha256(renderer.PRIMARY))
        a, b = primary['native'], report['native']
        np.testing.assert_array_equal(a['forced'], b['forced'])
        retry = np.asarray(report['attempts']) > 1
        self.assertFalse(retry[:, 1].any())
        expected = ~np.asarray(a['hit'])
        expected[:, 1] = False
        np.testing.assert_array_equal(retry, expected)
        self.assertEqual(report['evaluations'], 405+8)
        self.assertEqual(report['unresolved_signed'], [])
        for k in ('top', 'forced', 'top_sign', 'hit', 'mass', 'delta', 'analytic'):
            np.testing.assert_array_equal(np.asarray(a[k])[~retry], np.asarray(b[k])[~retry])
        np.testing.assert_array_equal(np.asarray(b['top_sign'])[:, 0], -1)
        np.testing.assert_array_equal(np.asarray(b['top_sign'])[:, 2], 1)
        np.testing.assert_array_equal(np.asarray(report['multipliers'])[retry], 1.25)
        np.testing.assert_array_equal(report['trace'][1]['indices'], np.flatnonzero(retry))


if __name__ == '__main__':
    unittest.main()
