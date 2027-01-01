"""Offline E39 paired factorial, gating, and independent reconstruction tests."""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from analysis import estuary38_stats
from analysis.estuary38_score import gates
from analysis.sound39_audit import audit, receipts, verify
from analysis.sound39_stats import summarize


def panel(n=2, b=3):
    row = dict(paid=np.full((n, 9), 4, dtype='u1'),
               hits=np.full((n, 9, 17, b), 288, dtype='u2'),
               old=np.broadcast_to(288 * np.tri(9, dtype='u2')[None, :, :, None],
                                   (n, 9, 9, b)).copy())
    row['hits'][:, :, :4] = 240
    return {m: deepcopy(row) for m in ('risk', 'solo', 'base', 'field', 'bank', 'shadow')}


def set_task(row, s, j, paid, start, end):
    row['paid'][s, j] = paid
    row['hits'][s, j, :paid] = start
    row['hits'][s, j, paid:] = end
    row['old'][s, j:, j] = end


class SoundStatistics(unittest.TestCase):
    def test_compatibility_and_independent_audit(self):
        a = panel()
        set_task(a['bank'], 0, 1, 3, 300, 250)
        set_task(a['bank'], 0, 2, 0, 300, 300)
        set_task(a['solo'], 1, 3, 16, 234, 276)
        expected = estuary38_stats.summarize(a, 13)
        actual = summarize(a, 13)
        json.dumps(actual, allow_nan=False)
        self.assertEqual(expected, {k: actual[k] for k in expected})
        self.assertEqual(actual['gates'], gates(expected))
        report = verify(a, actual)
        self.assertEqual(report['totals']['bank']['first_failed'], 0)
        self.assertEqual(report['totals']['bank']['stable_failed'], 1)
        self.assertEqual(report['totals']['solo']['first_failed'], 1)
        self.assertEqual(report['gate_checks'], 9)
        self.assertEqual(report['factorial_checks'], 490)

    def test_known_signed_effects_and_budgets(self):
        a = panel(1, 1)
        for mode, cost, end in [('base', 2, 288), ('field', 5, 306), ('risk', 4, 324), ('bank', 8, 315)]:
            for j in range(9):
                set_task(a[mode], 0, j, cost, 210, end)
        f = summarize(a, 10)['factorial']
        for k, v in [('field', 3.5), ('risk', 2.5), ('interaction', 1.),
                     ('field_given_base', 3.), ('field_given_risk', 4.),
                     ('risk_given_base', 2.), ('risk_given_field', 3.)]:
            for metric in ('cost', 'n80', 'stable'):
                self.assertEqual(f[k]['all'][metric], [v] * 3)
            self.assertEqual(f[k]['all']['total'], [9 * v] * 3)
            self.assertEqual(f[k]['late']['total'], [3 * v] * 3)
            self.assertEqual(f[k]['late_minus_early']['total'], [0.] * 3)
        self.assertAlmostEqual(f['interaction']['all']['end'][0], -27 / 360)
        self.assertAlmostEqual(f['field']['late']['end'][0], 4.5 / 360)

    def test_gate_contrast_is_only_bank_solo(self):
        a = panel(1, 2)
        for j in range(6, 9):
            set_task(a['bank'], 0, j, 2, 230, 300)
        result = summarize(a, 21)
        self.assertTrue(all(result['gates'].values()))
        for j in range(9):
            set_task(a['shadow'], 0, j, 0, 330, 330)
        other = summarize(a, 21)
        self.assertEqual(other['factorial'], result['factorial'])
        self.assertEqual(other['gates'], result['gates'])
        for j in range(6, 9):
            set_task(a['solo'], 0, j, 0, 330, 330)
        other = summarize(a, 21)
        verify(a, other)
        self.assertFalse(other['gates']['joint'])
        self.assertEqual(other['factorial'], result['factorial'])

    def test_draw_by_draw_threshold_and_old_minimum(self):
        a = panel(3, 2)
        for j in range(9):
            set_task(a['bank'], 0, j, 1, 250, (312, 275))
            set_task(a['field'], 0, j, 4, 240, (268, 310))
            set_task(a['risk'], 1, j, 2, 230, (330, 260))
        a['bank']['old'][0, 1, 0] = (282, 275)
        a['bank']['old'][0, 2, 0] = (312, 215)
        a['risk']['old'][1, 5, 2] = (270, 260)
        result = summarize(a, 199)
        verify(a, result)
        rng = np.random.default_rng(estuary38_stats.SEED)
        users = rng.multinomial(3, np.full(3, 1 / 3), 199)
        openings = rng.multinomial(2, [.5, .5], 199)
        expected = []
        for (i, j, _), (x, y) in zip(users, openings):
            bank = 1 if 312 * x + 275 * y >= 576 else 17
            field = 4 if 268 * x + 310 * y >= 576 else 17
            risk = 2 if 330 * x + 260 * y >= 576 else 17
            interaction = (i * (bank - field) + j * (4 - risk)) / 3
            worst = (i * max(30 * x, 60 * y) - j * 60 * x) / (3 * 8 * 720)
            expected.append([interaction, worst])
        intervals = result['factorial']['interaction']['all']
        for col, k in enumerate(('stable', 'worst')):
            np.testing.assert_allclose(intervals[k][1:], np.quantile(np.array(expected)[:, col],
                                       [.025, .975]), atol=1.e-13)

    def test_shared_noise_cancels_in_each_draw(self):
        a = panel()
        for row in a.values():
            set_task(row, 1, 8, 12, 240, (95, 325, 300))
        result = summarize(a, 131)
        mean, lo, hi = result['estimate']['bank']['late']['end']
        self.assertLess(lo, mean)
        self.assertGreater(hi, mean)
        for effect in result['factorial'].values():
            for stage in effect.values():
                np.testing.assert_allclose(list(stage.values()), 0., atol=1.e-13)

    def test_malformed_data_and_tampered_summaries(self):
        a = panel()
        for m in ('base', 'field', 'risk', 'bank', 'solo'):
            with self.subTest(arm=m), self.assertRaises(ValueError):
                summarize({k: v for k, v in a.items() if k != m}, 10)
        r = summarize(a, 10)
        for path in [('observed', 'bank', 'all', 'stable', 16), ('gates', 'joint'),
                     ('common_low', 'field', 'all', 'n'), ('transfer', 'risk', 'late', 'eligible'),
                     ('factorial', 'risk', 'all', 'end', 0), ('cumulative', 'solo', 8, 0)]:
            changed = deepcopy(r)
            node = changed
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] += 1
            with self.subTest(path=path), self.assertRaises((ValueError, AssertionError)):
                verify(a, changed)
        a['base']['hits'][0, 2, 9, 0] += 1
        with self.assertRaises(ValueError):
            summarize(a, 10)
        with self.assertRaises(ValueError):
            verify(a, r)

    def test_source_bill_pairs_without_pooling_lesson_costs(self):
        a = panel()
        set_task(a['solo'], 0, 1, 2, 240, 288)
        set_task(a['solo'], 0, 2, 6, 240, 288)
        a['cross'] = deepcopy(a['solo'])
        a['map_only'] = deepcopy(a['bank'])
        self.assertEqual(receipts(a), dict(cross='solo', map_only='bank'))
        a['cross'] = deepcopy(a['bank'])
        self.assertEqual(a['cross']['paid'].sum(), a['solo']['paid'].sum())
        with self.assertRaises(ValueError):
            receipts(a)
        a.pop('cross')
        a['risk']['hits'][0, 3, 0, 1] -= 1
        with self.assertRaises(ValueError):
            receipts(a)

    def test_in_memory_archive_and_reciprocal(self):
        a = panel(1, 2)
        a['same'] = deepcopy(a['bank'])
        a['cross'] = deepcopy(a['solo'])
        r = summarize(a, 9)
        r['guards'], r['conflict'], r['reciprocal'] = {}, {}, {}
        packed = {}
        for name, row in a.items():
            packed.update({f'{name}_{k}': x for k, x in row.items()})
            packed[f'{name}_guard'] = np.array([[9, 144, 0]])
            packed[f'{name}_conflict'] = np.tile([100, 80], (1, 9, 1))
            r['guards'][name] = dict(registered=9, checks=144, breached=0)
            r['conflict'][name] = dict(count=900, hits=720, accuracy=.8)
        for s in ('early', 'middle', 'late', 'all'):
            r['reciprocal'][s] = {}
            for k in ('end', 'stable'):
                row = {m: r['estimate'][m][s][k] for m in ('bank', 'solo', 'cross', 'same')}
                row.update({k: [0.] * 3 for k in
                            ('total', 'learner', 'trajectory', 'on_bank', 'on_solo', 'interaction')})
                r['reciprocal'][s][k] = row
        blob = BytesIO()
        np.savez_compressed(blob, **packed)
        raw = blob.getvalue()
        r['arrays'] = sha256(raw).hexdigest()
        content = json.dumps(r).encode()
        archive = np.load(BytesIO(raw), allow_pickle=False)
        with patch.object(Path, 'read_bytes', side_effect=[content, raw, content]), \
             patch.object(np, 'load', return_value=archive):
            report = audit(Path('test.npz'))
        self.assertEqual(report['reciprocal_checks'], 80)
        self.assertEqual(report['matched_bills'], dict(same='bank', cross='solo'))


if __name__ == '__main__':
    unittest.main()
