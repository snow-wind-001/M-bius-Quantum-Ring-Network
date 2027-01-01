"""Deterministic offline checks of E38 paired estimates, censoring and subgroup selection."""
from __future__ import annotations

from copy import deepcopy
import json
import unittest

import numpy as np

from analysis.estuary38_stats import FAIL, SEED, summarize


def data(n=2, b=3):
    paid = np.full((n, 9), 4, dtype='u1')
    hits = np.full((n, 9, 17, b), 288, dtype='u2')
    hits[:, :, :4] = 240
    old = np.broadcast_to(288 * np.tri(9, dtype='u2')[None, :, :, None], (n, 9, 9, b)).copy()
    row = dict(paid=paid, hits=hits, old=old)
    return dict(solo=deepcopy(row), bank=row)


def replace(row, i, j, paid, start, end):
    row['paid'][i, j] = paid
    row['hits'][i, j, :paid] = start
    row['hits'][i, j, paid:] = end
    row['old'][i, j:, j] = end


class EstuaryStatistics(unittest.TestCase):
    def test_pairing_and_no_mutation(self):
        a = data()
        for row in a.values():
            replace(row, 0, 0, 8, 288, (230, 290, 360))
        a['table'] = deepcopy(a['bank'])
        before = deepcopy(a)
        r = summarize(a, 157)
        self.assertEqual(r, summarize(a, 157))
        json.dumps(r, allow_nan=False)
        self.assertNotIn('gates', r)
        self.assertEqual(r['failure'], 17)
        for row in r['difference']['table'].values():
            for interval in row.values():
                self.assertEqual(interval, [0., 0., 0.])
        for mode in a:
            for k in a[mode]:
                np.testing.assert_array_equal(a[mode][k], before[mode][k])

    def test_exact_threshold_then_dip_and_failures(self):
        a = data()
        k = a['bank']
        k['hits'][:, 0, 1] = 288
        replace(k, 0, 1, 2, 288, 287)
        replace(k, 1, 1, 2, 288, 287)
        for i in range(2):
            replace(k, i, 2, 0, 280, 280)
        r = summarize(a, 15)
        e = r['estimate']['bank']['early']
        self.assertAlmostEqual(e['n80'][0], (1 + 0 + FAIL) / 3)
        self.assertAlmostEqual(e['stable'][0], (4 + FAIL + FAIL) / 3)
        o = r['observed']['bank']['early']
        self.assertEqual(o['n80'][:2], [2, 4])
        self.assertEqual(o['stable'][3:5], [0, 2])
        self.assertEqual((o['learned'], o['lost'], o['held'], o['zero_paid']), (2, 2, 2, 2))
        self.assertEqual(r['transfer']['solo']['early'], dict(total=6, eligible=2, mean=0.))

    def test_zero_and_full_cost_no_common_start(self):
        a = data(1, 1)
        for j in range(9):
            replace(a['solo'], 0, j, 0, 288, 288)
            replace(a['bank'], 0, j, 16, 287, 288)
        r = summarize(a, 20)
        self.assertEqual(r['estimate']['bank']['late']['stable'], [16.] * 3)
        self.assertEqual(r['cumulative']['solo'][-1], [144.] * 3)
        low = r['common_low']['solo']['all']
        self.assertEqual((low['n'], low['valid_draws']), (0, 0))
        self.assertEqual(low['difference']['stable'], [None] * 3)
        self.assertIsNone(r['transfer']['solo']['all']['mean'])
        json.dumps(r, allow_nan=False)

    def test_negative_transfer_with_both_failures(self):
        a = data(1, 2)
        replace(a['bank'], 0, 0, 7, 250, 300)
        replace(a['bank'], 0, 1, 3, 250, 280)
        replace(a['bank'], 0, 2, 1, 250, 310)
        replace(a['solo'], 0, 3, 5, 250, 240)
        replace(a['solo'], 0, 4, 5, 250, 260)
        replace(a['bank'], 0, 4, 6, 250, 250)
        r = summarize(a, 20)
        neg = r['negative']['solo']['all']
        self.assertEqual((neg['slower'], neg['slower_both_held'], neg['control_only']), (2, 1, 1))
        self.assertEqual((neg['faster'], neg['bank_only'], neg['tied'], neg['neither']), (2, 1, 5, 1))
        self.assertEqual(neg['slower_rate'], [2 / 9] * 3)
        self.assertEqual(r['paired']['solo']['lesson']['stable'][0][:5], [3, 13, -3, -13, 0])
        self.assertEqual(r['paired']['solo']['lesson']['held'][0][:5], [0, -1, 0, 1, 0])

    def test_cost_by_seed_lesson_segment_and_total(self):
        a = data()
        for j in range(6, 9):
            replace(a['bank'], 0, j, 1, 270, 288)
            replace(a['bank'], 1, j, 2, 240, 288)
        r = summarize(a, 139)
        self.assertEqual(r['difference']['solo']['late_minus_early']['cost'][0], -2.5)
        self.assertEqual(r['by_lesson']['solo']['cost'][6][0], -2.5)
        self.assertEqual(r['paired']['solo']['stage']['late']['cost'], [-3, -2])
        self.assertEqual(r['paired']['solo']['cumulative'][0][-3:], [-3, -6, -9])
        self.assertEqual(r['cumulative']['solo'][-1], [-7.5, -9, -6])
        self.assertEqual(r['transfer']['solo']['late']['mean'], .625)
        self.assertEqual(r['common_low']['solo']['late']['difference']['stable'][0], -2.5)

    def test_worst_uses_later_minimum_per_lesson(self):
        a = data()
        a['bank']['old'][:, 4, 1] = 180
        a['bank']['old'][:, 8, 7] = 144
        a['bank']['old'][:, 8, 6] = 300
        r = summarize(a, 20)
        for stage, x in [('early', .30 / 3), ('middle', 0.), ('late', .4 / 2), ('all', .70 / 8)]:
            self.assertAlmostEqual(r['difference']['solo'][stage]['worst'][0], x)
        self.assertEqual(len(r['by_lesson']['solo']['worst']), 8)

    def test_independent_draw_reference_for_conditional_status(self):
        a = data(3, 2)
        for j in range(9):
            replace(a['bank'], 0, j, 1, (270, 300), (290, 280))
            for i in (1, 2):
                replace(a['bank'], i, j, 0, 330, 330)
        a['bank']['old'][0, 1, 0] = (260, 280)
        a['bank']['old'][0, 2, 0] = (290, 220)
        r = summarize(a, 211)
        rng = np.random.default_rng(SEED)
        users = rng.multinomial(3, np.full(3, 1 / 3), 211)
        boards = rng.multinomial(2, [.5, .5], 211)
        ref, low = [], []
        for user, (x, y) in zip(users, boards):
            ok = int(290 * x + 280 * y >= 576)
            stable = 1 if ok else 17
            dip = max(30 * x, 60 * y) / 720.
            ref.append([stable * user[0] / 3 - 4, dip * user[0] / 3 / 8])
            if user[0] and 270 * x + 300 * y < 576:
                low.append([stable - 4, ok - 1])
        c = r['common_low']['solo']['late']
        self.assertEqual((c['n'], c['students'], c['valid_draws']), (3, 1, len(low)))
        self.assertEqual(c['difference']['stable'][0], 13.)
        self.assertEqual(c['difference']['held'][0], -1.)
        for src, values, keys in ((r['difference']['solo']['all'], ref, ('stable', 'worst')),
                                  (c['difference'], low, ('stable', 'held'))):
            for i, key in enumerate(keys):
                np.testing.assert_allclose(src[key][1:], np.quantile(np.asarray(values)[:, i], [.025, .975]))

    def test_malformed_input(self):
        for key, idx, bad in [('paid', (0, 0), 17), ('old', (0, 0, 1, 0), 5),
                              ('old', (0, 0, 0, 0), 0), ('hits', (0, 0, 9, 0), 299),
                              ('hits', (0, 0, 0, 0), 361), ('paid', (0, 0), .75),
                              ('hits', (0, 0, 1, 0), np.nan)]:
            a = data()
            a['solo'][key] = a['solo'][key].astype(float)
            a['solo'][key][idx] = bad
            with self.subTest(key=key, idx=idx), self.assertRaises(ValueError):
                summarize(a, 9)
        for bad in (0, False, 1.5):
            with self.assertRaises(ValueError):
                summarize(data(), bad)


if __name__ == '__main__':
    unittest.main()
