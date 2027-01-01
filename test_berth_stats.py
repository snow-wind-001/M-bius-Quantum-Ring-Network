"""Offline tests for the two independent cluster axes in E37."""
from __future__ import annotations

from copy import deepcopy
import json
import unittest

import numpy as np

from analysis.berth_stats import FAIL, SEED, summarize

ARMS = ('keep', 'reset', 'fresh')


def data(n: int = 2, b: int = 3) -> dict:
    den = np.full((n, 9, b), 100, dtype='i2')
    paid = np.full((n, 9), 4)
    hits = np.full((n, 9, 13, b), 80, dtype='i2')
    hits[:, :, :4] = 70
    old = np.tri(9, dtype='i2')[None, :, :, None] * den[:, None] * 4 // 5
    return {name: deepcopy(dict(paid=paid, den=den, hits=hits, old=old)) for name in ARMS}


class PairedStudy(unittest.TestCase):
    def test_same_samples_and_separate_units(self):
        a = data()
        for row in a.values():
            row['hits'][0, :, 4:] = (55, 80, 99)
            row['old'][0, np.tri(9, dtype=bool)] = (55, 80, 99)
        r = summarize(a, 99)
        self.assertEqual(r, summarize(a, 99))
        json.dumps(r, allow_nan=False)
        e, lo, hi = r['estimate']['keep']['all']['end']
        self.assertLess(lo, e)
        self.assertGreater(hi, e)
        for stage in r['difference']['reset'].values():
            for value in stage.values():
                self.assertEqual(value, [0., 0., 0.])
        self.assertFalse(r['gates']['reset']['strict'])

    def test_exact_passing_and_subsequent_loss(self):
        a = data()
        k = a['keep']
        k['hits'][:, 0, 1] = 80
        k['hits'][:, 1, 0] = 100
        k['hits'][:, 1, 4:] = 79
        k['old'][:, 1:, 1] = 79
        k['hits'][:, 2] = 50
        k['old'][:, 2:, 2] = 50
        r = summarize(a, 20)
        e = r['estimate']['keep']['early']
        self.assertAlmostEqual(e['n80'][0], (1 + 0 + FAIL) / 3)
        self.assertAlmostEqual(e['stable'][0], (4 + FAIL + FAIL) / 3)
        self.assertAlmostEqual(e['learned'][0], 1/3)
        self.assertAlmostEqual(e['lost'][0], 1/3)
        obs = r['observed']['keep']['early']
        self.assertEqual(obs['count'], 6)
        self.assertEqual(obs['n80'][:2], [2, 4])
        self.assertEqual(obs['stable'][3:5], [0, 2])
        self.assertEqual(obs['stable'][-1], obs['held'])
        self.assertEqual(r['transfer']['reset']['early'], dict(eligible=2, total=6, mean=0.))

    def test_empty_and_full_budgets(self):
        a = data()
        k = a['keep']
        k['paid'][:, :] = 12
        k['hits'][:, :, :12] = 60
        c = a['fresh']
        c['paid'][:, :] = 0
        c['hits'][:] = 80
        r = summarize(a, 80)
        self.assertEqual(r['estimate']['keep']['all']['stable'], [12., 12., 12.])
        self.assertEqual(r['estimate']['fresh']['all']['stable'], [0., 0., 0.])
        self.assertIsNone(r['transfer']['fresh']['all']['mean'])

    def test_old_dips_and_recovers(self):
        a = data()
        a['keep']['old'][:, 4, 1] = 50
        a['keep']['old'][:, 8, 7] = 40
        a['keep']['old'][:, 8, 6] = 90
        r = summarize(a, 20)
        e = r['estimate']['keep']
        for stage, value in [('early', .30/3), ('middle', 0.), ('late', .4/2), ('all', .70/8)]:
            self.assertAlmostEqual(e[stage]['worst'][0], value)
        self.assertFalse(r['gates']['fresh']['worst'])

    def test_exact_gate_boundaries(self):
        a = data()
        k = a['keep']
        k['hits'][:, 6:, 4:] = 79
        for j in range(6, 9):
            k['old'][:, j:, j] = 79
        k['old'][:, 3, 1] = 76
        gates = summarize(a, 74)['gates']['reset']
        self.assertFalse(gates['end'])
        self.assertFalse(gates['worst'])

    def test_matched_direction_and_trend(self):
        a = data()
        k = a['keep']
        k['paid'][:, 6:] = 1
        k['hits'][:, 6:, 1:] = 80
        r = summarize(a, 70)
        self.assertEqual(r['difference']['reset']['late_minus_early']['cost'], [-3., -3., -3.])
        self.assertTrue(r['gates']['fresh']['strict'])
        self.assertEqual(r['transfer']['fresh']['late']['mean'], .75)
        k['paid'][:] = 1
        k['hits'][:, :, 1:] = 80
        self.assertFalse(summarize(a, 70)['gates']['reset']['trend'])

    def test_draw_by_draw_reference(self):
        # Control for pooling openings before the threshold and before taking old minima.
        a = data(n=3, b=2)
        for row in a.values():
            row['den'][:, :, 1] = 200
            row['hits'][..., 1] *= 2
            row['old'][..., 1] *= 2
            row['hits'][..., 4:, :] = (68, 170)
            row['old'][:, np.tri(9, dtype=bool)] = (68, 170)
        k = a['keep']
        k['hits'][0, :, 4:] = (96, 153)
        k['old'][0, np.tri(9, dtype=bool)] = (96, 153)
        k['old'][0, 1, 0] = (31, 153)
        k['old'][0, 2, 0] = (96, 101)
        r = summarize(a, 167)
        rng = np.random.default_rng(SEED)
        people = rng.multinomial(3, np.full(3, 1/3), 167)
        cases = rng.multinomial(2, [.5, .5], 167)
        ref = []
        for user, (x, y) in zip(people, cases):
            d = 100*x + 200*y
            share = user[0] / 3
            current = 96*x + 153*y
            other = 68*x + 170*y
            stable = (4 if 5*current >= 4*d else 13) - (4 if 5*other >= 4*d else 13)
            ref.append([share*(current-other)/d, share*stable, share*max(65*x,52*y)/d/8])
        for col, key in enumerate(('end', 'stable', 'worst')):
            np.testing.assert_allclose(r['difference']['reset']['all'][key][1:],
                                       np.quantile(np.asarray(ref)[:, col], [.025, .975]), atol=1.e-13)

    def test_damaged_counts(self):
        for key, index, value in [('paid',(1,0),13), ('old',(0,0,1,0),22), ('old',(0,0,0,1),78),
                                  ('hits',(0,0,12,0),83), ('hits',(0,0,0,0),101), ('den',(1,1,1),95)]:
            a = data()
            a['reset'][key][index] = value
            with self.subTest(key=key,index=index), self.assertRaises(ValueError):
                summarize(a, 17)
        a = data()
        for row in a.values():
            row['den'][0,0,0] = 0
        with self.assertRaises(ValueError):
            summarize(a, 17)


if __name__ == '__main__':
    unittest.main()
