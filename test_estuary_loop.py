"""Offline E21 invariants. No Qwen load or network access."""

from __future__ import annotations

import json
import unittest

import numpy as np

from experiments.estuary_loop import OUT, TEXT, PLAN, SEEDS, layouts, digest
from experiments.estuary_loop_pressure import STRESS, TABLES, OUT as PRESSURE
from experiments.estuary_loop_factor import features, OUT as FACTOR
from experiments.estuary_loop_text import labels
from mqr.studies.estuary_loop import Learner, Context, rotate


def toy() -> dict:
    def table(values):
        return {'pulses': [values * 0.35, values * 0.90], 'native': values}

    return {
        'levels': [0.35, 0.9],
        'hidden': {'mapping': [1, -1], 'header_cos': np.tile([1, -1], 8)},
        'tables': {'title': table(np.tile([1, -1], 8)), 'query': table(np.tile([1, -1, -1, 1], 16))},
    }


class TestEstuary(unittest.TestCase):
    def test_historical_layout_counterfactuals(self):
        for key in ('mixed', 'tied'):
            x, k, t, y, slot = layouts(SEEDS[0])[key]
            for source in (0, 1):
                for block in range(8):
                    a = x[slot == block]
                    np.testing.assert_array_equal(a[:, :, :2], np.repeat(a[:1, :, :2], 16, 0))
                    relevant = a[a[:, :, 0] == source].reshape(16, 32, 3)
                    desired = (np.arange(16) >> (3 - source)) % 2
                    real = relevant[:, :, 1] % 2 == 0
                    same = relevant[:, :, 2] == desired[:, None]
                    if key == 'tied':
                        self.assertTrue((real.sum(1) == 16).all())
                        self.assertTrue((same.sum(1) == 16).all())
                        self.assertTrue(((real & same).sum(1) == 9).all())
                    else:
                        self.assertTrue((real.sum(1) == 1).all())
                        self.assertTrue((same[real]).all())
            pupil = Context(toy(), 'live')
            votes = pupil.options(pupil.encode(x, k), t)
            np.testing.assert_array_equal(votes[:, 0], 1 - y)

    def test_ballot_and_money(self):
        p = Learner()
        choices = np.array([0, 0, 1, 1], bool)
        with self.assertRaises(ValueError):
            p.settle(1)
        self.assertEqual((0, True), p.offer(choices))
        with self.assertRaises(ValueError):
            p.offer(choices)
        with self.assertRaises(ValueError):
            p.settle(None)
        choices[:] = False
        p.settle(-1)
        self.assertGreater(p.weights()[0], p.weights()[2])
        self.assertFalse(p.offer(choices)[1])
        with self.assertRaises(ValueError):
            p.settle(-1)
        p.settle(None)
        self.assertEqual((p.seen, p.paid), (2, 1))

    def test_rotation_and_prefix_causality(self):
        v = np.random.default_rng(213).normal(size=(5, 6, 2))
        for n in range(-9, 10):
            np.testing.assert_array_equal(rotate(rotate(v, n), -n), v)
        x, k, _, _, _ = layouts(SEEDS[4])['tied']
        normal = Context(toy(), 'live')
        ref, short = [], []
        h = normal.encode(x, k, ref)
        normal.encode(x[:, :17], k, short)
        np.testing.assert_array_equal(h, Context(toy(), 'fifo').encode(x, k))
        np.testing.assert_array_equal(short, ref[:17])
        self.assertEqual(set(np.stack([a[1] for a in ref]).flatten()), {0, 1})

    def test_tables_and_text_isolation(self):
        a, b = labels()
        c, d = labels(STRESS)
        self.assertEqual(len(set(a + c[4:])), 28)
        self.assertEqual(len(set(b + d[20:])), 44)
        with self.assertRaises(ValueError):
            Context(toy(), 'bad')
        student = Context(toy(), 'live')
        with self.assertRaises(ValueError):
            student.encode(np.array([[[0, -1, 0]]]), np.array([0]))
        with self.assertRaises(ValueError):
            student.options(np.ones((1, 2)), np.array([-1]))

    @unittest.skipUnless(FACTOR.exists() and PRESSURE.exists(), 'Pressure comparison unavailable')
    def test_control_integrity(self):
        tables = json.loads(TABLES.read_text())
        tables['primary'] = json.loads(TEXT.read_text())
        stress = json.loads(PRESSURE.read_text())
        factors = json.loads(FACTOR.read_text())
        self.assertEqual(factors['tables'], digest(TABLES.read_bytes()))
        self.assertEqual(stress['tables'], digest(TABLES.read_bytes()))
        self.assertEqual(stress['primary'], digest(OUT.read_bytes()))
        for name, data in tables.items():
            values = features(data, SEEDS[0])
            for v in values.values():
                np.testing.assert_array_equal(v[:2], [1.0, -1.0])
            np.testing.assert_array_equal(sorted(values['shuffled']), sorted(values['native_sign']))
            for field, m in [('title', 2), ('query', 16)]:
                for obj in (data, tables['primary']):
                    row = obj['tables'][field]
                    np.testing.assert_array_equal(np.sign(row['pulses'][0]), np.sign(row['pulses'][1]))
                np.testing.assert_array_equal(
                    np.sign(data['tables'][field]['native'][:m]),
                    np.sign(tables['primary']['tables'][field]['native'][:m]),
                )
            key = name.replace('_extra', '_both') if name.endswith('_extra') else name + '_plain'
            np.testing.assert_allclose(
                factors['means'][name]['native_sign']['mixed'], stress['means'][key]['direct']['mixed']
            )

    @unittest.skipUnless(OUT.exists() and TEXT.exists(), 'E21 result files unavailable')
    def test_recorded_comparison(self):
        d = json.loads(OUT.read_text())
        self.assertEqual(d['plan'], digest(PLAN.read_bytes()))
        self.assertEqual(d['text'], digest(TEXT.read_bytes()))
        for r in d['rows']:
            u = r['train']['live']['records']
            self.assertEqual(u, r['train']['direct']['records'])
            self.assertEqual(u, r['train']['hidden']['records'])
            self.assertEqual(sum(a[1] for a in u), r['train']['live']['paid'])
            self.assertTrue(all(a[1] or a[2:4] == [0, None] for a in u))
            for key in ('mixed', 'tied'):
                self.assertEqual(r['exam']['live'][key], r['exam']['fifo'][key])
                self.assertEqual(r['exam']['live'][key], r['exam']['fixed'][key])


if __name__ == '__main__':
    unittest.main()
