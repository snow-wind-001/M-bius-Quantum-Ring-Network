"""E23 offline checks of priors, bridge locality, and captured-stone histories."""
from itertools import product
import random
import unittest
from unittest.mock import patch

import numpy as np

from experiments.fjord_scale import Lesson
from experiments.inlet_scale import CROSS, SEEDS, SWAPS, course
from experiments.inlet_scale_audit import check_cube, hidden_cube
from mqr.studies.fjord_scale import ALL, BANDS, STEPS, code_for, lags_of
from mqr.studies.inlet_scale import SIZE, prior
from mqr.studies.inlet_scale_study import CachedRace, Student, alternative


def shape(*lags):
    return code_for(lags, 0)//2


def query(p, name):
    p.start()
    for j in range(32):
        p.observe(j)
    return p.offer(name, (68, 90))


class SoftPrior(unittest.TestCase):
    def test_normalized_nonzero_and_clean_inputs(self):
        rng = random.Random(233)
        for n in (0, 1, 5, 30, 60, 300, SIZE):
            saved = set(rng.sample(range(SIZE), n))
            before = saved.copy()
            w = prior(saved)
            self.assertEqual(saved, before)
            self.assertEqual(w.shape, (SIZE,))
            self.assertEqual(w.dtype, np.float64)
            self.assertTrue(np.isfinite(w).all())
            self.assertGreater(w.min(), 0.)
            self.assertAlmostEqual(w[:32].sum(), .35, places=14)
            self.assertAlmostEqual(w[32:].sum(), .65, places=14)
            for kind in ('matched', 'product', 'direct'):
                v = alternative(saved, kind)
                self.assertGreater(v.min(), 0.)
                self.assertAlmostEqual(v.sum(), 1., places=14)
                np.testing.assert_array_equal(v[:32], w[:32])
        with self.assertRaises(ValueError):
            alternative(set(), 'hard')

    def test_uniform_and_unsigned_sign_contract(self):
        w = prior(set())
        np.testing.assert_allclose(w[:32], .35/32, rtol=0., atol=1.e-16)
        np.testing.assert_allclose(w[32:], .65/1024, rtol=0., atol=1.e-16)
        a, b = CachedRace(), CachedRace()
        for race, sign in ((a, 0), (b, 1)):
            saved = {2*k+sign for k in (0, 9, 14, 32, 603, 1055)}
            race.extend(2**32-1, saved, 'transfer')
        np.testing.assert_array_equal(a.score, b.score)
        np.testing.assert_array_equal(a.score[::2], a.score[1::2])
        self.assertAlmostEqual(np.exp(a.score).sum(), 1., places=14)
        self.assertEqual(a.nbytes(), ALL.size*14 + SIZE*8)

    def test_unsupported_coordinates_are_rejected(self):
        for x in (-1, True, False, np.bool_(True), 1056, 32.01, 'p', None):
            with self.assertRaises(ValueError):
                prior({x})
        np.testing.assert_array_equal(prior({np.int64(1)}), prior({1}))

    def test_address_indexing_and_fallback_bands(self):
        codes = [shape(*xyz) for xyz in product(*BANDS)]
        self.assertEqual(codes, list(range(32, SIZE)))
        w = prior({3}).reshape(-1)
        cube = w[32:].reshape(8, 8, 16)
        np.testing.assert_allclose(cube[3], .27/1024+.38/128, atol=1.e-16, rtol=0.)
        np.testing.assert_allclose(cube[[0, 1, 2, 4, 5, 6, 7]], .27/1024,
                                   atol=1.e-16, rtol=0.)
        self.assertAlmostEqual(w[3], .25/32+.10, places=14)

    def test_independent_set_based_local_formula(self):
        edges = {(0, 8, 16), (1, 9, 20), (0, 9, 20), (1, 8, 20)}
        possible = list(product(*[sorted({e[i] for e in edges}) for i in range(3)]))
        raw = []
        for z in possible:
            weight = .45
            for a, b, c in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
                u = {e[c] for e in edges if e[a] == z[a]}
                v = {e[c] for e in edges if e[b] == z[b]}
                direct = any(e[a] == z[a] and e[b] == z[b] for e in edges)
                weight += .25*direct + .75*len(u & v)/(len(u)*len(v))**.5
            raw.append(weight**3 * (.5 if z in edges else 1.))
        w = prior({shape(*e) for e in edges})
        for e, score in zip(possible, raw):
            self.assertAlmostEqual(w[shape(*e)], .27/1024+.08/len(possible)+.30*score/sum(raw),
                                   places=14)

    def test_bridge_preserves_disjoint_local_odds_not_hard_components(self):
        first = set(product((0, 1), (8, 9), (16, 17)))
        second = set(product((2, 3), (10, 11), (18, 19)))
        first.remove((1, 9, 17))
        saved = {shape(*e) for e in first | second}
        added = saved | {shape(0, 8, 18)}
        x, y = shape(1, 9, 17), shape(1, 11, 19)
        floor = .27/1024+.08/64
        a, b = [prior(z)-floor for z in (saved, added)]
        self.assertAlmostEqual(a[x]/a[y], b[x]/b[y], places=11)
        self.assertGreater(a[x]/a[y], 10.)
        p, q = [alternative(z, 'matched') for z in (saved, added)]
        self.assertGreater(p[x], p[y])
        self.assertAlmostEqual(q[x], q[y], places=14)

    def test_single_prior_call_across_adaptive_probe(self):
        p = Student('soft')
        with patch('mqr.studies.inlet_scale_study.prior', wraps=prior) as count:
            p.routes['known'] = 63
            p._resize('expand', 8, 'known')
            self.assertTrue(query(p, 'first').buy)
            stale = p.trial.table.copy()
            self.assertEqual(p.state.width, 8)
            p.settle(False)
            self.assertEqual((p.state.width, p.state.filled), (32, 0))
            query(p, 'first')
            np.testing.assert_array_equal(p.trial.table, stale)
            self.assertEqual(count.call_count, 1)
            count.assert_called_once_with({31})
            self.assertEqual(p.trial.paid, 1)
            p.settle(True)

    def test_growth_keeps_missing_mass_off_the_current_cue(self):
        r = CachedRace()
        r.extend(255, {0, 16, 32}, 'transfer')
        self.assertLess(np.exp(r.score).sum(), 1.)
        ids = r.ids.copy()
        r.update(r.commit(0), 1)
        previous = r.score.copy()
        r.extend(2**32-1, {0, 16, 32}, 'transfer')
        np.testing.assert_array_equal(r.score[ids], previous)
        self.assertTrue((r.gain[16:] == 0).all())
        np.testing.assert_array_equal(r.score[16:], np.log(r.table[ALL[16:]//2]*.5))


class HardInterventions(unittest.TestCase):
    def test_streams_preserve_opaque_names_and_per_band_frequencies(self):
        for seed in SEEDS:
            a, sa = course(seed)
            b, sb = course(seed, bridge=False)
            self.assertEqual(len({t.lags for t in a}), 66)
            self.assertEqual(len({t.lags for t in b}), 66)
            self.assertEqual(len({t.key for t in a}), 66)
            self.assertEqual([(t.key, t.sign) for t in a], [(t.key, t.sign) for t in b])
            self.assertEqual([i for i in range(66) if a[i].lags != b[i].lags], list(CROSS))
            self.assertEqual([t.key for _, seq in sa for t in seq],
                             [t.key for _, seq in sb for t in seq])
            self.assertEqual(sum(len(seq) for _, seq in sa), 66*STEPS+262)
            for i in SWAPS:
                for j in range(3):
                    self.assertEqual(sorted(t.lags[j] for t in a[i:i+2]),
                                     sorted(t.lags[j] for t in b[i:i+2]))

    def test_disjoint_shift_support(self):
        for seed in SEEDS:
            tasks, _ = course(seed)
            a, b, c = [{j for t in tasks[i:k] for j in t.lags}
                       for i, k in ((0, 10), (10, 20), (42, 50))]
            self.assertFalse(a & b or a & c or b & c)

    def test_delayed_difference_can_be_as_early_as_first_move(self):
        for lags in product((0, 7), (8, 15), (16, 17, 30, 31)):
            t = Lesson('name', 'X', lags, sum(lags) % 2)
            histories, pair = hidden_cube(t, random.Random(5577+t.code()))
            trials = check_cube(t, histories, pair)
            self.assertEqual(sum(y for _, y in trials), 4)
            for i in range(4):
                changes = {j for j, (a, b) in enumerate(zip(histories[i], histories[i+4]))
                           if a != b}
                self.assertEqual(changes, {31-lags[2]})
                self.assertEqual(trials[i][0] ^ trials[i+4][0], 3 << (2*lags[2]))
                self.assertNotEqual(trials[i][1], trials[i+4][1])

    def test_first_dormant_answer_at_each_depth(self):
        for q in (32, 311, 803, 1055):
            t = Lesson('old', 'X', lags_of(2*q), 1)
            histories, pair = hidden_cube(t, random.Random(q))
            p = Student('soft')
            p.routes[t.key] = t.code()
            p._resize('expand', 8, t.key)
            self.assertEqual(len(p.pins), 2)
            for h in histories:
                p.active = None
                p.start()
                for point in h:
                    p.observe(point)
                d = p.offer(t.key, pair)
                self.assertFalse(d.buy or d.cold)
                self.assertEqual(d.choice, t.answer(h, pair))
                p.settle(None)


if __name__ == '__main__':
    unittest.main()

