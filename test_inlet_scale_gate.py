"""E23. Degree and support invariants for the supplementary interventions."""
from itertools import product
import random
import unittest

import numpy as np

from experiments.inlet_scale import course
from experiments.inlet_scale_gate import SEEDS
from experiments.inlet_scale_overlap import SEEDS as STRESS_SEEDS, course as stress
from mqr.studies.fjord_scale import BANDS, code_for
from mqr.studies.inlet_scale import prior
from mqr.studies.inlet_scale_gate import (GATED, Selector, gated, margins, relation_control,
                                         shuffled)
from mqr.studies.inlet_scale_study import alternative
from test_inlet_scale import query, shape


class MatchedRelations(unittest.TestCase):
    def test_preserve_degree_of_every_address_after_swaps(self):
        checks = 0
        for seed in SEEDS:
            tasks, _ = course(seed)
            for n in (1, 3, 10, 20, 23, 35, 66):
                edges = {t.code()//2 for t in tasks[:n]}
                saved = edges | {0, 8, 21}
                fake = shuffled(saved)
                self.assertEqual(len(fake), len(saved))
                self.assertEqual({k for k in fake if k < 32}, {0, 8, 21})
                self.assertEqual(fake, shuffled(saved))
                np.testing.assert_array_equal(margins(fake), margins(saved))
                checks += int(n == 20 and fake != saved)
        self.assertEqual(checks, len(SEEDS))

    def test_reweight_old_identity_not_permuted_identity(self):
        saved = {shape(*t) for t in ((0, 8, 16), (3, 11, 18), (4, 9, 20), (4, 8, 18))}
        fake = shuffled(saved)
        self.assertNotEqual(fake, saved)
        before, after = prior(fake), relation_control(saved, 'shuffled')
        floor = .27/1024+.08/27
        old = next(iter(saved-fake))
        added = next(iter(fake-saved))
        # The raw ratio drops by four when undoing the swapped discounts
        # and applying the original old-edge discount.
        r = (before[old]-floor)/(before[added]-floor)
        self.assertAlmostEqual((after[old]-floor)/(after[added]-floor), r/4, places=10)

    def test_frequency_is_role_product_with_original_discount(self):
        s = {shape(0, 8, 16), shape(0, 9, 17), shape(1, 9, 16)}
        p = relation_control(s, 'frequency')
        base = .27/1024+.08/8
        old = shape(0, 8, 16)
        unseen = shape(0, 9, 16)
        self.assertAlmostEqual((p[unseen]-base)/(p[old]-base), 4.)

    def test_dense_or_empty_prior_is_well_defined(self):
        rng = random.Random(77)
        for n in (0, 1, 4, 33, 160, 1056):
            s = set(rng.sample(range(1056), n))
            for p in (gated(s), relation_control(s, 'frequency'), relation_control(s, 'shuffled')):
                self.assertTrue((p > 0.).all())
                self.assertTrue(np.isfinite(p).all())
                self.assertAlmostEqual(sum(p[:32]), .35, places=13)
                self.assertAlmostEqual(p.sum(), 1., places=13)
        with self.assertRaises(ValueError):
            relation_control(set(), 'invalid')


class PriorSelection(unittest.TestCase):
    def test_overlap_changes_only_intermediate_family(self):
        for seed in STRESS_SEEDS:
            a, sa = stress(seed, False)
            b, sb = stress(seed, True)
            self.assertEqual(len({t.lags for t in a}), 28)
            self.assertEqual(len({t.lags for t in b}), 28)
            self.assertEqual(a[:10]+a[20:], b[:10]+b[20:])
            self.assertEqual([(t.key, t.sign) for _, seq in sa for t in seq],
                             [(t.key, t.sign) for _, seq in sb for t in seq])
            for role in range(3):
                original = {t.lags[role] for t in a[:10]+a[20:]}
                self.assertFalse(original & {t.lags[role] for t in a[10:20]})
                self.assertLessEqual(len(original & {t.lags[role] for t in b[10:20]}), 1)

    def test_one_multiple_and_small_components(self):
        first = {shape(0, 8, 16), shape(0, 9, 17), shape(1, 8, 17)}
        second = {shape(3, 13, 19), shape(4, 14, 19), shape(3, 14, 20)}
        np.testing.assert_array_equal(gated(first), prior(first))
        np.testing.assert_array_equal(gated(first | second), alternative(first | second, 'matched'))
        joined = first | second | {shape(0, 13, 19)}
        np.testing.assert_array_equal(gated(joined), prior(joined))
        one_new = first | {shape(3, 13, 19)}
        z = gated(one_new)
        target = shape(5, 10, 21)
        self.assertGreater(z[target], prior(one_new)[target])
        self.assertEqual(z[target], z[shape(7, 15, 31)])

    def test_new_prior_remains_fixed_until_the_next_trial(self):
        for method in GATED:
            p = Selector(method)
            p.routes = {'old': code_for((1, 8, 31), 1)}
            p._resize('readout', 8, 'old')
            self.assertTrue(query(p, 'new').buy)
            before = p.trial.score.copy()
            ids = p.trial.ids.copy()
            p.settle(False)
            self.assertEqual(p.state.width, 32)
            self.assertTrue(query(p, 'new').buy)
            self.assertTrue((p.trial.score[ids] != before).all())
            self.assertEqual(p.trial.paid, 1)
            p.settle(True)
            self.assertEqual(p.routes['old'], code_for((1, 8, 31), 1))

    def test_every_signed_code_is_representable(self):
        actual = {code_for(e, sign) for e in product(*BANDS) for sign in (0, 1)}
        self.assertEqual(actual, set(range(64, 2112)))


if __name__ == '__main__':
    unittest.main()

