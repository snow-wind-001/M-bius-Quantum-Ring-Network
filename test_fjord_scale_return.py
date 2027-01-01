"""E22. Offline checks of address co-occurrence, inter-family mixtures and fresh cues."""
import unittest

import numpy as np

from experiments.fjord_scale_return import schedule
from mqr.studies.fjord_scale import ALL, code_for, masses
from mqr.studies.fjord_scale_return import Student, components, local_masses


class FamilyTransfer(unittest.TestCase):
    def test_never_repeats_an_unsigned_tuple(self):
        for seed in (22641, 22649, 22672):
            tasks, blocks = schedule(seed)
            self.assertEqual(len(tasks), 40)
            self.assertEqual(len({x.key for x in tasks}), 40)
            self.assertEqual(len({x.lags for x in tasks}), 40)
            self.assertEqual(sum(len(seq) for _, seq in blocks), 2078)
            a = {lag for t in tasks[:12]+tasks[24:36] for lag in t.lags}
            b = {lag for t in tasks[12:24] for lag in t.lags}
            self.assertTrue(a.isdisjoint(b))
            self.assertTrue(all(len(t.lags) == 3 for t in tasks))

    def test_component_merge_matches_new_cross_family_observation(self):
        a = code_for((1, 9, 18), 0)
        b = code_for((2, 11, 22), 0)
        c = code_for((2, 9, 18), 1)
        self.assertEqual(len(components({a, b})), 2)
        self.assertEqual(components({a, b, c}), [{1, 9, 18, 2, 11, 22}])
        before = local_masses(ALL, {a, b}, 'transfer')
        after = local_masses(ALL, {a, b, c}, 'transfer')
        self.assertGreater(before[a], after[a])
        self.assertLess(before[c], after[c])
        np.testing.assert_allclose(after, masses(ALL, {a, b, c}, 'transfer'),
                                   rtol=0., atol=1.e-15)

    def test_unseen_composition_boost_with_constant_total_mass(self):
        saved = {code_for(x, 0) for x in ((0, 8, 16), (1, 8, 17), (7, 15, 31))}
        novel = code_for((0, 8, 17), 1)
        mix = code_for((0, 15, 17), 1)
        p = local_masses(ALL, saved, 'transfer')
        q = masses(ALL, saved, 'transfer')
        self.assertGreater(p[novel], q[novel])
        self.assertLess(p[mix], q[mix])
        self.assertAlmostEqual(p.sum(), 1., places=14)
        self.assertTrue((p > 0.).all())
        np.testing.assert_array_equal(p[::5], local_masses(ALL[::5], saved, 'transfer'))

    def test_fixed_and_dynamic_use_identical_priors(self):
        for left, right in (('local', 'local32'), ('global', 'global32'), ('flat', 'plain32')):
            a, b = Student(left), Student(right)
            self.assertEqual((a.state.width, b.state.width), (8, 32))
            self.assertTrue(b.state.queue)
            saved = {64, 68, 70, 301, 1490, 2041}
            x, y = a.contest(), b.contest()
            x.extend(2**32-1, saved, a.policy)
            y.extend(2**32-1, saved, b.policy)
            np.testing.assert_array_equal(x.score, y.score)


if __name__ == '__main__':
    unittest.main()

