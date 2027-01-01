"""Independent CPU tests of E19 mixture and geometric contracts."""
from __future__ import annotations

import unittest

import numpy as np

from analysis.shore_theory import brute, paired_worlds, posterior_check, protected, routing_check
from mqr.studies.shore_agent import Skill, Student, direction, library
from mqr.studies.shore_route import Routed


class PosteriorTests(unittest.TestCase):
    def test_exact_marginals_and_trust_likelihoods(self) -> None:
        checks = posterior_check()
        self.assertEqual(checks['assignments'], 512)
        self.assertLess(np.max(checks['errors']), 1.e-12)

    def test_nonequivalent_order_and_path_deduplication(self) -> None:
        x = np.arange(8)
        x[:2] = [1, 0]
        y = np.roll(np.arange(8), 1)
        maps, paths = library([('a', x), ('b', y), ('clone', x)], 2)
        self.assertEqual(len(set(map(tuple, maps))), len(maps))
        self.assertNotIn(('clone',), paths)
        np.testing.assert_array_equal(maps[paths.index(('a', 'b'))], y[x])
        np.testing.assert_array_equal(maps[paths.index(('b', 'a'))], x[y])
        self.assertFalse(np.array_equal(y[x], x[y]))

    def test_neutral_and_one_hot_limits(self) -> None:
        skill = Skill.begin([], 0)
        old, p = skill.posterior()
        self.assertEqual(p.tolist(), [1.])
        skill.wins[1, 5] += 400
        new, _ = skill.posterior()
        np.testing.assert_array_equal(new[2:], old[2:])
        self.assertEqual(new[1, 5], 1.)
        self.assertTrue(np.isfinite(new).all())

    def test_shift_of_all_scores_is_irrelevant(self) -> None:
        skill = Skill.begin([('zero', np.zeros(8, dtype=int))], 1)
        skill.wins[4, 6] = 3
        first = skill.posterior()
        skill.wins += np.arange(8)[:, None]*10000
        for actual, expected in zip(skill.posterior(), first):
            np.testing.assert_array_equal(actual, expected)

    def test_extra_evidence_can_destabilize_other_rows(self) -> None:
        for policy in ('dense', 'sparse'):
            row = paired_worlds(policy)
            self.assertEqual(row['rank'], 1)
            self.assertEqual(row['old_drift'], 0.)
            self.assertEqual((row['old_purchases'], row['new_purchases']), (96, 1))
            self.assertEqual(row['untouched'], 7)
            self.assertEqual(row['action_flips'], 7)
            self.assertEqual(row['actions'][1], [1, 0, 1, 0, 1, 0, 1])
            self.assertEqual(row['gains'], {'identity': [0, 7], 'one_exception': [7, 0]})
            self.assertGreater(row['min_gap_before'], .005)
            self.assertGreater(row['min_gap_after'], .18)
            self.assertLess(row['covariance_gap'], 1.e-14)

    def test_no_new_information_from_unanimous_candidates(self) -> None:
        skill = Skill.begin([('id', np.arange(8))], 1)
        before, weights = skill.posterior()
        skill.wins[3] += 1
        np.testing.assert_allclose(skill.posterior()[0], before)
        after, p, evidence = brute(skill, np.array([.5, .5]))
        np.testing.assert_allclose(before, after)
        np.testing.assert_allclose(weights, p)
        np.testing.assert_allclose(evidence, 1.)


class GeometryTests(unittest.TestCase):
    def test_minimum_norm_and_capacity_edge(self) -> None:
        check = protected()
        for k in ('old_leak', 'new_gap', 'least_squares_gap'):
            self.assertLess(check[k], 1.e-13)
        for eps, length in check['near'][:-1]:
            self.assertAlmostEqual(eps*length, 1.)
        self.assertIsNone(check['near'][-1][1])

    def test_exact_alias_rejected(self) -> None:
        x = np.eye(64)
        with self.assertRaises(ValueError):
            direction(x[0], x[:1])
        agent = Student()
        agent.activate('A', x[0])
        old = agent.weights.copy()
        with self.assertRaises(ValueError):
            agent.activate('B', x[0])
        self.assertEqual(agent.active, 'A')
        self.assertNotIn('B', agent.names)
        np.testing.assert_array_equal(agent.weights, old)

    def test_trust_decay_and_sparse_storage(self) -> None:
        audit = routing_check()
        self.assertLess(audit['trust_error'], 1.e-13)
        self.assertEqual(max(audit['sources']), 8)
        self.assertEqual(audit['registered'], 12)
        self.assertEqual(audit['revisit_log_difference'], 0.)

    def test_promotion_delayed_until_a_new_name(self) -> None:
        agent = Routed('dense')
        for n in (0, 1, 0, 1):
            agent.activate(str(n), np.eye(64)[n])
        self.assertEqual(agent.promoted, {'0'})
        agent.activate('2', np.eye(64)[2])
        self.assertEqual(agent.promoted, {'0', '1'})
        np.testing.assert_allclose(agent.trust[-1], .25)


if __name__ == '__main__':
    unittest.main()
