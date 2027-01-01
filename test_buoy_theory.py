"""Offline exact and numerical checks for E14 routing and projected learning."""
from __future__ import annotations

from fractions import Fraction as F
from itertools import combinations, product
import unittest

import numpy as np

from analysis.buoy_theory import (
    channel_bound, cyclic_selection, equal_step_example, map_error, mean_update,
    metric_step, projection_example, routing_envelope, votes,
)
from mqr.studies.buoy_query import WIDTH, Query, Reader, choose_row, direction
from mqr.studies.tide_exclude import Router


class BuoyTheoryTests(unittest.TestCase):
    def test_all_route_assignments_hit_exact_extrema(self) -> None:
        rng = np.random.default_rng(1417)
        a = rng.choice([-1, 1], size=(6, 2, 32))
        a[1, 0] = a[1, 1]
        t = rng.integers(0, 2, size=6)
        truth = rng.choice([-1, 1], size=(6, 32))
        truth[0] = a[0, t[0]]
        truth[2] = a[2, 1-t[2]]
        for k in range(7):
            losses = []
            for errors in combinations(range(6), k):
                c = t.copy()
                c[list(errors)] ^= 1
                out = routing_envelope(a, truth, t, c)
                losses.append(int((a[np.arange(6), c] != truth).sum()))
                self.assertEqual(out['action_errors'], losses[-1])
                self.assertEqual(out['switch_impact'][1], 0)
                self.assertLess(out['switch_impact'][2], 0)
            self.assertEqual((out['lower'], out['upper']), (min(losses), max(losses)))

    def test_exact_noisy_counts_by_enumerating_rows_and_flips(self) -> None:
        # First d rows differ. Among these, the first h have a wrong intended action.
        for n in range(1, 6):
            for d in range(n+1):
                for h in range(d+1):
                    for k in range(n+1):
                        picks = list(combinations(range(n), k))
                        counts = {}
                        for picked in picks:
                            for flips in product([0, 1], repeat=k):
                                support = sum((i >= h) ^ f for i, f in zip(picked, flips) if i < d)
                                key = (sum(i < d for i in picked), support)
                                p = F(3**(k-sum(flips)), 4**k * len(picks))
                                counts[key] = counts.get(key, F(0)) + p
                        self.assertEqual(votes(n, d, h, k, F(1, 4)), counts)

    def test_one_or_two_votes_and_prior_threshold(self) -> None:
        half = F(1, 2)
        for d in range(2, 16):
            for h in range(d+1):
                for flip in [F(0), F(1, 20), half]:
                    expected = flip + (1-2*flip)*F(h, d)
                    for k in [1, 2]:
                        self.assertEqual(map_error(votes(d, d, h, k, flip), half)['error'], expected)
        clean = votes(2, 2, 0, 2, F(0))
        self.assertEqual(map_error(clean, F(1, 363))['error'], 1)
        self.assertEqual(map_error(clean, F(1, 362))['error'], half)
        self.assertEqual(map_error(clean, F(1, 361))['error'], 0)

    def test_mean_feedback_gradient_changes_sign_at_calibrated_support(self) -> None:
        for p in [F(1, 20), F(1, 2), F(19, 20)]:
            threshold = (1+18*p)/20
            for offset in [-1, 0, 1]:
                a = threshold + F(offset, 100)
                v = mean_update({(1, 1): a, (1, 0): 1-a}, p)
                self.assertEqual((v > 0) - (v < 0), offset)

    def test_router_finite_informative_rows(self) -> None:
        # Verify posterior-induced weight increment, independent of committed option.
        features = np.array([[1., 0.], [0., 1.]])
        idx = np.array([2, 17])
        for signs in product([-1, 1], repeat=4):
            a = np.ones((2, 32), dtype=int)
            a[:, idx] = np.array(signs).reshape(2, 2)
            for goal in product([-1, 1], repeat=2):
                y = np.array(goal)
                miss = (a[:, idx] != y).sum(1)
                for w in (-2., 1.):
                    student = Router(2)
                    student.w[0] = w
                    action = student.offer(features, a, idx)
                    verdict = (action[idx] == y).tolist()
                    student.feedback(verdict)
                    old = np.exp(w)
                    updated = old * 19.**int(miss[1]-miss[0])
                    change = 2*(updated/(1+updated) - old/(1+old))
                    np.testing.assert_allclose(student.w, [w+change, -change], atol=1.e-13)
                    self.assertEqual(student.paid, 2)

    def test_metric_solver_constrained_optimum_including_dependent_rows(self) -> None:
        rng = np.random.default_rng(211)
        d = 8
        history = rng.normal(size=(d, 3))
        m = np.eye(d) + history @ history.T
        g = rng.normal(size=d)
        for r in [0, 1, 4, d]:
            a = rng.normal(size=(r, d))
            duplicate = np.vstack([a, a])
            actual = metric_step(m, duplicate, g)
            expected = -m @ g
            if r:
                expected += m @ a.T @ np.linalg.solve(a @ m @ a.T, a @ m @ g)
            np.testing.assert_allclose(actual, expected, atol=2.e-12, rtol=2.e-12)
            np.testing.assert_allclose(a @ actual, 0., atol=2.e-12)
            self.assertLessEqual(g @ actual, 1.e-12)
        with self.assertRaises(np.linalg.LinAlgError):
            metric_step(-m, a, g)

    def test_feasibility_is_not_optimality(self) -> None:
        obj = projection_example()
        self.assertGreater(obj['project_before']['drift'], 0)
        self.assertGreater(obj['project_after']['slope'], 0)
        self.assertAlmostEqual(obj['metric']['objective'], -.75)
        self.assertLess(obj['metric']['objective'], obj['double_projection']['objective'])
        changes = equal_step_example()
        self.assertGreater(changes['isotropic']['loss_change'], 0.)
        self.assertLess(changes['matched']['loss_change'], 0.)
        self.assertGreater(changes['reversed']['loss_change'], changes['isotropic']['loss_change'])
        for row in changes.values():
            self.assertAlmostEqual(float(np.linalg.norm(row['step'])), 1.)

    def test_cyclic_ties_match_e14_action_chooser(self) -> None:
        rng = np.random.default_rng(217)
        a = np.ones((2, 32), int)
        a[1, :16] *= -1
        self.assertEqual(cyclic_selection(a)[:2].tolist(), [17, 1])
        for act in [a, *(rng.choice([-1, 1], size=(k, 32)) for k in range(1, 11))]:
            observed = [choose_row(act, i) for i in range(32)]
            self.assertEqual(cyclic_selection(act).tolist(), [observed.count(i) for i in range(32)])

    def test_unseen_four_options_one_noisy_bit(self) -> None:
        for n in range(2, 6):
            for code in product(range(2), repeat=n):
                acc = sum(max(F(19 if x == y else 1, 20*n) for x in code) for y in (0, 1))
                bound = channel_bound(n, 1, F(1, 20))
                self.assertLessEqual(acc, bound)
                self.assertEqual(acc == bound, len(set(code)) == 2)

    def test_e14_woodbury_matches_dense_metric(self) -> None:
        rng = np.random.default_rng(218)
        d = 28
        u = rng.normal(size=(16, d))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        g = rng.normal(size=d)
        for rows in (0, 1, 7):
            a = rng.normal(size=(rows, d))
            for history in (u[:0], u):
                m = np.linalg.solve(np.eye(d) + 4*history.T @ history, np.eye(d))
                actual = direction(g, list(history), list(a))
                np.testing.assert_allclose(actual, -metric_step(m, a, g), atol=1.e-12, rtol=1.e-12)

    def test_four_candidate_marginal_gradient_on_every_partition(self) -> None:
        prior = np.array([.1, .2, .3, .4])
        features = np.eye(4, WIDTH)
        query = Query(np.arange(4), features, False, 0)
        for signs in product([-1, 1], repeat=4):
            actions = np.tile(np.asarray(signs)[:, None], (1, 32))
            reader = Reader()
            reader.w[:4] = np.log(prior)
            before = reader.w.copy()
            choice, action, k = reader.offer(query, actions, 9)
            self.assertEqual(choice, 3)
            result = reader.settle(bool(action[k] == 1))
            ok = actions[:, k] > 0
            if ok.all() or not ok.any():
                self.assertFalse(result['information'])
                np.testing.assert_array_equal(reader.w, before)
                continue
            q = prior[ok].sum()
            post = 19*q/(1+18*q)
            vector = (prior[ok] @ features[ok])/q - (prior[~ok] @ features[~ok])/(1-q)
            g = (post-q)*vector
            step = g * min(2., 1./np.linalg.norm(g))
            np.testing.assert_allclose(reader.w-before, step, atol=1.e-12, rtol=1.e-12)
            self.assertEqual(reader.clock, 1)


if __name__ == '__main__':
    unittest.main()
