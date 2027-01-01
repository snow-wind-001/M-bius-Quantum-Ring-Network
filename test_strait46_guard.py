"""Offline tests for the shared E46 update and old/new scoring contract."""

from __future__ import annotations

import unittest

import numpy as np

from analysis import strait46_guard_exam as exam
from analysis import strait46_guard_score as score
from analysis import strait46_guard_slack as slack
from mqr.studies import strait46_guard as guard


class SharedTest(unittest.TestCase):
    def test_unit_key_and_shared_rank(self):
        x = guard.key(0, 2)
        np.testing.assert_allclose(guard.readout(x)@guard.readout(x).T, np.eye(3), atol=1.e-14)
        np.testing.assert_array_equal(guard.key(0, 2), x)
        self.assertGreater(np.linalg.norm(guard.key(0, 2, 1)-guard.key(0, 2, 2)), .1)
        with self.assertRaises(ValueError):
            guard.key(0, 2, 0)

    def test_signed_receipt(self):
        p = np.full(6, 1./6)
        z = np.array([.3, -.2, .4])
        post = guard.condition(p, z)
        np.testing.assert_allclose(post[:3]+post[3:], 1./3, atol=1.e-14)
        np.testing.assert_allclose(guard.condition(p, -z), np.roll(post, 3), atol=1.e-14)
        self.assertGreater(np.linalg.norm(post[:3]-post[3:]), .3)

    def test_projection_with_duplicate_row(self):
        k = guard.readout(guard.key(0, 1))
        a = np.array([k[0], k[0]])
        kp, rank = guard.tangent(k, a)
        self.assertEqual(rank, 1)
        np.testing.assert_allclose(kp@a.T, 0., atol=1.e-13)
        np.testing.assert_allclose(kp[1:], k[1:], atol=1.e-13)

    def test_lift_matches_minimum_norm_until_cap(self):
        g = np.random.default_rng(4630)
        k = guard.readout(guard.key(2, 0, 8))
        a = g.normal(size=(15, 42))
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        residual = np.array([.4, .2, .1])
        step, rank, capped = guard.proposal('lift', np.zeros(42), k, residual, a, np.zeros(15))
        target = np.linalg.lstsq(np.vstack((a, k)), np.r_[np.zeros(15), residual], rcond=None)[0]
        self.assertTrue(capped)
        self.assertEqual(rank, 15)
        np.testing.assert_allclose(step, target*np.linalg.norm(residual)/np.linalg.norm(target),
                                   atol=1.e-12)
        np.testing.assert_allclose(a@step, 0., atol=1.e-12)

    def test_conflicting_full_rank_address_cannot_change(self):
        k = guard.readout(guard.key(2, 1))
        for mode in ('project', 'lift'):
            step, rank, _ = guard.proposal(mode, np.zeros(42), k, np.ones(3), k, np.ones(3))
            self.assertEqual(rank, 3)
            np.testing.assert_array_equal(step, np.zeros(42))

    def test_paid_history_budget_and_no_read_during_inference(self):
        x = guard.key(1, 2)
        learner = guard.Shared('plain')
        learner.begin(x)
        with self.assertRaises(ValueError):
            learner.close()
        np.testing.assert_array_equal(learner.predict(x), np.zeros(3))
        for i in range(4):
            learner.update(np.array([.2, .4, -.7]), i % 2)
            np.testing.assert_allclose(learner.predict(x), learner.post[:3]-learner.post[3:])
        with self.assertRaises(ValueError):
            learner.update(np.ones(3), 1)
        learner.close()
        original = learner.predict(x)
        learner.anchors.blocks.clear()
        np.testing.assert_array_equal(learner.predict(x), original)

    def test_write_budget_and_old_rows_recover(self):
        rng = np.random.default_rng(46123)
        source = []
        bank = guard.Anchors()
        for i in range(18):
            x = guard.key(i % 3, i % 2, i+1)
            z = rng.normal(size=3)
            z /= np.linalg.norm(z)
            bank.write(x, z, .2)
            source.append(np.r_[x, z, .2])
            np.testing.assert_allclose(bank.rows(), source, atol=1.e-13)
        self.assertEqual(len(bank.blocks), 3)
        with self.assertRaises(ValueError):
            bank.write(x, np.zeros(3), 1.)
        self.assertEqual(len(bank.blocks), 3)

    def test_finite_steps_preserve_anchors(self):
        g = np.random.default_rng(4609)
        for policy in ('project', 'lift', 'slack', 'preserve'):
            model = (guard.Shared(policy) if policy in guard.PROTECTED
                     else slack.OneSided(policy))
            protected = []
            for i in range(18):
                x = guard.key(i % 3, i % 2, i+1)
                model.begin(x)
                cards = []
                for _ in range(4):
                    card = g.normal(size=3)
                    cards.append(card/np.linalg.norm(card))
                    step = model.update(card, 1)
                    self.assertLessEqual(step['norm'], step['raw']+1.e-12)
                    for old_key, normal, margin in protected:
                        new = normal@model.predict(old_key)
                        if policy in guard.PROTECTED:
                            self.assertAlmostEqual(new, margin, places=9)
                        else:
                            self.assertGreaterEqual(new, .75*margin-1.e-9)
                scores = [(a@model.predict(x), a) for a in cards]
                good = [(m, a) for m, a in scores if m > 1.e-7]
                margin = model.close()
                if good:
                    best, a = min(good, key=lambda pair: pair[0])
                    self.assertAlmostEqual(best, margin, places=12)
                    protected.append((x, a, best))
            self.assertGreater(len(protected), 4)

    def test_halfspace_solution_and_infeasible_target(self):
        k = guard.readout(guard.key(1, 1, 4))
        a = k[:1]
        theta = a[0].copy()
        for policy in ('slack', 'preserve'):
            delta, info = slack.step(policy, theta, k, np.array([-2., 0., 0.]), a, np.ones(1))
            self.assertAlmostEqual(a[0]@(theta+delta), .75)
            self.assertEqual(info['fallback'], int(policy == 'preserve'))
            self.assertEqual(info['breach'], 1)

    def test_halfspace_keeps_feasible_gain(self):
        k = guard.readout(guard.key(0, 0))
        a = k[:1]
        theta = a[0].copy()
        residual = np.array([.8, .1, 0.])
        direction, info = slack.step('slack', theta, k, residual, a, np.ones(1))
        np.testing.assert_allclose(direction, k.T@residual)
        self.assertEqual(info['rounds'], 0)


class GradingTest(unittest.TestCase):
    def test_ties_at_both_boundaries(self):
        contrast = np.zeros((43200, 3))
        contrast[:4, 0] = [-1.e-12, 1.e-12, -1.001e-12, 1.001e-12]
        truth = np.zeros(43200, bool)
        truth[[0, 3]] = True
        ties = np.zeros_like(truth)
        ties[[0, 2]] = True
        count = exam.hit_counts(np.array([[1., 0., 0.]]), contrast, ties, truth)
        self.assertEqual(count.sum(), 43200)

    def test_suffix_ignores_padding_and_keeps_partial_loss(self):
        hit = np.zeros((18, 18, 73, 120), np.uint16)
        hit[:, :, :37] = 300
        hit[:, 0, 3] = 200
        fees = np.full((18, 18), 2)
        fresh, stale, starts, ends = score.slices(hit, fees)
        self.assertTrue((fresh[:, 0] == 300).all())
        self.assertTrue((stale[ends] == 300).all())
        low = np.minimum.reduceat(stale.sum(-1), starts).reshape(18, 15)
        self.assertTrue((low[:, 0] == 24000).all())
        self.assertTrue((low[:, 1:] == 36000).all())
        stats = score.draws(hit, fees, np.ones((1, 18)), np.ones((1, 120)))
        self.assertAlmostEqual(stats['old_loss'][0], 100./(360*15))
        self.assertAlmostEqual(stats['old_secure'][0], 14./15)

    def test_failed_return_is_not_first_passage(self):
        results = np.array([[0, 34560, 0, 34600, 0], [34560, 0, 0, 35000, 35000]])
        first, stable = score.deadline(results)
        np.testing.assert_array_equal(first, [1, 0])
        np.testing.assert_array_equal(stable, [5, 3])


if __name__ == '__main__':
    unittest.main()
