"""E18 chronological feedback contracts. Synthetic ratings, no external cache."""
import unittest

import numpy as np

from experiments.sound_human import (
    HISTORIES, Spending, allowance, blank, build, moment, path, replay, start_model, teach,
)
from experiments.sound_human_match import fixed_slot, simultaneous, synchronized
from experiments.sound_human_later import subsequent


class TestTiming(unittest.TestCase):
    def setUp(self):
        key = np.arange(1, 161)
        self.records = np.column_stack((np.ones_like(key), key, key%5+1, key*19))
        self.domains = np.where(np.arange(161) % 80 <= 40, 0, 1)
        self.batch = build([(0, self.records)], self.domains, False)
        self.data = self.batch.data
        rng = np.random.default_rng(9212)
        self.x = np.column_stack((np.ones(161), rng.normal(size=(161, 12))*.2))
        self.counts = np.full(161, 2)
        self.base = np.full(161, .61)
        self.target = np.full(161, .2)
        self.roots = {k: teach(self.data, k, self.x, self.base, self.counts) for k in HISTORIES}

    def simulate(self, h=24, bill=13, **kw):
        return replay(self.batch, self.roots[h], h, np.array([bill]),
                      self.x, self.counts, self.base, self.target, **kw)

    def test_blocks(self):
        self.assertEqual(self.data.source.shape, (1, 24, 4))
        self.assertEqual(self.data.revisit.shape, (1, 12, 4))
        self.assertEqual(self.data.support.shape, (1, 16, 4))
        self.assertEqual(self.data.test.shape, (1, 16, 4))
        self.assertEqual(len(path(self.records[:67], self.domains, None)), 13)
        self.assertEqual(len(path(self.records[:68], self.domains, None)), 14)

    def test_ties(self):
        self.records[8, 3] = self.records[7, 3]
        route = path(self.records, self.domains, None)
        self.assertEqual(route[1][0, 1], 10)
        self.assertTrue(all(a[-1, 3] < b[0, 3] for a, b in zip(route, route[1:])))
        with self.assertRaises(ValueError):
            path(self.records[::-1], self.domains, None)

    def test_domains(self):
        batch = build([(0, self.records)], self.domains, True)
        self.assertEqual(batch.data.n, 2)
        for j in range(2):
            for v in (batch.data.source, batch.data.revisit):
                self.assertTrue((self.domains[v[j, :, 1]] == j).all())
            for v in (batch.data.support, batch.data.test):
                self.assertTrue((self.domains[v[j, :, 1]] == 1-j).all())
        np.testing.assert_array_equal(batch.data.by_person(np.array([.1, .9])), [.5])

    def test_next_window_avoids_crossed_history(self):
        latest = max(path(self.records, self.domains, k)[-1][-1, 3] for k in (None, 0, 1))
        self.records[self.records[:, 3] == latest+19, 3] = latest
        rows = subsequent([(0, self.records[:40]), (1, self.records)], self.domains)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][0], 1)
        self.assertEqual(rows[0][1][0, 3], latest+38)

    def test_old_choice_bounded(self):
        prior = blank(1, self.x, self.counts).prior[:-1]
        m = moment(self.x, self.counts)
        quotas = [allowance(self.roots[h].cov, prior, m)[0] for h in HISTORIES]
        self.assertEqual(quotas[0], 16)
        self.assertTrue((np.diff(quotas) <= 0).all())
        np.testing.assert_array_equal(allowance(np.zeros_like(self.roots[0].cov), prior, m), [0])

    def test_actual_prior(self):
        root = self.roots[24]
        learner = start_model(1, self.x, self.counts, root, 24, 'pool')
        mean = start_model(1, self.x, self.counts, root, 24, 'mean')
        metric = start_model(1, self.x, self.counts, root, 24, 'metric')
        fresh = start_model(1, self.x, self.counts, root, 24, 'reset')
        np.testing.assert_allclose(learner.mean, mean.mean)
        np.testing.assert_allclose(learner.cov, metric.cov)
        np.testing.assert_allclose(mean.cov, fresh.cov)
        np.testing.assert_allclose(fresh.mean, metric.mean)
        self.assertFalse(np.allclose(learner.cov, fresh.cov))
        self.assertFalse(np.allclose(learner.mean, fresh.mean))
        self.assertTrue((np.linalg.eigvalsh(learner.cov) > 0.).all())
        self.assertEqual(learner.mean[0, -1], 0.)

    def test_masks_ignore_answers(self):
        own, _, _ = self.simulate()
        ghost, _, _ = self.simulate(dry=True)
        self.data.support[:, :, 2] = 5
        changed, _, _ = self.simulate()
        np.testing.assert_array_equal(own, ghost)
        np.testing.assert_array_equal(own, changed)

    def test_unpaid_labels_invisible(self):
        ask, vals, _ = self.simulate()
        self.data.support[:, :, 2][~ask] = 5
        _, after, _ = self.simulate()
        np.testing.assert_array_equal(vals['brier'], after['brier'])

    def test_unpaid_old_labels_invisible(self):
        expected = self.roots[8]
        self.data.source[:, :16, 2] = 5
        current = teach(self.data, 8, self.x, self.base, self.counts)
        np.testing.assert_array_equal(expected.mean, current.mean)
        np.testing.assert_array_equal(expected.cov, current.cov)

    def test_future_perturbation(self):
        ask, _, before = self.simulate()
        self.data.test[:, 8:, 2] = 1
        self.data.support[:, 8:, 1] = 50
        self.data.support[:, 8:, 2] = 1
        ask2, _, after = self.simulate()
        np.testing.assert_array_equal(ask[:, :8], ask2[:, :8])
        self.assertEqual(before['brier_by_round'][:2], after['brier_by_round'][:2])

    def test_old_queries_isolated(self):
        mask, scores, ledger = self.simulate()
        self.data.revisit[:, :, 2] = 1
        mask2, after, book = self.simulate()
        np.testing.assert_array_equal(mask, mask2)
        np.testing.assert_array_equal(scores['brier'], after['brier'])
        self.assertNotEqual(scores['revisit'][0], after['revisit'][0])
        self.assertEqual(ledger['checks'], 12*13)
        self.assertEqual(book['max_drift'], 0.)

    def test_empty_bill(self):
        mask, _, ledger = self.simulate(bill=0)
        self.assertFalse(mask.any())
        self.assertEqual(ledger['checks'], 0)
        self.assertEqual(ledger['committed_steps'], 0)
        self.assertEqual(ledger['total'], 24)

    def test_exact_replay(self):
        loss, decisions = synchronized(self.batch, self.roots, np.array([13]), self.x,
                                       self.counts, self.target)
        main, values, _ = self.simulate()
        np.testing.assert_array_equal(decisions, main)
        np.testing.assert_allclose(loss[24], values['brier'], rtol=0., atol=1.e-13)
        for h in HISTORIES:
            _, end, _ = self.simulate(h=h, bill=16)
            fixed, _ = synchronized(self.batch, self.roots, np.array([16]), self.x,
                                    self.counts, self.target)
            np.testing.assert_allclose(fixed[h], end['brier'], rtol=0., atol=1.e-13)


class TestSpending(unittest.TestCase):
    def test_exact_quota(self):
        for active in (False, True):
            limits = np.arange(17)
            policy = Spending(limits, active)
            rng = np.random.default_rng(77177)
            for j in range(16):
                policy.choose(rng.random(17), np.ones(17), 'sound', None)
                if j%4 == 3:
                    np.testing.assert_array_equal(policy.used, (1+j//4)*limits//4)
            with self.assertRaises(ValueError):
                policy.choose(np.zeros(17), np.ones(17), 'sound', None)

    def test_disallowed_override(self):
        with self.assertRaises(ValueError):
            Spending(np.array([17]), True)
        policy = Spending(np.array([8]), False)
        with self.assertRaises(ValueError):
            policy.choose(np.ones(1), np.ones(1), 'sound', np.array([True]))

    def test_plan_counts(self):
        limits = np.arange(17)
        mask = np.stack([fixed_slot(limits, j) for j in range(16)])
        np.testing.assert_array_equal(mask.sum(0), limits)
        np.testing.assert_array_equal(mask[:8, 12], [1, 0, 1, 1, 0, 1, 1, 1])

    def test_zero_dispersion(self):
        scores = np.full((3, 36), .123)
        weights = np.ones((5, 3))/3
        result = simultaneous(scores, 35, weights)
        for key in ('raw', 'standardized'):
            self.assertEqual(result[key]['minimum'], [8]*4)
            self.assertEqual(result[key]['upper'][-1][-1], 0.)


if __name__ == '__main__':
    unittest.main()
