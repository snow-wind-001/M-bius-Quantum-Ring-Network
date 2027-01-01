"""Engine B offline tests with no external teacher or stored student traces."""
from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from experiments import cove_engine_query as sim
from experiments.cove_engine_query_score import alternate, gates, paid_times
from mqr.studies.arc_engine import rank_receipt
from mqr.studies.cove_engine import D, Student
from mqr.studies.cove_engine_query import Query


class CoveQueryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(377772)
        cls.source = Student()
        for _ in range(6):
            x = rng.normal(size=(16, D))
            cls.source.learn(x, rank_receipt(x[:, 3] - x[:, 1]))

    def setUp(self):
        self.x = np.random.default_rng(377771).normal(size=(16, D))
        self.student, self.query = sim.make(self.source, 37701, 'ask')

    def test_sylvester_reduction_before_and_after_purchase(self):
        for _ in range(2):
            self.assertAlmostEqual(alternate(self.query, self.x), self.query.score(self.x), places=10)
            self.student.learn(self.x, rank_receipt(self.x[:, 0]))
            self.query.refresh()

    def test_zero_contrast_refused(self):
        x = np.tile(self.x[0], (16, 1))
        buy, gain = sim.decide(14, 4, 'ask', self.query, x, .01, set())
        self.assertFalse(buy)
        self.assertAlmostEqual(gain, 0., places=12)

    def test_menu_order_and_common_offset(self):
        gain = self.query.score(self.x)
        self.assertAlmostEqual(gain, self.query.score(self.x[::-1]), places=10)
        self.assertAlmostEqual(gain, self.query.score(self.x + self.x[0]), places=10)

    def test_paid_knowledge_changes_novelty(self):
        before = self.query.score(self.x)
        ranks = rank_receipt(self.x[:, 0])
        self.student.learn(self.x, ranks)
        with self.assertRaises(ValueError):
            self.query.score(self.x)
        self.query.refresh()
        self.assertNotAlmostEqual(before, self.query.score(self.x))

    def test_non_eligible_turn_skips_entirely(self):
        for j, k in ((14, 1), (20, 0), (21, 0)):
            self.assertEqual(sim.decide(j, k, 'ask', None, self.x, 0., set()), (False, None))

    def test_physical_queries_match_threshold(self):
        for price, number in ((0., 4), (1.e8, 0)):
            model, query = sim.make(self.source, 37701, 'ask')
            with patch.object(sim.history.teacher, 'receipt', return_value=list(range(16))) as spy:
                game = sim.game(37701, 14, 'ask', model, query, price, set(), None, None)
            self.assertEqual(spy.call_count, number)
            self.assertEqual(sum(e['buy'] for e in game['events']), number)
            self.assertEqual(model.updates, number)
            self.assertEqual(game['history'][-2:], [100, 100])

    def test_oracle_yoking_respects_count(self):
        schedule = [(j, k) for j in range(14, 22) for k in range(8)]
        for n in range(25):
            self.assertEqual(sum(sim.decide(j, k, 'random', None, self.x, 0., set(range(n)))[0]
                                 for j, k in schedule), n)

    def test_cost_index_retains_never_reached(self):
        costs = [0] * 4 + [1] * 7 + [2] * 14
        times = paid_times(np.array([0, 3, 4, 11, 24, 25]), costs)
        np.testing.assert_array_equal(times, [0, 0, 1, 2, 2, 25])

    def test_less_payment_does_not_establish_noninferiority(self):
        diff = {k: dict(cost=[-1., -2., -.1], end=[-.003, -.012, .007],
                        worst=[0., -.002, .002]) for k in ('reset', 'half', 'random')}
        est = dict(ask=dict(gain=[.02, .01, .03]))
        self.assertFalse(any(gates(diff, est).values()))
        diff['half']['end'][1] = -.009
        self.assertTrue(gates(diff, est)['half'])


if __name__ == '__main__':
    unittest.main()
