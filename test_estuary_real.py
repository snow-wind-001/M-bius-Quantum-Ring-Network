"""Deterministic, offline tests for E21 purchase decisions and signed filtering."""
import unittest

import numpy as np

from experiments.estuary_real import Group, evaluate, timeline, unused19, unused20
from experiments.estuary_real_followup import sessions
from mqr.studies.estuary_real import Filter, posterior, request, table, value


def data(n: int = 20) -> tuple:
    rng = np.random.default_rng(21902)
    j = np.arange(220)
    people = {i: np.stack((0*j+i, j, rng.integers(1, 6, len(j)), i+j//2), 1)
              for i in range(n)}
    cohort = Group.make([list(people.values())], 12, set())
    features = np.column_stack((np.ones(len(j)), rng.normal(size=(len(j), 3))))
    rates = rng.uniform(.1, .9, (len(j), 3))
    probs = table(features, rates, .6, .1)
    return cohort, probs, np.arange(16), np.array([.0001, .0003, .0005]), people


class TestEstuaryReal(unittest.TestCase):
    def test_brier_value_is_expected_update(self):
        rng = np.random.default_rng(5)
        q = rng.dirichlet(np.ones(7), size=5)
        tests = rng.uniform(.1, .9, (5, 13, 7))
        offers = rng.uniform(.1, .9, (5, 4, 7))
        prior = (q[:, None] * tests).sum(2)
        reduction = value(q, tests, offers)
        for i, probe in enumerate(offers.transpose(1, 0, 2)):
            yes = (probe*q).sum(1)
            exact = np.zeros(5)
            for outcome, prob in [(True, yes), (False, 1.-yes)]:
                update = posterior(q, probe, np.full(5, outcome))
                forecast = (update[:, None]*tests).sum(2)
                exact += prob*((forecast-prior)**2).mean(1)
            np.testing.assert_allclose(reduction[:, i], exact, atol=1.e-14, rtol=0.)

    def test_prefix_causal_and_equal_fees(self):
        rng = np.random.default_rng(214)
        q = rng.dirichlet(np.ones(7), size=45)
        probes = rng.uniform(.01, .99, (len(q), 14, 7))
        films = rng.uniform(.01, .99, (len(q), 4, 7))
        cuts = np.array([.0005, .003, .01])
        mask, _ = request(q, probes, films, cuts)
        fixed, _ = request(q, probes, films, cuts, 'uniform')
        self.assertTrue(mask[:, 0].all())
        np.testing.assert_array_equal(mask.sum(1), fixed.sum(1))
        for n in (1, 2, 3):
            altered = films.copy()
            altered[:, n:] = .2
            a, _ = request(q, probes, altered, cuts)
            np.testing.assert_array_equal(a[:, :n], mask[:, :n])

    def test_signed_filter_and_archive(self):
        rng = np.random.default_rng(841)
        p = Filter(3, 5)
        expected = p.current()
        old = np.array([0, 2, 1])
        p.save(old)
        for i in range(17):
            paid = np.arange(3) != i%3
            likelihood = rng.uniform(.12, .94, (2, 5))
            truth = rng.random(2) > .5
            expected[paid] = posterior(expected[paid], likelihood, truth)
            p.pay(likelihood, truth, paid)
            np.testing.assert_allclose(p.current(), expected, atol=1.e-14, rtol=0.)
        p.save((old+1)%3)
        np.testing.assert_allclose(p.read(old), .2, atol=1.e-14, rtol=0.)
        np.testing.assert_allclose(p.read((old+1)%3), expected, atol=1.e-14, rtol=0.)
        self.assertEqual(p.paid, 34)

    def test_unbought_answers_and_exam_do_not_leak(self):
        c, p, probes, cuts, _ = data()
        before = evaluate(c, p, .5, probes, cuts, revisit=True)
        self.assertLess(before['stats']['paid'], c.n*12)
        for j in range(3):
            missing = ~before['mask'][:, j]
            c.rows[2*j][:, :, 2][missing] = 99
            c.rows[2*j+1][:, :, 2] = 99
            c.rows[6+j][:, :, 2] = 99
        after = evaluate(c, p, .5, probes, cuts, revisit=True)
        for name in ('mask', 'bill', 'history', 'score', 'archive'):
            np.testing.assert_array_equal(before[name], after[name])
        self.assertGreater(abs(before['brier']-after['brier']).max(), .01)
        self.assertGreater(abs(before['recall']-after['recall']).max(), .01)

    def test_current_feedback_cannot_buy_more_in_same_course(self):
        c, p, probes, cuts, _ = data()
        before = evaluate(c, p, .5, probes, cuts)
        c.rows[2][:, :, 2] = 99
        after = evaluate(c, p, .5, probes, cuts)
        np.testing.assert_array_equal(before['mask'][:, 1], after['mask'][:, 1])
        np.testing.assert_array_equal(before['brier'][:, 0], after['brier'][:, 0])
        self.assertGreater(abs(before['history']-after['history']).max(), 1.e-4)

    def test_carry_only_changes_prediction(self):
        c, p, probes, cuts, _ = data()
        old = evaluate(c, p, .5, probes, cuts)
        retained = evaluate(c, p, .5, probes, cuts, previous=old['history'])
        np.testing.assert_array_equal(old['mask'], retained['mask'])
        self.assertGreater(abs(old['initial']-retained['initial']).max(), 1.e-4)
        self.assertGreater(abs(old['brier']-retained['brier']).max(), 1.e-4)

    def test_future_sessions_and_ties(self):
        c, _, _, _, people = data()
        for new in sessions(c, people, 1000, 912):
            end = dict(c.rows[-1][:, -1][:, [0, 3]])
            self.assertTrue(all(end[uid] < time for uid, _, _, time in new.rows[0][:, 0]))
            c = new
        steps = timeline(people[0])
        self.assertTrue(all(x[-1, 3] < y[0, 3] for x, y in zip(steps, steps[1:])))

    def test_prior_windows_excluded(self):
        j = np.arange(400)
        u = np.stack((0*j, j, 1+j%5, j), 1)
        self.assertEqual(unused20(u)[0, 3], 84)
        self.assertEqual(unused19(u, j%2)[0, 3], 135+68+100)
        self.assertEqual(unused20(u[:31])[0, 3], 30)
        self.assertEqual(unused20(u[:28])[0, 3], 0)


if __name__ == '__main__':
    unittest.main()
