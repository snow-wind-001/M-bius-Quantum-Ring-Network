"""Offline checks for selective fixed-key certificates and passive tape ceilings."""
from __future__ import annotations

from fractions import Fraction
from itertools import product
import unittest

from analysis.sail_theory import MASKS, ceiling, probe
from analysis.sound_theory import P, PriorStop, coverage, exact_tree, full_tape, natural, necessary, score
from analysis.sound_theory_transfer import combine, triplet
from mqr.studies.keel_agent import ALL
from mqr.studies.sound_theory import ALPHA, RATIO, Certificate, family_bound, thresholds


class CertificateTests(unittest.TestCase):
    def test_discrete_spending(self) -> None:
        for hint in (None, *range(16)):
            levels = thresholds(hint)
            self.assertLessEqual(family_bound(levels), ALPHA)
            self.assertEqual(levels.count(3), 16 if hint is None else 15)
            if hint is not None:
                self.assertEqual(levels[hint], 2)
        self.assertGreater(family_bound((2, 2)+(3,)*14), ALPHA)
        self.assertGreater(family_bound((1,)+(3,)*15), ALPHA)

    def test_multiple_episodes_and_alphas(self) -> None:
        for n in (1, 3, 48, 1000):
            for h in (None, 7):
                self.assertLessEqual(n*family_bound(thresholds(h, ALPHA/n)), ALPHA)
        for bad in (0, 1, -1):
            with self.assertRaises(ValueError):
                Certificate(1, Fraction(bad))
        with self.assertRaises(ValueError):
            Certificate(16)

    def test_input_and_receipt_validation(self) -> None:
        agent = Certificate()
        with self.assertRaises(ValueError):
            agent.settle(True)
        for row in ((0, 0), (ALL, ALL), (ALL, -1)):
            with self.assertRaises(ValueError):
                agent.offer(row)
        _, buy = agent.offer((ALL, probe(0)))
        self.assertTrue(buy)
        with self.assertRaises(ValueError):
            agent.offer((ALL, probe(0)))
        for bad in (None, 1, 'yes'):
            with self.assertRaises(ValueError):
                agent.settle(bad)
        self.assertEqual(agent.paid, 0)
        self.assertIsNone(agent.settle(True))
        self.assertEqual((agent.calls, agent.paid), (1, 1))

    def test_phase_blindness_and_unpaid_abstention(self) -> None:
        agent = Certificate()
        row = probe(0)
        for _ in range(3):
            choice, buy = agent.offer((ALL, row))
            self.assertTrue(buy)
            agent.settle(choice == 0)
        self.assertEqual(agent.live, tuple(range(0, 16, 2)))
        for _ in range(50):
            self.assertEqual(agent.offer((ALL, row)), (0, False))
            with self.assertRaises(ValueError):
                agent.settle(True)
            self.assertIsNone(agent.settle(None))
        self.assertEqual(agent.paid, 3)
        self.assertIsNone(agent.answer)

    def test_truth_survives_clean_and_every_stop_is_absorbing(self) -> None:
        for truth in range(16):
            for hint in (None, truth ^ 2):
                agent = Certificate(hint)
                paid_at_stop = None
                for m in MASKS*4:
                    row = probe(m)
                    before = set(agent.live)
                    action, buy = agent.offer((ALL, row))
                    if paid_at_stop is not None:
                        self.assertFalse(buy)
                    answer = agent.settle(action == (row >> truth & 1) if buy else None)
                    self.assertLessEqual(set(agent.live), before)
                    self.assertIn(truth, agent.live)
                    if answer is not None and paid_at_stop is None:
                        paid_at_stop = agent.paid
                self.assertEqual(agent.answer, truth)
                self.assertEqual(agent.paid, paid_at_stop)

    def test_ever_lost_probability_by_enumeration(self) -> None:
        rows = tuple(probe(m) for m in MASKS[:7])
        for hint in (0, None):
            exact = exact_tree(rows, 5, hint)
            error = Fraction()
            for tape in product((False, True), repeat=7):
                agent = Certificate(hint)
                for row, flip in zip(rows, tape, strict=True):
                    a, purchase = agent.offer((ALL, row))
                    agent.settle((a == (row >> 5 & 1)) ^ flip if purchase else None)
                if 5 not in agent.live:
                    error += P**sum(tape)*(1-P)**(7-sum(tape))
            self.assertEqual(Fraction(exact['lost']), error)
            self.assertLessEqual(error, family_bound(thresholds(hint)))

    def test_walk_bound_by_finite_barrier(self) -> None:
        # Stop at +r or -b. Recurse on boundaries by exact harmonic interpolation.
        for r, b in product((1, 2, 3), (1, 3, 17)):
            def hit(i):
                return (RATIO**(-i)-RATIO**b)/(RATIO**(-r)-RATIO**b)
            self.assertEqual(hit(r), 1)
            self.assertEqual(hit(-b), 0)
            self.assertLess(hit(0), RATIO**r)
            for i in range(1-b, r):
                self.assertEqual(hit(i), P*hit(i+1)+(1-P)*hit(i-1))


class TapeTests(unittest.TestCase):
    def test_fixed_order_matches_perfect_code(self) -> None:
        rows = tuple(probe(m) for m in MASKS)
        for n in range(9):
            self.assertEqual(Fraction(full_tape(rows[:n])['success']), ceiling(n, 16))

    def test_clock_advances_on_free_disagreements_only(self) -> None:
        values = tuple(probe(m) for m in MASKS)
        self.assertEqual(coverage(values), [4]*16)
        self.assertEqual(coverage(values[:7]), [3]*16)
        self.assertEqual(coverage((values[0],)*50), [0]*16)

    def test_complete_alias_and_missing_evidence(self) -> None:
        row = probe(0)
        values = full_tape((row,)*8)
        self.assertEqual(values['classes'], 2)
        self.assertLess(Fraction(values['success']), Fraction(1, 8))
        self.assertEqual(Fraction(full_tape(())['success']), Fraction(1, 16))

    def test_real_board_tapes_reproducible(self) -> None:
        rows = natural(18601)
        self.assertEqual(rows, natural(18601))
        self.assertEqual(len(rows), 32)
        self.assertTrue(all(row.bit_count() == 8 for row in rows))
        self.assertNotEqual(rows, natural(18602))

    def test_wrong_hint_single_agreement_stops_baseline(self) -> None:
        row = probe(0)
        prior = PriorStop(2)
        self.assertEqual(prior.offer((ALL, row)), (0, True))
        prior.settle(True)
        self.assertEqual(prior.answer, 2)
        certified = Certificate(2)
        self.assertEqual(certified.offer((ALL, row)), (0, True))
        self.assertIsNone(certified.settle(True))

    def test_failed_stops_counted(self) -> None:
        row = probe(0)
        values = score(Certificate(), (row,)*32, 6, (False,)*32)
        self.assertEqual(values[-1], [3, 0, 0, 1, 1., 33, 8])

    def test_cost_bound(self) -> None:
        self.assertAlmostEqual(necessary(.01, 0), 5.769249342774969)
        self.assertEqual(necessary(0, 1), 0.)
        self.assertEqual(necessary(0, 0, 0), 0.)
        with self.assertRaises(ValueError):
            necessary(.5, .6)

    def test_transfer_requires_two_closed_requests(self) -> None:
        self.assertIsNone(combine(None, 0))
        self.assertIsNone(combine(3, None))
        for a, b in product(range(16), repeat=2):
            self.assertEqual(combine(a, b), (a & 1) | (b & 14))

    def test_transfer_cost_for_every_branch(self) -> None:
        history, values = triplet(18801)
        for row in values.reshape(-1, values.shape[-1]):
            self.assertEqual(row[0]+history[0], row[-1])
            self.assertEqual(row[1]+row[2]+row[3], 1)


if __name__ == '__main__':
    unittest.main()
