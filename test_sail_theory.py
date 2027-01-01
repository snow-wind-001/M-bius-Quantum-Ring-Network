"""Offline protocol tests for fixed-key calibration and selective change evidence."""
from __future__ import annotations

from fractions import Fraction
from itertools import product
import unittest

from analysis.sail_theory import (
    Alarm, MASKS, P, PAIR, audit_cycle, brier_contrast, calibration, ceiling,
    decode, missed, opening, probe, route_example, scan_plan, stopping,
    verify_adaptive, words,
)
from mqr.studies.keel_agent import ALL


class CalibrationTests(unittest.TestCase):
    def test_independent_coordinate_oracle(self) -> None:
        for mask in MASKS:
            history = opening(mask)
            self.assertEqual(len(set(history)), 8)
            row = probe(mask)
            for k in range(16):
                x, y = divmod(history[-1-k//2], 10)
                distance = [(x-a//10)**2+(y-a%10)**2 for a in PAIR]
                self.assertNotEqual(distance[0], distance[1])
                preferred = int(distance[1] < distance[0]) ^ (k & 1)
                self.assertEqual(row >> k & 1, preferred)

    def test_all_single_errors(self) -> None:
        for k, w in enumerate(words(MASKS[:7])):
            for i in range(8):
                noisy = w ^ ((1 << i) if i < 7 else 0)
                bits = tuple(noisy >> j & 1 for j in range(7))
                self.assertIsNone(decode(bits[:5]))
                self.assertEqual(decode(bits[:6]), k if i >= 6 else None)
                self.assertEqual(decode(bits), k)

    def test_punctures_meet_ceiling(self) -> None:
        for n, d in enumerate((0, 0, 0, 0, 1, 1, 2, 3, 4)):
            row = calibration(MASKS[:n], tuple(range(16)))
            self.assertEqual(row['distance'], d)
            self.assertEqual(sum(map(Fraction, row['winners_by_fault'])), 1 << n)
            self.assertEqual(Fraction(row['exact_success']), ceiling(n, 16))

    def test_both_known_factor_problems(self) -> None:
        for direction in (0, 1):
            row = calibration(MASKS[1:7], tuple(range(direction, 16, 2)))
            self.assertEqual(row['winners_by_fault'], ['8', '48', '8', '0', '0', '0', '0'])
        for k in range(0, 16, 2):
            row = calibration((0, 0, 0), (k, k+1))
            self.assertEqual(Fraction(row['exact_success']), (1-P)**3 + 3*P*(1-P)**2)

    def test_stopping_cost(self) -> None:
        row = stopping()
        q = 1-P
        stop = q**6 + 3*q**4*P**2 + 8*q**3*P**3 + 3*q**2*P**4 + P**6
        self.assertEqual(Fraction(row['exact_mean_paid']), 7-stop)
        self.assertEqual(row['early_prefixes'], 16)
        self.assertEqual(row['success_at_six'], float(q**6/stop))
        self.assertEqual(row['success_at_seven'], float(6*P*q**6/(1-stop)))
        self.assertEqual(row['success'], float(q**7 + 7*P*q**6))

    def test_uninformative_and_clean_limits(self) -> None:
        for n in range(10):
            self.assertEqual(ceiling(n, 16, Fraction(1, 2)), Fraction(1, 16))
            self.assertEqual(ceiling(n, 16, Fraction()), min(1, Fraction(1 << n, 16)))

    def test_reject_bad_input(self) -> None:
        with self.assertRaises(ValueError):
            opening(8)
        with self.assertRaises(ValueError):
            decode((1, 2))
        with self.assertRaises(ValueError):
            decode((0,)*8)
        with self.assertRaises(ValueError):
            ceiling(3, 0)


class AuditTests(unittest.TestCase):
    def test_absorbing_walk_by_enumeration(self) -> None:
        for r in (1, 3, 5):
            mass = Fraction()
            for tape in product((-1, 1), repeat=11):
                if max(sum(tape[:j]) for j in range(1, 12)) < r:
                    mass += P**tape.count(-1) * (1-P)**tape.count(1)
            self.assertEqual(missed(r, 11), mass)

    def test_restart_at_any_time(self) -> None:
        rows = tuple(probe(m) for m in MASKS)
        for tape in product((0, 1), repeat=6):
            scan = Alarm(0, 3)
            increments = [[] for _ in range(16)]
            for t, label in enumerate(tape):
                row = rows[t]
                action = t % 2
                scan.record(ALL, row, action, action == label)
                for k in range(16):
                    increments[k].append((2*label-1)*(row >> k & 1))
                    exact = max(sum(increments[k][i:]) for i in range(t+2))
                    self.assertEqual(scan.votes[k], exact)

    def test_cost_and_abstention(self) -> None:
        scan = Alarm(1, 2)
        row = probe(0)
        self.assertFalse(scan.record(ALL, row, 0, None))
        self.assertFalse(scan.record(0, 0, 1, False))
        self.assertFalse(scan.record(ALL, row, 1, False))
        self.assertTrue(scan.record(ALL, row, 0, True))
        self.assertTrue(scan.record(ALL, row, 1, True))
        self.assertEqual(scan.payments, 4)

    def test_periodic_blindness(self) -> None:
        plan = scan_plan()
        self.assertEqual((plan['threshold'], plan['informative']), (5, 11))
        self.assertEqual(audit_cycle(8, 11)['classes_by_phase'], [4]*4)
        self.assertIsNone(audit_cycle(8, 11)['calls_for_coverage'])
        self.assertEqual(audit_cycle(7, 11)['calls_for_coverage'], 108)

    def test_adaptive_likelihood_tree(self) -> None:
        row = verify_adaptive()
        self.assertLess(row['min_paid'], row['max_paid'])
        self.assertEqual(row['leaves'], 440)

    def test_corrected_risk(self) -> None:
        data = route_example()
        self.assertLess(data['raw_gap'], 0.)
        self.assertGreater(data['clean_gap'], 0.)
        for a, b, y, p in product((0., .2, .9), (.1, .5, 1.), (0, 1), (0., .06, .4)):
            obs, rev = (brier_contrast(a, b, z, p) for z in (y, 1-y))
            mean = (1-p)*obs+p*rev
            self.assertAlmostEqual(mean, (a-y)**2-(b-y)**2)
            self.assertAlmostEqual((1-p)*(obs-mean)**2+p*(rev-mean)**2,
                                   4*(a-b)**2*p*(1-p)/(1-2*p)**2)
        with self.assertRaises(ValueError):
            brier_contrast(.8, .9, 0, .5)


if __name__ == '__main__':
    unittest.main()
