"""Offline invariants for E31. Run with python -B -m unittest -q test_arc_growth."""

from __future__ import annotations

import unittest

import numpy as np

from analysis.arc_growth_check import closed
from experiments.arc_growth import CONFIG, lesson
from experiments.arc_growth_games import WITNESS, certificate, play, stream, symbols
from experiments.arc_growth_trim import prune
from mqr.studies.arc_growth import Bank, Config, Filter, Ring, Trial, digital, lower


class GrowthChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = stream(31589)
        history, cls.q, cls.programs, cls.target, cls.eps = cls.raw
        cls.x = symbols(history[:, :72].astype(int))

    def test_legal_histories(self):
        self.assertTrue(np.all(self.x.reshape(-1, 3, 12, 2).sum(2) == 0))
        menu = certificate()['menu']
        fixed = play(np.asarray(WITNESS), menu)
        for row in self.raw[0][:3]:
            self.assertEqual(play(row, menu), fixed)

    def test_frame(self):
        b = Filter('spin_clean').decoder
        np.testing.assert_allclose(b @ b.T, np.eye(22), atol=1e-13)
        self.assertAlmostEqual(np.trace(b.T @ b), 22.)
        a, neg, pos = Filter('spin').block
        np.testing.assert_allclose(a*a-neg*pos, 1., atol=2e-7)
        self.assertFalse(np.allclose(Filter('oblique').block[1], -pos))

    def test_closed_form_and_digital(self):
        exact = self.x.reshape(-1, 3, 24) > 0
        np.testing.assert_array_equal(digital(self.x), exact)
        for mode in ('spin_clean', 'oblique_clean', 'spin', 'oblique'):
            f = Filter(mode)
            actual = np.stack([Ring(j).run(f, self.x, self.eps) for j in range(3)], 1)
            shifted = np.take_along_axis(actual, (self.q[:, None, None]+np.arange(24)) % 24, 2)
            np.testing.assert_array_equal(shifted.reshape(-1, 72), closed(self.raw, mode))

    def test_other_segments_cannot_leak(self):
        other = self.x.copy()
        other[:, :24] *= -1
        z = Ring(2)
        f = Filter('spin')
        np.testing.assert_array_equal(z.run(f, self.x, self.eps), z.run(f, other, self.eps))
        self.assertTrue(np.all(z.h == 0))

    def test_fixed_binomial_budget(self):
        self.assertGreater(lower(13, 16), .5)
        self.assertLess(lower(12, 16), .5)
        self.assertGreater(lower(8, 8), .5)
        self.assertLess(lower(7, 8), .5)
        self.assertLess(3*(.004+.012), .05)
        with self.assertRaises(ValueError):
            lower(9, 8)

    def test_one_response_per_commitment(self):
        trial = Trial([1], None)
        x = np.ones((1, 24), dtype=bool)
        with self.assertRaises(ValueError):
            trial.settle(True)
        self.assertTrue(trial.offer(x, 0))
        with self.assertRaises(ValueError):
            trial.offer(x, 1)
        trial.settle(False)
        self.assertFalse(trial.hits.any())

    def test_validation_disjoint_from_fit(self):
        x = np.ones((1, 24), dtype=bool)
        for successes in (12, 13):
            trial = Trial([2], None)
            for j in range(32):
                trial.offer(x, 8)
                trial.settle(j < 16 + successes)
            self.assertTrue(trial.closed)
            self.assertEqual(trial.chosen, 48 if successes == 13 else None)
            self.assertEqual(trial.valid[0], successes)
            self.assertTrue(np.all(trial.hits == 16))

    def test_fast_path_is_fixed(self):
        x = np.zeros((1, 24), dtype=bool)
        x[0, 3] = True
        trial = Trial([1], 0)
        for _ in range(8):
            action = trial.offer(x, 0)
            trial.settle(action)
        self.assertFalse(trial.closed)
        self.assertEqual(trial.quick, [0])
        self.assertEqual(trial.hits[0, 3], 8)

    def test_failed_trial_destroys_shadow_and_preserves_state(self):
        bank = Bank(Config())
        bank.latest, bank.program = 3, 3
        bank.start()
        trial = bank.trial([1, 2])
        bank.read([1, 2], self.x[:2], self.eps[:2])
        self.assertEqual(len(bank.rings), 3)
        for _ in range(32):
            trial.offer(np.zeros((2, 24), dtype=bool), 0)
            trial.settle(False)
        bank.finish(trial)
        self.assertEqual(list(bank.rings), [0])
        self.assertEqual(bank.program, 3)
        self.assertEqual(bank.latest, 3)
        self.assertEqual(list(bank.archive), [3])

    def test_grow_sleep_wake(self):
        bank = Bank(Config())
        for k in [2, 0, 2]:
            bank.start()
            trial = bank.trial([k])
            bank.read([k], self.x[:1], self.eps[:1])
            while not trial.closed:
                trial.offer(np.ones((1, 24), dtype=bool), 1)
                trial.settle(True)
            bank.finish(trial)
            self.assertEqual(bank.program, k * 24)
            self.assertEqual(set(bank.rings), {0, 2})
        self.assertEqual(list(bank.archive), [48, 0, 48])

    def test_equal_deployment_and_sparse_execution(self):
        for operation, common in ((lesson, ('dense', 'pool')), (prune, ('growth', 'pool'))):
            a, b = (Bank(CONFIG[name]) for name in common)
            for j in range(6):
                ix = slice(j*64, j*64+64)
                pair = [operation(k, self.x[ix], self.q[ix], self.target[ix], self.eps[ix])[0]
                        for k in (a, b)]
                for index in [0, 1, 3, 4, 5, 6]:
                    self.assertEqual(pair[0][index], pair[1][index])
                if operation is prune:
                    self.assertEqual(pair[0][7], pair[1][7])
                else:
                    self.assertGreater(pair[0][7], pair[1][7])

    def test_no_label_after_stop(self):
        q, x, eps = self.q[:64], self.x[:64], self.eps[:64]
        y = self.target[:64].copy()
        a, _ = lesson(Bank(CONFIG['pool']), x, q, y, eps)
        y[a[4]:] = ~y[a[4]:]
        b, _ = lesson(Bank(CONFIG['pool']), x, q, y, eps)
        self.assertEqual(a[:6], b[:6])
        self.assertNotEqual(a[6], b[6])


if __name__ == '__main__':
    unittest.main()
