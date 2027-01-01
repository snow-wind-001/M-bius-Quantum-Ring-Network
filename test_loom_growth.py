"""Offline structural tests for the uninterrupted E32 online detector."""

from itertools import combinations
import unittest

import numpy as np

from analysis.loom_growth_check import evidence
from analysis.loom_growth_factor import mass
from experiments.loom_growth import exams, run
from experiments.loom_growth_factor import Intervention, NAMES
from experiments.loom_growth_games import (
    PANEL, RETURN, WITNESS, certificate, generate, play, symbols,
)
from mqr.studies.loom_growth import (
    ARMS, Learner, Memory, Policy, shift_decoder, shift_read,
)


def drive(student, perfect=True):
    """Issue a single fit purchase on a uniform response array."""
    bands, mode = student.request()
    x = np.ones((len(bands), 24), dtype=bool)
    _, asked = student.offer(x, 0)
    assert mode == asked
    return student.settle(None if mode == 'free' else perfect)


class LoomChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.batch = generate(32983)
        cls.x = symbols(cls.batch[0][:, :72].astype(int))

    def test_hidden_stream_and_legal_game(self):
        points, _, programs, sizes, _, _ = self.batch
        self.assertEqual(sizes.sum(), 1024)
        self.assertEqual(programs[RETURN].tolist(), programs[[0, 2, 1]].tolist())
        self.assertEqual(len(set(programs)), 13)
        self.assertFalse(self.x.reshape(-1, 3, 12, 2).sum(2).any())
        menu = certificate()['menu']
        common = play(np.asarray(WITNESS), menu)
        for row in points[:2]:
            self.assertEqual(play(row, menu), common)

    def test_independent_formulas(self):
        panel = generate(PANEL)
        measured = exams(panel)
        direct = evidence(panel)
        for name, signs in direct.items():
            expected = (signs[:, :, None] == panel[4][:, None, :]).sum(0)
            np.testing.assert_array_equal(expected, measured['bits' if name == 'queue' else name])

    def test_no_evidence_for_unpaid_query(self):
        model = Learner(Policy(), budget=0)
        self.assertEqual(model.request(), ((0,), 'free'))
        model.offer(np.ones((1, 24), dtype=bool), 5)
        with self.assertRaises(ValueError):
            model.settle(True)
        model.settle(None)
        self.assertFalse(model.archive.any())

    def test_one_receipt(self):
        model = Learner(Policy())
        with self.assertRaises(ValueError):
            model.settle(False)
        model.offer(np.ones((3, 24), dtype=bool), 3)
        with self.assertRaises(ValueError):
            model.request()
        with self.assertRaises(ValueError):
            model.settle(None)
        model.settle(False)
        self.assertEqual(model.remaining, 511)

    def test_anytime_threshold(self):
        model = Learner(Policy())
        for _ in range(12):
            self.assertEqual(drive(model), 'fit')
        self.assertEqual(drive(model), 'admit')
        self.assertEqual(model.archive.sum(), 1)
        self.assertEqual(model.request(), ((0,), 'free'))

    def test_timing_of_alarm(self):
        model = Learner(Policy())
        for _ in range(13):
            drive(model)
        self.assertEqual([drive(model) for _ in range(3)], ['free']*3)
        self.assertEqual(drive(model, False), 'probe')
        self.assertEqual(drive(model), 'probe')
        self.assertEqual(drive(model, False), 'alarm')
        self.assertEqual(model.request(), ((0, 1, 2), 'fit'))
        self.assertEqual(model.iteration, 0)
        self.assertEqual(model.remaining, 496)

    def test_errors_expire(self):
        model = Learner(Policy())
        for _ in range(16):
            drive(model)
        self.assertEqual(drive(model, False), 'probe')
        self.assertEqual([drive(model) for _ in range(4)], ['probe']*4)
        self.assertEqual(model.request()[1], 'free')

    def test_freeze_at_cap(self):
        model = Learner(Policy(), budget=6)
        model.route = 46
        model.archive[46] = 1
        saved = model.archive.copy()
        for k in range(6):
            status = drive(model, bool(k % 2))
        self.assertEqual(status, 'freeze')
        self.assertEqual(model.route, 46)
        self.assertEqual(model.request(), ((1,), 'free'))
        np.testing.assert_array_equal(model.archive, saved)

    def test_dynamic_and_sleeping_allocations(self):
        mem = Memory(Policy())
        for accepted, expected in ((None, {0}), (53, {0, 2}), (0, {0, 2})):
            mem.observe(self.x[:1], self.batch[-1][:1], (0, 1, 2))
            self.assertEqual(len(mem.rings), 3)
            mem.close(accepted)
            self.assertEqual(set(mem.rings), expected)
        self.assertEqual(mem.created, 5)
        self.assertEqual(mem.shadow, 5)

    def test_shift_has_rank_twenty_two(self):
        decoder = shift_decoder()
        self.assertEqual(np.linalg.matrix_rank(decoder), 22)
        x = self.x[:2].copy()
        x[:, :2] *= -1
        noise = self.batch[-1][:2]
        np.testing.assert_array_equal(shift_read(0, x, noise, decoder),
                                      shift_read(0, self.x[:2], noise, decoder))

    def test_order_preserves_marginals(self):
        previous = [0, 0, 3, 35, 71, 48]
        for method in NAMES:
            model = Intervention(method)
            model.archive[:] = np.bincount(previous, minlength=72)
            p = model.prior()
            self.assertAlmostEqual(p.sum(), 1.)
            np.testing.assert_allclose(p, mass(method, previous), atol=1e-14)
        full = mass('archive', previous).reshape(3, 24)
        split = mass('independent', previous).reshape(3, 24)
        self.assertFalse(np.allclose(full, split))
        for axis in (0, 1):
            np.testing.assert_allclose(full.sum(axis), split.sum(axis))

    def test_balanced_same_color_conflict(self):
        # Exhaust every six-of-twelve color assignment, independent of the student.
        positions = list(combinations(range(12), 6))
        conflict = sum((0 in row) != (1 in row) for row in positions)
        self.assertAlmostEqual(conflict/len(positions), 6/11)
        self.assertLess(1-.5*conflict/len(positions), .75)

    def test_single_change_waiting_bound(self):
        for n in range(1, 11):
            for budget in range(n+1):
                for paid in combinations(range(n), budget):
                    waits = [next((j+1-i for j in paid if j >= i), n-i)
                             for i in range(n)]
                    self.assertGreaterEqual(sum(waits)/n + 1e-12, .5+n/(2*(budget+1)))

    def test_null_stopping_probability(self):
        # Exact walk of one fair-coin likelihood until first passage or 24 labels.
        mass, crossed = {0: 1.}, 0.
        for n in range(1, 25):
            after = {}
            for hits, probability in mass.items():
                for h in (hits, hits+1):
                    if 1.9**h*.1**(n-h) >= 50:
                        crossed += probability/2
                    else:
                        after[h] = after.get(h, 0.)+probability/2
            mass = after
        self.assertAlmostEqual(crossed + sum(mass.values()), 1.)
        self.assertGreater(crossed, 0.)
        self.assertLessEqual(crossed, .02)

    def test_fixed_dynamic_equivalence(self):
        _, q, _, _, y, noise = self.batch
        short = slice(0, 128)
        logs = [run(ARMS[k], self.x[short], q[short], y[short], noise[short])[0]
                for k in ('archive', 'fixed')]
        for name in ('actions', 'probe', 'paid', 'alarms', 'rounds'):
            self.assertEqual(logs[0][name], logs[1][name])
        self.assertEqual(logs[0]['resources']['histories'], logs[1]['resources']['histories'])


if __name__ == '__main__':
    unittest.main()
