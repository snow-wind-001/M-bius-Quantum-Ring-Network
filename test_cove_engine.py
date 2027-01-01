"""E36 offline tests for constrained curvature transfer with matched initial actions."""
from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from experiments import cove_engine as sim
from experiments.cove_engine_score import draws, gates
from mqr.studies.arc_engine import rank_receipt
from mqr.studies.cove_engine import (
    D, LIVE, REG, Student, complement, dense, gradient, optimize, pack, transport,
)


class CoveEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(176003)
        cls.source = Student()
        for _ in range(6):
            x = rng.normal(size=(16, D))
            cls.source.learn(x, rank_receipt(x[:, 1] - x[:, 0]))

    def setUp(self):
        self.rng = np.random.default_rng(176004)
        self.fixed = self.rng.normal(size=(3, D))
        self.base = np.diag(np.linspace(.01, 2., D))
        self.x = self.rng.normal(size=(16, D))

    def test_orthogonal_transport_preserves_feasible_subspace(self):
        q = transport(self.fixed, 7)
        np.testing.assert_allclose(self.fixed @ q, self.fixed, atol=1.e-12)
        np.testing.assert_allclose(q.T @ q, np.eye(D), rtol=0., atol=1.e-12)
        np.testing.assert_array_equal(q, transport(self.fixed, 7))
        self.assertGreater(np.linalg.norm(q - transport(self.fixed, 8)), 1.)

    def test_spin_controls_both_spectra(self):
        z = complement(self.fixed)
        p = dense(pack(self.base, self.fixed, 'spin', 43))
        self.assertGreater(np.linalg.norm(p - self.base), 1.)
        for a, b in ((self.base, p), (z.T @ self.base @ z, z.T @ p @ z)):
            np.testing.assert_allclose(np.linalg.eigvalsh(a), np.linalg.eigvalsh(b),
                                       atol=1.e-12, rtol=0.)

    def test_truncated_spectrum_retains_trace(self):
        h = dense(pack(self.base, self.fixed, 'rank8', 43))
        spectrum = np.linalg.eigvalsh(h)
        self.assertAlmostEqual(h.trace(), self.base.trace(), places=10)
        np.testing.assert_allclose(spectrum[-8:], np.diag(self.base)[-8:], atol=1.e-12)
        np.testing.assert_allclose(spectrum[:-8], np.diag(self.base)[:-8].mean(), atol=1.e-12)

    def test_warm_start_and_constraints_identical(self):
        keep = self.source.branch('keep', 41)
        self.assertEqual(keep.fixed.shape, (3, D))
        for mode in LIVE:
            child = self.source.branch(mode, 41)
            np.testing.assert_array_equal(child.fixed, keep.fixed)
            np.testing.assert_array_equal(child.w, self.source.w)
            np.testing.assert_array_equal(child.weights(True), self.source.w)
            self.assertEqual((child.updates, child.cards, child.residuals), (0, [], []))

    def test_payload_compression_and_no_dense_backup(self):
        for mode, count in zip(LIVE, (D * D, 1, D * D, D, 1 + D * 8), strict=True):
            child = self.source.branch(mode, 41)
            self.assertEqual(child.base.size, 0)
            self.assertEqual(sum(a.size for a in child.compact), count)
            self.assertEqual(child.size(), (count + 6 * D) * 8)

    def test_reset_and_diagonal_precisions(self):
        _, h = gradient(self.source.w, self.source.center, self.source.base, *self.source.pairs())
        for mode, desired in (('reset', REG * np.eye(D)), ('keep', h),
                              ('diagonal', np.diag(np.diag(h)))):
            actual = dense(self.source.branch(mode, 1).compact)
            np.testing.assert_allclose(actual, desired, rtol=0., atol=1.e-11)

    def test_retention_drift_and_anchor_release(self):
        for mode in LIVE:
            child = self.source.branch(mode, 41)
            upd = child.learn(self.x, rank_receipt(self.x[:, 4]))
            self.assertGreater(upd, .001)
            shift = child.weights(True) - self.source.w
            np.testing.assert_allclose(shift, .5 * (child.w - self.source.w), atol=1.e-13)
            np.testing.assert_allclose(child.fixed @ shift, 0., atol=1.e-11)
            self.assertEqual(child.updates, 1)
        self.assertEqual(self.source.updates, 6)

    def test_solve_on_nullspace_matches_kkt(self):
        z = complement(self.fixed)
        rows = self.rng.normal(size=(120, D))
        y = self.rng.choice([-1., 1.], size=120)
        v, *_ = optimize(np.zeros(D), self.base, self.fixed, rows, y)
        n = z.shape[1]
        u, *_ = optimize(np.zeros(n), z.T @ self.base @ z, np.empty((0, n)), rows @ z, y)
        np.testing.assert_allclose(v, z @ u, atol=1.e-10, rtol=0.)

    def test_prior_coupling_has_no_effect_in_row_space(self):
        f = self.rng.normal(size=(128, D))
        y = self.rng.choice([-1., 1.], size=128)
        c = self.source.w
        a, *_ = optimize(c, self.base, self.fixed, f, y)
        b, *_ = optimize(c, self.base + self.fixed.T @ self.fixed, self.fixed, f, y)
        np.testing.assert_allclose(a, b, atol=1.e-11, rtol=0.)

    def test_solve_failure_rolls_back(self):
        child = self.source.branch('keep', 41)
        snapshot = child.w.copy()
        with patch('mqr.studies.cove_engine.optimize', side_effect=ArithmeticError('test')):
            with self.assertRaises(ArithmeticError):
                child.learn(self.x, list(range(16)))
        self.assertEqual((child.cards, child.updates), ([], 0))
        np.testing.assert_array_equal(child.w, snapshot)

    def test_invalid_card_never_updates(self):
        child = self.source.branch('rank8', 42)
        for r in ([0] * 15 + [2], [0] * 16 + [1], [-1] * 16):
            with self.assertRaises(ValueError):
                child.learn(self.x, r)
        self.assertEqual((child.cards, child.updates), ([], 0))

    def test_real_game_queries_only_after_play(self):
        b, delay = sim.old.beginning(31931, 0, None)
        child = self.source.branch('spin', 17)
        turns = []
        def fake(engine, original, choices, task):
            self.assertEqual(original.move_history, b.move_history[:-1])
            self.assertIn(b.move_history[-1], choices[:2])
            self.assertEqual(child.updates, len(turns))
            turns.append(len(original.move_history))
            return rank_receipt(choices)
        with patch.object(sim.old, 'beginning', return_value=(b, delay)), \
             patch.object(sim.old.old.teacher, 'receipt', fake):
            g = sim.old.game(37601, 14, 'spin', child, None, None)
        self.assertEqual(turns, [24, 40])
        self.assertEqual(g['history'][-2:], [100, 100])
        self.assertEqual(child.updates, 2)

    def test_audit_is_read_only(self):
        child = self.source.branch('keep', 17)
        with patch.object(sim.old.old.teacher, 'receipt', return_value=list(range(16))) as spy:
            game = sim.old.game(37601, 21, 'keep', child, None, None)
        self.assertEqual(spy.call_count, 8)
        self.assertTrue(all(e['step'] == 0. and not e['buy'] for e in game['events']))
        self.assertEqual((child.cards, child.updates), ([], 0))

    def test_budget_unchanged_by_spin(self):
        for mode in LIVE:
            pay = np.array([[sim.old.old.paid(j, k, mode) for k in range(8)] for j in range(22)])
            self.assertEqual(pay[:7].sum(), 24)
            self.assertEqual(pay[14:].sum(), 12)
            self.assertFalse(pay[[6, 20, 21]].any())

    def test_direction_stratified_resampling(self):
        users, free, forms = draws(np.array([[1, 2], [2, 1]] * 12))
        np.testing.assert_allclose(users[:, ::2].sum(1), .5)
        np.testing.assert_allclose(users[:, 1::2].sum(1), .5)
        np.testing.assert_allclose(free.sum(1), 1.)
        np.testing.assert_array_equal(forms.sum(1), 280)

    def test_primary_and_compression_gates_are_separate(self):
        d = {k: dict(early=[.002, .001, .003], worst=[-.002, -.003, -.001],
                     agreement=[0., -.002, .002], end=[.002, .001, .003]) for k in LIVE}
        est = {'keep': dict(gain=[.01, .001, .02])}
        self.assertTrue(gates(d, est)['protected'])
        d['spin']['early'][1] = 0.
        self.assertFalse(gates(d, est)['direction'])
        self.assertFalse(gates(d, est)['protected'])
        d['rank8']['worst'][1] = -.005
        self.assertEqual(gates(d, est)['compatible'], dict(diagonal=True, rank8=False))


if __name__ == '__main__':
    unittest.main()
