"""Offline mathematical and causal invariants of the E30 temporal bottleneck."""

import unittest

import numpy as np

from analysis.reef_memory_check import WITNESS, certificate
from analysis.tidal_orth_check import first
from experiments.tidal_orth_calibrate import read
from experiments.tidal_orth_games import games, play, symbols
from experiments.tidal_orth_vote import Vote
from mqr.studies.tidal_orth import (
    DIM, EXPLAINED, GAIN, LENGTH, MODES, RIDGE, TOTAL, Memory, Offsets, Ridge,
    linear_decoder, matrix)
from mqr.studies.tidal_orth_noise import ALPHA, SIGMA, Transfer


class TestTemporalCode(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(51777)
        self.games = games(self.rng, 19)
        self.x = symbols(self.games[:, :LENGTH].astype(int))
        self.t = self.rng.integers(LENGTH, size=len(self.x))

    def test_balanced_candidates_and_same_board(self):
        menu = certificate()['menu']
        final = play(np.asarray(WITNESS), menu)
        for row in self.games:
            self.assertEqual(play(row, menu), final)
        np.testing.assert_array_equal(self.x[:, 0::2].sum(1), 0)
        np.testing.assert_array_equal(self.x[:, 1::2].sum(1), 0)

    def test_stream_equals_polynomial(self):
        for code in MODES[:3]:
            mem = Memory(code)
            h = mem.encode(self.x)
            self.assertEqual(h.nbytes, 4 * DIM * len(h))
            np.testing.assert_allclose(h, self.x @ matrix(code).T, atol=3e-5, rtol=0.)
            a, b, c = mem.blocks
            mat = np.zeros((DIM, DIM))
            mat[0::2, 0::2] = mat[1::2, 1::2] = np.diag(a)
            mat[0::2, 1::2] = np.diag(b)
            mat[1::2, 0::2] = np.diag(c)
            if code == 'spin':
                np.testing.assert_allclose(mat.T @ mat, np.eye(DIM), atol=1e-7, rtol=0.)
                self.assertTrue(np.any((abs(a) > .2) & (abs(b) > .2)))
            else:
                self.assertGreater(np.linalg.norm(mat.T @ mat - np.eye(DIM)), .1)
            v = np.tile([GAIN, 0.], DIM // 2)
            np.testing.assert_allclose(np.linalg.matrix_power(mat, TOTAL-1) @ v,
                                       matrix(code)[:, 0], atol=1e-5, rtol=0.)

    def test_equal_leverage(self):
        for mode in MODES[:3]:
            decoder, r2 = linear_decoder(mode)
            self.assertAlmostEqual(r2.mean(), EXPLAINED, places=12)
            p = decoder @ matrix(mode)
            self.assertAlmostEqual(np.trace(p), DIM, places=11)
            if mode == 'leak':
                self.assertLess(r2.min(), .4)
            else:
                np.testing.assert_allclose(r2, EXPLAINED, atol=1e-12, rtol=0.)

    def test_similarity_and_queue(self):
        z = {}
        for name in MODES:
            m = Memory(name)
            h = m.encode(self.x)
            if name in MODES[3:]:
                self.assertEqual(h.nbytes, len(self.x) * 9)
            z[name] = m.read(h, self.t)
        np.testing.assert_array_equal(z['spin'], z['oblique'])
        np.testing.assert_allclose(z['project'], z['spin'], atol=1e-5, rtol=0.)
        np.testing.assert_array_equal(z['direct'][:, 0], self.x[np.arange(len(self.t)), self.t])
        with self.assertRaises(ValueError):
            m.read(h, self.t + LENGTH)

    def test_corrected_normalization(self):
        eps = self.rng.standard_normal((len(self.x), DIM))
        for mode, sigma in [('spin_clean', 0.), ('spin_white', SIGMA)]:
            _, r = read(mode, self.x, eps)
            expected = EXPLAINED * ALPHA / (ALPHA + sigma**2)
            np.testing.assert_allclose(r, expected, atol=1e-12, rtol=0.)

    def test_noise_coordinate_equivariance(self):
        eps = self.rng.standard_normal((len(self.x), DIM))
        z, r = read('spin_white', self.x, eps)
        scaled, same = read('oblique_scaled', self.x, eps)
        _, worse = read('oblique_white', self.x, eps)
        np.testing.assert_allclose(z, scaled, atol=1e-12, rtol=0.)
        np.testing.assert_allclose(r, same, atol=1e-12, rtol=0.)
        self.assertGreater(r.mean(), worse.mean())

    def test_prequential_ridge(self):
        fit = Ridge(DIM)
        z = self.rng.standard_normal((19, DIM))
        y = self.x[:, 3]
        for t, row in enumerate(z):
            w = fit.w.copy()
            act = fit.offer(row)
            self.assertEqual(act, bool(w @ row > 0.))
            self.assertTrue(np.array_equal(fit.w, w))
            with self.assertRaises(ValueError):
                fit.offer(row)
            fit.settle(act == bool(y[t] > 0))
            target = np.linalg.solve(z[:t+1].T@z[:t+1] + RIDGE*np.eye(DIM), z[:t+1].T@y[:t+1])
            np.testing.assert_allclose(target, fit.w, atol=2e-14, rtol=0.)

    def test_shift_family_preserves_truth(self):
        agent = Offsets(True)
        for row in self.x:
            act = agent.offer(row)
            agent.settle(act == bool(row[8] > 0.))
            self.assertTrue(agent.logw[8])
        self.assertEqual(agent.program(), 8)

    def test_unpaid_action_and_archive(self):
        for agent in (Transfer(True), Vote(.025, .08)):
            evidence = np.ones(LENGTH)
            evidence[5] = -1.
            action, buy = agent.offer(evidence, np.ones(LENGTH)*.99)
            self.assertTrue(buy)
            agent.settle(not action)
            before = agent.posterior.copy()
            _, buy = agent.offer(self.x[0], np.full(LENGTH, .99))
            self.assertFalse(buy)
            with self.assertRaises(ValueError):
                agent.settle(True)
            agent.settle(None)
            np.testing.assert_array_equal(before, agent.posterior)
            agent.finish(0)
            self.assertEqual(agent.archive[0], 5)
            with self.assertRaises(ValueError):
                agent.finish(0)

    def test_censored_times(self):
        self.assertEqual(first(np.array([4, 3, 5]), 5, 17), (0, 2))
        self.assertEqual(first(np.array([4, 3]), 5, 17), (0, 17))
        self.assertEqual(first(np.array([1, 3]), 5, 17), (17, 17))


if __name__ == '__main__':
    unittest.main()
