"""E6 offline tests using synthetic inputs and actual Go legality."""
import unittest

import numpy as np

from experiments.bridge_fixed_class import transform
from mqr.studies.bridge_student import projected, unit
from mqr.studies.relay_arena import Arena
from mqr.studies.relay_student import (Learner, Query, WriteSearch, design, fit_step,
                                       metric, phase_states, protect)


class RelayTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(99561)
        self.skills = list(self.rng.normal(size=(2, 10)))
        self.t = np.column_stack([np.eye(36), transform(self.skills, 5)])
        self.event = unit(self.rng.normal(size=(2, 100, 5)))

    def test_factorization_and_gradient(self) -> None:
        x = self.rng.normal(size=(16, 36))
        r = self.rng.normal(size=16)
        c = unit(self.rng.normal(size=7))
        expanded = x @ self.t
        actual = fit_step(x, r, c, self.skills)
        expected = self.t @ np.outer(expanded.T @ np.linalg.solve(
            expanded @ expanded.T + .75*np.eye(16), r), c)
        np.testing.assert_allclose(metric(x, self.skills), expanded @ self.t.T, atol=1e-11)
        np.testing.assert_allclose(actual, expected, atol=1e-11)

    def test_protection_matches_explicit_extra_columns(self) -> None:
        p = self.rng.normal(size=(self.t.shape[1], 5))
        g = self.rng.normal(size=(6, 36, 5))
        gx = (g.transpose(0, 2, 1) @ self.t).transpose(0, 2, 1).reshape(6, -1)
        s = np.full(6, .001)
        self.assertLess((gx @ p.ravel()+s).min(), 0)
        ref = self.t @ projected(p.ravel(), gx, s).reshape(p.shape)
        step, halves = protect(self.t @ p, g.reshape(6, -1), s, self.skills)
        np.testing.assert_allclose(step, ref, atol=1e-10)
        self.assertEqual(halves, 0)
        self.assertGreaterEqual((g.reshape(6, -1) @ step.ravel()+s).min(), -1e-10)

    def test_arbitrary_clock_and_mask(self) -> None:
        writes = self.rng.normal(size=(9, 33, 5))
        for n in (1, 2, 3, 7, 13, 31, 33):
            for k, state in phase_states(writes[:, :n], (0, 2, 4, 6, 8)).items():
                u, v = np.zeros((2, 9, 5))
                for t, e in enumerate(writes[:, :n].transpose(1, 0, 2)):
                    u, v = -v+(e if not k or t < k else 0), u
                for _ in range(n % 4):
                    u, v = v, -u
                np.testing.assert_allclose(state, np.stack([v, u], axis=1), atol=1e-12)

    def test_transaction_order_and_finite_anchor(self) -> None:
        s = Learner(5, shared=.82)
        arena = Arena(8211, self.event)
        q = Query(np.eye(3)[0], 0., 1.)
        for _ in range(4):
            ep = arena.draw(6)
            x = design(ep.states[s.search.selected])
            guess = np.where(s.score(x, q) >= 0, 1, -1)
            if not s.n:
                self.assertTrue((guess == 1).all())
                self.assertEqual(s.keys, [])
            reward = ep.grade(ep.commit(guess), 0)
            y = np.where(reward, guess, -guess)
            s.learn(ep.states, q, y)
        self.assertEqual(s.n, 64)
        self.assertFalse(s.search.probes)
        s.retain(ep.states, q, y, store_direction=True)
        for _ in range(12):
            s.learn(ep.states, Query(np.eye(3)[1], 0., 1.), -y)
        self.assertGreaterEqual(s._constraints()[1].min(), -1e-9)
        self.assertTrue(any(t['projected'] for t in s.log))
        self.assertEqual(s.route(q)[0], 0)

    def test_identical_history_forks_only_after_choice(self) -> None:
        arena = Arena(6107, self.event)
        ep = arena.draw(18)
        for layout in np.unique(np.sort(ep.moves[:, :4], axis=1), axis=0):
            ids = np.flatnonzero(np.all(np.sort(ep.moves[:, :4], axis=1) == layout, axis=1))
            self.assertEqual(len(ids), 4)
            self.assertEqual(len({tuple(ep.boards[i].legal_moves()) for i in ids}), 1)
            self.assertEqual(len({tuple(ep.moves[i, 4:]) for i in ids}), 1)
        after = []
        for sign in [1, -1]:
            games = ep.commit(np.full(16, sign))
            branch, pair = ep.continue_game(games)
            ep.finish(games, pair, np.ones(16), branch)
            self.assertTrue(all(b.game_over for b in games))
            after.append(branch)
        self.assertTrue(np.all(after[0] != after[1]))
        self.assertTrue(all(len(b.move_history) == 22 for b in ep.boards))


if __name__ == '__main__':
    unittest.main()
