"""Offline E30 tests with exhaustive Boolean maps and synthetic hidden states."""

from itertools import product
import unittest

import numpy as np

from mqr.studies.tidal_joint import Conflict, absorb, commit, implied, solve
from mqr.studies.tidal_loop import (
    Evidence, ROT, VECTORS, Revision, close, deduce, project, rollout)
from mqr.studies.tidal_semantic import ITEMS, Semantic, representation


def truth(ledger: dict, start: int, seq: tuple) -> int:
    """Evaluate literal tables independently of the solver and rotation decoder."""
    for key in seq:
        start = ledger[key, start]
    return start


def brute(keys: list[tuple], known: dict, observations: list[Evidence]) -> list[dict]:
    free = [k for k in keys if k not in known]
    valid = []
    for values in product(range(2), repeat=len(free)):
        data = dict(zip(free, values))
        total = {**data, **known}
        if all(truth(total, row.start, row.turns) == row.end for row in observations):
            valid.append(data)
    return valid


def semantic(mode: str = 'inject') -> Semantic:
    # Equal rows deliberately make different behavior impossible using shared W alone.
    return Semantic((np.ones((3, 1)), np.zeros((3, 4))), mode)


class TidalCoreTests(unittest.TestCase):
    def test_rotation_group_on_reachable_states(self):
        for q in ROT:
            np.testing.assert_allclose(q.T @ q, np.eye(2), atol=2.e-15, rtol=0.)
            self.assertAlmostEqual(np.linalg.det(q), 1., places=14)
        for a, b in product(range(2), repeat=2):
            np.testing.assert_allclose(ROT[b-a] @ VECTORS[a], VECTORS[b],
                                       atol=2.e-15, rtol=0.)

    def test_all_short_histories_against_truth_table(self):
        maps = [(0, 0), (1, 0), (1, 1), (0, 1)]
        table = 2. * np.asarray(maps) - 1.
        for seq in product(range(4), repeat=4):
            for start in (0, 1):
                value = start
                path = []
                for op in seq:
                    path.append(value)
                    value = maps[op][value]
                predicted, log = rollout(table, start, seq)
                self.assertEqual(value, predicted)
                self.assertEqual(path, [step[0] for step in log])
                self.assertEqual((predicted, log), rollout(table, start, seq, 'scalar'))
        # Two flips undo one another. Reset reads the same initial state twice.
        self.assertEqual(rollout(table, 0, (1, 1))[0], 0)
        self.assertEqual(rollout(table, 0, (1, 1), 'reset')[0], 1)

    def test_exhaustive_model_intersection_and_contradictions(self):
        rng = np.random.default_rng(300114)
        keys = list(product(range(3), repeat=2))
        cases = [0, 0]
        for _ in range(100):
            fixed = {k: int(rng.integers(2)) for k in keys if rng.random() < .25}
            rows = [Evidence(int(rng.integers(2)),
                             tuple(rng.integers(3, size=int(rng.integers(1, 5))).tolist()),
                             int(rng.integers(2))) for _ in range(5)]
            before = fixed.copy()
            valid = brute(keys, fixed, rows)
            if not valid:
                cases[0] += 1
                with self.assertRaises(Conflict):
                    solve(fixed, rows)
            else:
                cases[1] += 1
                common = {k: v for k, v in valid[0].items() if all(t[k] == v for t in valid)}
                self.assertEqual(solve(fixed, rows), common)
                self.assertEqual(solve(fixed, rows[::-1]), common)
                certified, _ = close(fixed, rows)
                self.assertTrue(certified.items() <= {**fixed, **common}.items())
            self.assertEqual(before, fixed)
        self.assertTrue(all(cases))

    def test_invertible_suffix_and_destructive_overwrite(self):
        earlier = {(0, 0): 1, (2, 0): 1, (2, 1): 0}
        row = Evidence(0, (0, 1, 2), 1)
        self.assertEqual(deduce(earlier, row), ((1, 1), 0))
        earlier[2, 1] = 1
        self.assertIsNone(deduce(earlier, row))
        self.assertEqual(solve(earlier, [row]), {})
        with self.assertRaises(Conflict):
            solve(earlier, [Evidence(0, (0, 1, 2), 0)])

    def test_repeated_unary_map_forces_two_rows(self):
        row = Evidence(0, (0, 0), 1)
        # Exactly one of four unary maps sends 0 to 1 when applied twice.
        self.assertEqual(close({}, [row]), ({}, [row]))
        self.assertEqual(solve({}, [row]), {(0, 0): 1, (0, 1): 1})
        with self.assertRaises(ValueError):
            solve({}, [row], limit=1)

    def test_implied_compound_action_without_a_unique_program(self):
        s = semantic()
        s.buffer = [Evidence(0, (0, 1), 1)]
        self.assertIsNone(implied(s, 0, (0,), True))
        self.assertIsNone(implied(s, 0, (0, 1), False))
        self.assertEqual(implied(s, 0, (0, 1), True), 1)
        action, buy, _ = commit(s, 0, (0, 1), (1, 0))
        self.assertEqual((action, buy), (0, False))
        absorb(s, None, True)
        self.assertEqual(s.known, {})
        self.assertEqual(s.buffer, [Evidence(0, (0, 1), 1)])

    def test_unpaid_duplicate_and_contradictory_receipts(self):
        s = semantic()
        self.assertEqual(commit(s, 0, (1,), (1, 0))[:2], (1, True))
        with self.assertRaises(ValueError):
            s.update()
        with self.assertRaises(ValueError):
            s.predict(0, (1,), (1, 0))
        absorb(s, False, True)
        self.assertEqual(s.known, {(1, 0): 1})
        snapshot = s.w.copy(), s.scores.copy(), s.known.copy(), list(s.log)
        self.assertEqual(commit(s, 0, (1,), (1, 0))[:2], (0, False))
        pending = s.pending
        with self.assertRaises(Conflict):
            absorb(s, False, True)
        self.assertEqual(s.pending, pending)
        absorb(s, None, True)
        np.testing.assert_array_equal(s.w, snapshot[0])
        np.testing.assert_array_equal(s.scores, snapshot[1])
        self.assertEqual((s.known, s.log), snapshot[2:])
        with self.assertRaises(ValueError):
            absorb(s, True, True)

    def test_protection_with_opposite_identical_inputs(self):
        for mode in ('inject', 'protect', 'frozen'):
            s = semantic(mode)
            for key, label in [(0, 1), (1, 0)]:
                for color in (0, 1):
                    a, buy, _ = commit(s, color, (key,), (0, 1))
                    self.assertTrue(buy)
                    absorb(s, a == label, True)
                    if key == 1:
                        np.testing.assert_array_equal(s.scores[0], [1., 1.])
            np.testing.assert_array_equal(s.scores[:2], [[1., 1.], [-1., -1.]])
            self.assertEqual(s.log[-1]['maps'], 2)
            if mode == 'frozen':
                self.assertFalse(np.any(s.w))

    def test_ridge_matches_independent_primal_solution(self):
        rng = np.random.default_rng(300119)
        x, prior = rng.normal(size=(4, 3)), rng.normal(size=(4, 4))
        student = Semantic((x, prior), 'inject')
        for key, output in enumerate(((0, 1), (1, 0), (0, 0), (1, 1))):
            student.buffer.extend(Evidence(s, (key,), output[s]) for s in (0, 1))
        student.update()
        rhs = x.T @ (np.eye(4) - .25 - prior)
        expected = np.linalg.solve(x.T @ x + .4*np.eye(3), rhs)
        np.testing.assert_allclose(student.w, expected, atol=2.e-13, rtol=0.)

    def test_protected_update_agrees_with_null_space_basis(self):
        rng = np.random.default_rng(300120)
        for _ in range(10):
            a = rng.normal(size=(3, 9))
            old = np.vstack([a, a[1]])
            x, w, y = rng.normal(size=(5, 9)), rng.normal(size=9), rng.normal(size=5)
            basis = np.linalg.svd(a, full_matrices=True)[2][3:].T
            delta = basis @ np.linalg.lstsq(x @ basis, y-x@w, rcond=None)[0]
            new, drift = project(x, w, old, y)
            np.testing.assert_allclose(new-w, delta, atol=2.e-10, rtol=0.)
            np.testing.assert_allclose(old @ new, old @ w, atol=2.e-11, rtol=0.)
            self.assertLess(drift, 2.e-11)

    def test_rank_deficient_readout_does_not_fake_accuracy(self):
        s = Revision(np.ones((1, 2, 3)))
        for start in (0, 1):
            a, _ = s.predict(start, (0,), (0, 1))
            s.result(a == start)
        s.update()
        self.assertEqual(s.log[-1]['total'], 2)
        self.assertEqual(s.log[-1]['seen'], 1)

    def test_no_free_direction_fails_closed(self):
        # New row duplicates a protected row. A rounded projection residual
        # must never be amplified into a committed change to the old scores.
        old = np.array([[1., 2., 3.], [2., 0., 1.]])
        student = Revision(np.stack([old, old]))
        student.known = {(0, 0): 0, (0, 1): 0}
        student.buffer = [Evidence(0, (1,), 1)]
        weights = student.w.copy()
        known, paid = student.known.copy(), list(student.buffer)
        try:
            student.update()
        except ArithmeticError:
            self.assertEqual((student.known, student.buffer, student.log), (known, paid, []))
        np.testing.assert_allclose(student.w, weights, atol=1.e-10, rtol=0.)
        np.testing.assert_allclose(student.scores[0], 0., atol=1.e-10, rtol=0.)

    def test_conflicting_joint_chain_keeps_last_valid_state(self):
        s = semantic()
        s.buffer = [Evidence(1, (0, 2), 0)]
        action, buy, _ = commit(s, 1, (0, 2), (0, 1), joint=False)
        self.assertTrue(buy)
        with self.assertRaises(Conflict):
            absorb(s, action == 1, False)
        self.assertEqual(s.buffer, [Evidence(1, (0, 2), 0)])
        self.assertEqual(s.known, {})
        self.assertFalse(np.any(s.w))
        absorb(s, None, False)

    def test_cue_prior_is_independent_of_hidden_response(self):
        rng = np.random.default_rng(300125)
        n = len(ITEMS) + 4
        data = dict(diagnostic=rng.normal(size=(n, 14)), neutral=rng.normal(size=(n, 2, 5)),
                    inject=rng.normal(size=(n, 2, 5)), explicit=rng.normal(size=(n, 2, 5)))
        x, prior = representation(data, 'inject')
        y, other = representation(data, 'explicit')
        self.assertGreater(np.linalg.norm(x-y), 0.)
        np.testing.assert_array_equal(prior, other)
        np.testing.assert_array_equal(prior, representation(data, 'cue')[1])
        np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1., atol=1.e-14, rtol=0.)
        self.assertFalse(np.any(representation(data, 'blind')[1]))


if __name__ == '__main__':
    unittest.main()
