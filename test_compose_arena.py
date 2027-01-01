"""Offline E7 rule, actual-action and selective-payment checks."""
from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from mqr.studies.bridge_board import CANDIDATES, labels
from mqr.studies.compose_arena import Arena, Turn, answers, panel

ORACLE = "mqr.studies.compose_arena.answers"


class ComposeArenaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.events = np.random.default_rng(792).normal(size=(2, 100, 7))
        cls.arena = Arena(7185, cls.events)
        cls.ep = cls.arena.draw(10)
        cls.s = np.where(np.arange(16) % 2, 1, -1)
        cls.t = np.where(np.arange(16) % 4 < 2, 1, -1)
        cls.none = np.zeros(16, dtype=bool)
        cls.all = ~cls.none

    def test_full_truth_table_and_legacy_compatibility(self) -> None:
        moves = self.ep.moves
        for k in range(12):
            np.testing.assert_array_equal(answers(moves, k), labels(moves[:, :4], k))
        rows = []
        for black, white in moves[:, :2]:
            a, b = black // 10 >= 5, white % 10 >= 5
            c, d = black % 10 >= 5, white // 10 >= 5
            rows.append([a == b, c == d, a != b, c != d, a and b, c and d, a or b, c or d])
        truth = 2*np.asarray(rows, dtype=int)-1
        for k, target in enumerate(truth.T, 12):
            np.testing.assert_array_equal(answers(moves, k), target)
        np.testing.assert_array_equal((truth > 0).sum(axis=0), [8]*4+[4]*2+[12]*2)
        many = np.tile(moves, (2, 1))
        ids = np.arange(len(many)) % 20
        expected = [answers(row[None, :4], k)[0] for row, k in zip(many, ids)]
        np.testing.assert_array_equal(answers(many, ids), expected)

    def test_panel_disjoint_layouts_and_suffix_invariance(self) -> None:
        moves, states = panel(self.arena, (2, 10, 26))
        self.assertEqual(moves.shape, (48, 4))
        self.assertEqual(states[4].shape, (48, 2, 7))
        original = {tuple(sorted(r)) for r in self.ep.moves[:, :4]}
        test = {tuple(sorted(r)) for r in moves}
        self.assertEqual(len(test), 12)
        self.assertFalse(original & test)
        for k in range(20):
            np.testing.assert_array_equal(answers(self.ep.moves[:, :4], k), answers(self.ep.moves, k))

    def test_double_play_matches_e6_and_both_masks_are_independent(self) -> None:
        ep = self.ep
        legacy = ep.commit(self.s)
        branches, options = ep.continue_game(legacy)
        np.testing.assert_array_equal(branches, self.s < 0)
        additions = np.asarray([b.move_history[-2:] for b in legacy])
        follow = np.where(branches, 18, 13)
        expected = answers(ep.moves, follow)
        first = self.s > 0
        second = self.t > 0
        t = Turn(ep)
        with (patch.object(ep, "grade", side_effect=AssertionError("full grading")),
              patch.object(ep, "finish", side_effect=AssertionError("full grading")),
              patch(ORACLE, wraps=answers) as oracle):
            signs = self.s.copy()
            t.play(signs)
            signs *= -1
            route, moves = t.reply()
            np.testing.assert_array_equal(route, branches)
            np.testing.assert_array_equal(moves, additions)
            np.testing.assert_array_equal(moves[:, 0], np.where(self.s > 0, *CANDIDATES))
            route[:] = -1
            moves[:] = -1
            t.finish(self.t)
            self.assertEqual(t.complete, 16)
            self.assertEqual(t.paid, 0)
            oracle.assert_not_called()
            one, two = t.feedback(16, first, follow, second)
            self.assertEqual(oracle.call_count, 2)
            for call, mask in zip(oracle.call_args_list, (first, second)):
                np.testing.assert_array_equal(call.args[0], ep.moves[mask])
            np.testing.assert_array_equal(oracle.call_args_list[1].args[1], follow[second])
        np.testing.assert_array_equal(one, np.where(first, answers(ep.moves, 16), 0))
        np.testing.assert_array_equal(two, np.where(second, expected, 0))
        self.assertEqual(t.paid, int(first.sum()+second.sum()))
        ep.finish(legacy, options, self.t, np.arange(16) % 12)
        for original, actual, reference in zip(ep.boards, t._games, legacy):
            self.assertEqual(actual.move_history, reference.move_history)
            self.assertEqual(actual.position_key(), reference.position_key())
            self.assertEqual(actual.consecutive_passes, 2)
            self.assertFalse(original.game_over)
            self.assertEqual(len(original.move_history), ep.moves.shape[1])

    def test_e6_branch_is_action_determined_at_different_lags(self) -> None:
        arena = Arena(7290, self.events)
        for delay in (0, 2, 6, 10, 30):
            ep = arena.draw(delay)
            for choice in (-1, 1):
                turn = Turn(ep)
                turn.play(np.full(16, choice))
                branches, points = turn.reply()
                np.testing.assert_array_equal(branches, np.full(16, int(choice < 0)))
                y, x = np.divmod(points, 10)
                distance = np.abs(y[:, 0]-y[:, 1]) + np.abs(x[:, 0]-x[:, 1])
                np.testing.assert_array_equal(distance, np.ones(16))

    def test_single_feedback_is_terminal_for_the_payment_only(self) -> None:
        t = Turn(self.ep)
        t.play(self.s)
        ids = np.arange(16)+4
        mask = np.arange(16) % 3 == 1
        with patch(ORACLE, wraps=answers) as oracle:
            a, b = t.feedback(ids, mask)
            self.assertEqual(oracle.call_count, 1)
            np.testing.assert_array_equal(oracle.call_args.args[0], self.ep.moves[mask])
            np.testing.assert_array_equal(oracle.call_args.args[1], ids[mask])
        np.testing.assert_array_equal(a, np.where(mask, answers(self.ep.moves, ids), 0))
        np.testing.assert_array_equal(b, np.zeros(16))
        self.assertEqual(t.complete, 0)
        self.assertEqual(t.paid, int(mask.sum()))
        with self.assertRaises(RuntimeError):
            t.feedback(0, self.all)
        with self.assertRaises(RuntimeError):
            t.reply()

    def test_unpaid_decisions_never_invoke_the_oracle(self) -> None:
        with patch(ORACLE, side_effect=AssertionError("unpaid labels")):
            t = Turn(self.ep)
            t.play(self.s)
            t.reply()
            t.finish(-self.t)
            both = t.feedback(1, self.none, 19, self.none)
            np.testing.assert_array_equal(both, np.zeros((2, 16)))
            self.assertEqual(t.paid, 0)
            self.assertEqual(t.complete, 16)
        for buy, buy_next in ((self.none, self.all), (self.all, self.none), (self.all, self.all)):
            t = Turn(self.ep)
            t.play(-self.s)
            t.reply()
            t.finish(self.t)
            with patch(ORACLE, wraps=answers) as oracle:
                a, b = t.feedback(0, buy, 17, buy_next)
            self.assertEqual(oracle.call_count, int(buy.any())+int(buy_next.any()))
            self.assertEqual(t.paid, int(buy.sum()+buy_next.sum()))
            np.testing.assert_array_equal(a, answers(self.ep.moves, 0)*buy)
            np.testing.assert_array_equal(b, answers(self.ep.moves, 17)*buy_next)

    def test_stage_checks_and_atomic_validation(self) -> None:
        t = Turn(self.ep)
        for call in (lambda: t.feedback(0, self.all), t.reply, lambda: t.finish(self.s)):
            with self.assertRaises(RuntimeError):
                call()
        for signs in (self.all, np.zeros(16), self.s[:15], np.full(16, np.nan)):
            with self.assertRaises(ValueError):
                t.play(signs)
        t.play(self.s)
        with self.assertRaises(RuntimeError):
            t.play(self.s)
        with self.assertRaises(ValueError):
            t.feedback(0, self.all, 1, self.all)
        t.reply()
        with self.assertRaises(RuntimeError):
            t.feedback(0, self.all)
        with self.assertRaises(ValueError):
            t.finish(self.s*0)
        t.finish(self.t)
        with self.assertRaises(RuntimeError):
            t.finish(self.t)
        with patch(ORACLE, side_effect=AssertionError("validated too late")):
            for follow, mask in ((None, None), (11, None), (None, self.all), (20, self.none),
                                 (0, self.s), (1, self.all[:3]), (np.arange(12), self.all)):
                with self.assertRaises(ValueError):
                    t.feedback(0, self.all, follow, mask)
            self.assertEqual(t.paid, 0)
        t.feedback(11, self.all, 19, self.all)
        self.assertEqual(t.paid, 32)
        with self.assertRaises(RuntimeError):
            t.feedback(11, self.all, 19, self.all)

    def test_invalid_rules_and_moves(self) -> None:
        for rule in (True, -1, 20, 11.0, np.arange(16)[:, None], np.array([2])):
            with self.assertRaises(ValueError):
                answers(self.ep.moves, rule)
        for moves in (np.full((16, 4), 100), np.zeros((16, 4)), self.ep.moves[:, :3]):
            with self.assertRaises(ValueError):
                answers(moves, 12)


if __name__ == "__main__":
    unittest.main()
