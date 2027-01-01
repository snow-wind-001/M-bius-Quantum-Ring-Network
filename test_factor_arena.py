"""Offline E8 checks of table order, selective billing and physical E7 transitions."""
from __future__ import annotations

from itertools import permutations
import unittest
from unittest.mock import patch

import numpy as np

from experiments.factor_arena import Turn, cells, targets
from mqr.studies.bridge_board import CANDIDATES
from mqr.studies.compose_arena import Turn as OriginalTurn, answers
from mqr.studies.relay_arena import Arena, panel


class FactorArenaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        event = np.random.default_rng(897).normal(size=(2, 100, 5))
        arena = Arena(8251, event)
        cls.ep = arena.draw(10)
        cls.exam = panel(arena, (2, 6, 10, 30))[0]
        cls.primary = np.where(np.arange(16) % 2 == 0, 1, -1)
        cls.secondary = np.where(np.arange(16) % 4 < 2, 1, -1)
        cls.buy = np.arange(16) % 3 == 0

    def test_all_192_ordered_truth_tables_and_suffix_invariance(self) -> None:
        for rows in (self.ep.moves, self.exam):
            for i, j in permutations(range(4), 2):
                a, b = answers(rows, i) > 0, answers(rows, j) > 0
                cases = [(False, False), (False, True), (True, False), (True, True)]
                ids = np.array([cases.index((x, y)) for x, y in zip(a, b)])
                np.testing.assert_array_equal(np.bincount(ids), np.full(4, len(rows)//4))
                for op in range(16):
                    spec = (i, j, op)
                    expected = np.array([1 if op & (1 << int(k)) else -1 for k in ids])
                    np.testing.assert_array_equal(cells(rows, spec), ids)
                    np.testing.assert_array_equal(targets(rows, spec), expected)
                    np.testing.assert_array_equal(targets(rows[:, :4], spec), expected)
                    self.assertEqual(targets(rows, spec).dtype, np.int64)
        np.testing.assert_array_equal(targets(self.exam, (np.int64(0), 1, np.uint8(12))),
                                      answers(self.exam, 0))

    def test_matches_e7_on_all_previous_relations(self) -> None:
        for k, spec in enumerate(((0, 1, 9), (2, 3, 9), (0, 1, 6), (2, 3, 6),
                                  (0, 3, 9), (2, 1, 9), (0, 3, 6), (2, 1, 6),
                                  (0, 3, 8), (2, 1, 8), (0, 3, 14), (2, 1, 14)), 8):
            np.testing.assert_array_equal(targets(self.ep.moves, spec), answers(self.ep.moves, k))

    def test_only_requested_primary_rows_graded_after_two_passes(self) -> None:
        ep, spec = self.ep, (3, 1, 4)
        reference = OriginalTurn(ep)
        reference.play(self.primary)
        branch, additions = reference.reply()
        reference.finish(self.secondary)
        trial = Turn(ep)
        with (patch.object(ep, "grade", side_effect=AssertionError("unmasked grade")),
              patch.object(ep, "finish", side_effect=AssertionError("unmasked follow-up")),
              patch("mqr.studies.compose_arena.answers", side_effect=AssertionError("E7 labels")),
              patch("experiments.factor_arena.targets", wraps=targets) as oracle):
            for stage in ("initial", "played", "replied"):
                with self.assertRaises(RuntimeError):
                    trial.feedback(spec, self.buy)
                if stage == "initial":
                    committed = self.primary.copy()
                    trial.play(committed)
                    committed[:] *= -1
                elif stage == "played":
                    actual_branch, actual_positions = trial.reply()
                    np.testing.assert_array_equal(actual_branch, branch)
                    np.testing.assert_array_equal(actual_positions, additions)
                else:
                    trial.finish(self.secondary)
            oracle.assert_not_called()
            self.assertEqual((trial.paid, trial.complete), (0, 16))
            y = trial.feedback(spec, self.buy)
            self.assertEqual(oracle.call_count, 1)
            np.testing.assert_array_equal(oracle.call_args.args[0], ep.moves[self.buy])
            self.assertEqual(oracle.call_args.args[1], spec)
            with self.assertRaises(RuntimeError):
                trial.feedback(spec, ~self.buy)
        self.assertEqual(y.dtype, np.int64)
        self.assertEqual(y.shape, (16,))
        np.testing.assert_array_equal(y, np.where(self.buy, targets(ep.moves, spec), 0))
        self.assertEqual(trial.paid, int(self.buy.sum()))
        for old, new, choice in zip(reference._games, trial._games, self.primary):
            self.assertEqual(old.move_history, new.move_history)
            self.assertEqual(new.move_history[ep.moves.shape[1]], CANDIDATES[int(choice < 0)])
            self.assertEqual(new.consecutive_passes, 2)
            self.assertTrue(new.game_over)

    def test_zero_or_full_primary_and_alternate_follow_up_are_never_billed_twice(self) -> None:
        spec = (1, 2, 11)
        for all_paid in (False, True):
            for actions in (self.secondary, -self.secondary):
                trial = Turn(self.ep)
                trial.play(self.primary)
                trial.reply()
                trial.finish(actions)
                with patch("experiments.factor_arena.targets", wraps=targets) as oracle:
                    y = trial.feedback(spec, np.full(16, all_paid))
                self.assertEqual(oracle.call_count, int(all_paid))
                np.testing.assert_array_equal(y, targets(self.ep.moves, spec)*all_paid)
                self.assertEqual((trial.paid, trial.complete), (16*int(all_paid), 16))

    def test_invalid_parameters_and_malformed_commitments_not_charged(self) -> None:
        ep = self.ep
        trial = Turn(ep)
        trial.play(self.primary)
        trial.reply()
        trial.finish(self.secondary)
        task = (0, 3, 14)
        with patch("experiments.factor_arena.targets", side_effect=AssertionError("premature grading")):
            for spec in ((0, 3), (2, 2, 9), (-1, 1, 5), (1, 4, 9), (True, 2, 9),
                         (0, 2, 16), (0, 1, -1), (0, 1, 6.), (2, 3, "9")):
                with self.assertRaises(ValueError):
                    trial.feedback(spec, self.buy)
            for mask in (True, self.buy[:15], self.buy[:, None], self.buy.astype(int)):
                with self.assertRaises(ValueError):
                    trial.feedback(task, mask)
            idx = ep.moves.shape[1]
            previous = trial._games[0].move_history[idx]
            trial._games[0].move_history[idx] = 100
            with self.assertRaises(RuntimeError):
                trial.feedback(task, self.buy)
            trial._games[0].move_history[idx] = previous
            self.assertEqual(trial.paid, 0)
        trial.feedback(task, self.buy)
        self.assertEqual(trial.paid, int(self.buy.sum()))
        for rows in (ep.moves[:, :3], ep.moves.astype(float), np.full((1, 4), 100),
                     np.full((1, 4), -1), ep.moves[0]):
            with self.assertRaises(ValueError):
                cells(rows, task)


if __name__ == "__main__":
    unittest.main()
