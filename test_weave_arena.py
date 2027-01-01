"""Offline checks of E9 generation, hidden tables, physical play and billing."""
from __future__ import annotations

from itertools import combinations
import unittest
from unittest.mock import patch

import numpy as np

from experiments.weave_arena import Arena, Turn, cells, shift, syllabus, targets
from mqr.go import BLACK, GoBoard
from mqr.studies.bridge_board import CANDIDATES
from mqr.studies.compose_arena import answers


def _classes(tables: np.ndarray) -> set[tuple[int, ...]]:
    return {tuple(row * row[0]) for row in tables}


class WeaveSyllabusTests(unittest.TestCase):
    def check_pool(self, pairs: np.ndarray, tables: np.ndarray, count: int) -> None:
        self.assertEqual(pairs.shape, (8, 2))
        self.assertEqual(pairs.dtype, np.int64)
        self.assertEqual(sorted(pairs.ravel()), list(range(16)))
        for a, b in pairs:
            self.assertGreater(int(a ^ b).bit_count(), 1)
        self.assertEqual(tables.shape, (count, 16))
        self.assertEqual(tables.dtype, np.int64)
        self.assertEqual(set(tables.ravel()), {-1, 1})
        np.testing.assert_array_equal(tables.sum(axis=1), np.zeros(count))
        np.testing.assert_array_equal(tables[:, pairs[:, 0]], tables[:, pairs[:, 1]])
        self.assertEqual(len(_classes(tables)), count)

    def test_fixed_seeds_task_uniqueness_and_partial_overlap(self) -> None:
        histories, layouts, shifts, aliases = set(), set(), set(), set()
        overlaps = []
        for seed in range(9101, 9133):
            pairs, tables, names = syllabus(seed)
            self.check_pool(pairs, tables, 24)
            self.assertEqual(len(set(names)), 24)
            self.assertEqual(len(names), 24)
            self.assertTrue(all(type(n) is int and 0 <= n < 32 for n in names))
            saved = tables.copy()
            new_pairs, new_tables = shift(seed, tables)
            np.testing.assert_array_equal(tables, saved)
            self.check_pool(new_pairs, new_tables, 8)
            self.assertFalse(_classes(tables) & _classes(new_tables))
            # The old classes are excluded regardless of row order or orientation.
            expected_pairs, expected_tables = shift(seed, -tables[::-1])
            np.testing.assert_array_equal(new_pairs, expected_pairs)
            np.testing.assert_array_equal(new_tables, expected_tables)
            old, new = set(map(tuple, pairs)), set(map(tuple, new_pairs))
            self.assertNotEqual(old, new)
            overlaps.append(len(old & new))
            layouts.add(frozenset(old))
            shifts.add(frozenset(new))
            histories.add(tables.tobytes())
            aliases.add(tuple(names))
        self.assertEqual([len(g) for g in (layouts, shifts, histories, aliases)], [32] * 4)
        self.assertIn(0, overlaps)
        self.assertGreater(max(overlaps), 0)

    def test_reproducible_and_independent_of_global_rng(self) -> None:
        pairs, tables, names = syllabus(99)
        expected = shift(99, tables)
        syllabus(88)
        replay = syllabus(np.int64(99))
        for first, second in zip((pairs, tables, names), replay):
            np.testing.assert_array_equal(first, second)
        for first, second in zip(expected, shift(99, tables)):
            np.testing.assert_array_equal(first, second)

    def test_all_balanced_classes_are_admissible_and_24_reveal_the_partition(self) -> None:
        from experiments.weave_arena import _classes as pool

        pairs, tables, _ = syllabus(9001)
        reference = []
        for positive in combinations(range(8), 4):
            row = np.full(16, -1)
            row[pairs[list(positive)]] = 1
            reference.append(row)
        classes = pool(pairs)
        self.check_pool(pairs, classes, 35)
        self.assertEqual(_classes(classes), _classes(np.asarray(reference)))
        for i, j in combinations(range(16), 2):
            partnered = (i, j) in set(map(tuple, pairs))
            agree = np.count_nonzero(classes[:, i] == classes[:, j])
            self.assertEqual(agree, 35 if partnered else 15)
            self.assertEqual(np.array_equal(tables[:, i], tables[:, j]), partnered)

    def test_invalid_previous_and_seed(self) -> None:
        _, old, _ = syllabus(9002)
        unbalanced, duplicate = old.copy(), old.copy()
        unbalanced[0, 0] *= -1
        duplicate[5] = -old[3]
        for previous in (old.T, old[:8], old * 2, old.astype(bool), unbalanced, duplicate):
            with self.assertRaises(ValueError):
                shift(8, previous)
        for bad in (-1, True, 3.5, "1"):
            with self.assertRaises(ValueError):
                syllabus(bad)
            with self.assertRaises(ValueError):
                shift(bad, old)


class WeaveArenaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        event = np.random.default_rng(902).normal(size=(2, 100, 5))
        arena = Arena(9301, event)
        cls.cases = [arena.draw(n) for n in (0, 2, 10, 30)]
        cls.ep = cls.cases[2]
        cls.table = syllabus(9301)[1][0]
        cls.primary = np.where(np.arange(16) % 2, 1, -1)
        cls.secondary = np.where(np.arange(16) % 4 < 2, 1, -1)
        cls.buy = np.arange(16) % 3 == 0

    def test_exact_bit_order_all_cells_board_identity_and_legal_masks(self) -> None:
        used = set()
        for ep in self.cases:
            ids = cells(ep.moves)
            self.assertEqual(ids.dtype, np.int64)
            np.testing.assert_array_equal(np.sort(ids), np.arange(16))
            np.testing.assert_array_equal(ids, cells(ep.moves[:, :4]))
            for bit in range(4):
                sign = 2 * ((ids >> (3 - bit)) & 1) - 1
                np.testing.assert_array_equal(sign, answers(ep.moves, bit))
            for pos in range(16):
                table = np.where(np.arange(16) == pos, 1.0, -1.0)
                out = targets(ep.moves, table)
                self.assertEqual(out.dtype, np.int64)
                np.testing.assert_array_equal(out, np.where(ids == pos, 1, -1))
            groups = {}
            for k, row in enumerate(ep.moves):
                layout = tuple(sorted(row[:4]))
                groups.setdefault(layout, []).append(k)
            self.assertEqual(len(groups), 4)
            self.assertFalse(used & groups.keys())
            used.update(groups)
            for idx in groups.values():
                self.assertEqual(len(idx), 4)
                board = ep.boards[idx[0]]
                for k in idx:
                    row = ep.boards[k]
                    self.assertEqual(row.to_play, BLACK)
                    self.assertEqual(row.position_key(), board.position_key())
                    self.assertEqual(tuple(row.legal_moves()), tuple(board.legal_moves()))
                    self.assertTrue(all(row.is_legal(p) for p in CANDIDATES))
                    np.testing.assert_array_equal(ep.moves[k, 4:], ep.moves[idx[0], 4:])

    def test_commit_and_replay_legal_actions_before_partial_payment(self) -> None:
        ep = self.ep
        trial = Turn(ep)
        with (patch.object(ep, "grade", side_effect=AssertionError("unmasked grading")),
              patch.object(ep, "finish", side_effect=AssertionError("E6 follow-up")),
              patch("mqr.studies.compose_arena.answers", side_effect=AssertionError("E7 oracle")),
              patch("experiments.weave_arena.targets", wraps=targets) as oracle):
            for stage in range(3):
                self.assertEqual((trial.paid, trial.complete), (0, 0))
                with self.assertRaises(RuntimeError):
                    trial.feedback(self.table, self.buy)
                if stage == 0:
                    initial = self.primary.copy()
                    trial.play(initial)
                    initial *= -1
                elif stage == 1:
                    branches, added = trial.reply()
                    options = trial._options.copy()
                else:
                    trial.finish(self.secondary)
            oracle.assert_not_called()
            self.assertEqual((trial.paid, trial.complete), (0, 16))
            result = trial.feedback(self.table, self.buy)
            self.assertEqual(oracle.call_count, 1)
            np.testing.assert_array_equal(oracle.call_args.args[0], ep.moves[self.buy])
            np.testing.assert_array_equal(oracle.call_args.args[1], self.table)
            with self.assertRaises(RuntimeError):
                trial.feedback(-self.table, ~self.buy)
            self.assertEqual(oracle.call_count, 1)
        self.assertEqual(result.dtype, np.int64)
        expected = np.where(self.buy, targets(ep.moves, self.table), 0)
        np.testing.assert_array_equal(result, expected)
        self.assertEqual(trial.paid, int(self.buy.sum()))
        np.testing.assert_array_equal(branches, self.primary < 0)
        np.testing.assert_array_equal(branches, added[:, 1] >= 50)
        for k, game in enumerate(trial._games):
            history = ep.moves[k].tolist()
            self.assertEqual(ep.boards[k].move_history, history)
            history += [CANDIDATES[int(self.primary[k] < 0)], int(added[k, 1])]
            self.assertEqual(history[-2:], added[k].tolist())
            history.append(int(options[k, int(self.secondary[k] < 0)]))
            history += [game.pass_action] * 2
            self.assertEqual(game.move_history, history)
            replay = GoBoard(10)
            for p in history:
                self.assertTrue(replay.is_legal(p))
                replay.play(p)
            self.assertTrue(game.game_over and replay.game_over)
            self.assertEqual(game.consecutive_passes, 2)
            self.assertEqual(replay.position_key(), game.position_key())

    def test_empty_or_full_primary_purchase_never_grades_follow_up(self) -> None:
        for secondary in (self.secondary, -self.secondary):
            for buy in (False, True):
                trial = Turn(self.ep)
                trial.play(self.primary)
                trial.reply()
                trial.finish(secondary)
                with patch("experiments.weave_arena.targets", wraps=targets) as oracle:
                    result = trial.feedback(self.table, np.full(16, buy))
                self.assertEqual(oracle.call_count, int(buy))
                np.testing.assert_array_equal(result, buy * targets(self.ep.moves, self.table))
                self.assertEqual((trial.paid, trial.complete), (16 * int(buy), 16))
                with self.assertRaises(RuntimeError):
                    trial.feedback(self.table, self.buy)

    def test_malformed_inputs_or_corrupt_action_do_not_consume_payment(self) -> None:
        for rows in (self.ep.moves[0], self.ep.moves[:, :3], self.ep.moves.astype(float),
                     np.full((16, 4), 100), np.full((1, 4), -1)):
            with self.assertRaises(ValueError):
                cells(rows)
        trial = Turn(self.ep)
        trial.play(self.primary)
        trial.reply()
        trial.finish(self.secondary)
        with patch("experiments.weave_arena.targets", side_effect=AssertionError("early grading")):
            for table in (self.table[:15], self.table[:, None], self.table == 1,
                          self.table * 2, self.table * np.nan):
                with self.assertRaises(ValueError):
                    trial.feedback(table, self.buy)
            for mask in (True, self.buy[:15], self.buy[:, None], self.buy.astype(int)):
                with self.assertRaises(ValueError):
                    trial.feedback(self.table, mask)
            history = trial._games[0].move_history
            for idx in (0, self.ep.moves.shape[1]):
                original = history[idx]
                history[idx] = 100
                with self.assertRaises(RuntimeError):
                    trial.feedback(self.table, self.buy)
                history[idx] = original
            self.assertEqual(trial.paid, 0)
        trial.feedback(self.table, self.buy)
        self.assertEqual(trial.paid, int(self.buy.sum()))


if __name__ == "__main__":
    unittest.main()
