"""Offline tests for legal, intervened four-ply histories and causal rewards."""

from __future__ import annotations

import unittest
from collections import defaultdict
from itertools import product
from unittest.mock import patch

import numpy as np

from mqr.go import BLACK, WHITE, GoBoard
from mqr.studies.bridge_board import CANDIDATES, Drill, labels


def oracle(row: list[int]) -> list[int]:
    """Decode the first black and white coordinates without the production oracle."""
    br, bc = divmod(row[0], 10)
    wr, wc = divmod(row[1], 10)
    a, b, c, d = [1 if v in range(5, 10) else -1 for v in (br, wr, bc, wc)]
    return [a, b, c, d, -a, -b, -c, -d, a*b, c*d, -a*b, -c*d]


class BridgeBoardTests(unittest.TestCase):
    def test_all_interventions_and_disjoint_exam_layouts(self) -> None:
        drill = Drill(2901)
        occupied = set()
        # Simulate a full stream, reserving the first eight windows for exams.
        for _ in range(64):
            rows = drill.draw()
            self.assertEqual(rows.dtype, np.int64)
            self.assertEqual(rows.shape, (16, 4))
            families = defaultdict(list)
            for row in rows.tolist():
                self.assertTrue(set(row).isdisjoint(CANDIDATES))
                self.assertEqual(len(set(row)), 4)
                for p, q in (row[::2], row[1::2]):
                    self.assertNotEqual(p // 50, q // 50)
                    self.assertNotEqual(p % 10 // 5, q % 10 // 5)
                families[tuple(sorted(row))].append(row)
            self.assertEqual(len(families), 4)
            self.assertTrue(occupied.isdisjoint(families))
            occupied.update(families)
            self.assertEqual({tuple(oracle(row)[:4]) for row in rows.tolist()},
                             set(product((-1, 1), repeat=4)))
            for quartet in families.values():
                self.assertEqual(len(quartet), 4)
                a, b, c, d = quartet[0]
                self.assertEqual({tuple(row) for row in quartet},
                                 {(a,b,c,d), (c,b,a,d), (a,d,c,b), (c,d,a,b)})
        self.assertEqual(len(occupied), 256)

    def test_legal_masks_and_both_committed_positions(self) -> None:
        drill = Drill(2911)
        rows = drill.draw()
        reference = {}
        for row in rows.tolist():
            board = GoBoard(10)
            for i, move in enumerate(row):
                outcome = board.play(move)
                self.assertEqual(outcome.player, BLACK if i % 2 == 0 else WHITE)
                self.assertEqual(outcome.captures, 0)
            key = tuple(sorted(row))
            state = board.position_key(), board.legal_moves()
            self.assertEqual(reference.setdefault(key, state), state)
            self.assertTrue(set(CANDIDATES).issubset(state[1]))
            for index, point in enumerate(CANDIDATES):
                branch = board.copy()
                self.assertEqual(branch.play(point).player, BLACK)
                self.assertEqual(branch.move_history, row + [point])
                self.assertEqual(branch.to_play, WHITE)
                self.assertEqual(drill._branches[tuple(row)][index],
                                 bytes(v + 1 for v in branch.board))
            for rule in range(12):
                self.assertEqual(sum(oracle(r)[rule] for r in rows.tolist()
                                     if tuple(sorted(r)) == key), 0)

    def test_scalar_and_per_example_reward_after_reordering(self) -> None:
        drill = Drill(2921)
        rows = np.vstack([drill.draw(), drill.draw()])[::-1]
        expected = np.array([oracle(row) for row in rows.tolist()])
        with patch.object(GoBoard, "play", side_effect=AssertionError("expected cached branch")):
            for k in range(12):
                answer = labels(rows, k)
                self.assertEqual(answer.shape, (32,))
                np.testing.assert_array_equal(answer, expected[:, k])
                self.assertTrue(drill.act(rows, answer, k).all())
                self.assertFalse(drill.act(rows, -answer, k).any())
            rules = np.arange(32) % 12
            target = expected[np.arange(32), rules]
            np.testing.assert_array_equal(labels(rows, rules), target)
            guesses = np.array([1, -1] * 16, dtype=np.float32)
            reward = drill.act(rows, guesses, rules)
            self.assertEqual(reward.dtype, np.bool_)
            np.testing.assert_array_equal(reward, guesses == target)

    def test_seeded_repeatability_independent_of_scoring(self) -> None:
        first, second, other = Drill(2931), Drill(2931), Drill(2932)
        for _ in range(3):
            rows = first.draw()
            first.act(rows, np.ones(16), 3)
            np.testing.assert_array_equal(rows, second.draw())
            self.assertFalse(np.array_equal(rows, other.draw()))

    def test_invalid_feedback_fails_closed(self) -> None:
        drill = Drill(2941)
        rows = drill.draw()
        for bad in (-1, 12, 1.5, np.zeros((16, 1), dtype=int), np.full(16, 12)):
            with self.assertRaises(ValueError):
                labels(rows, bad)
        for wrong in (rows[:, :3], rows.astype(float), rows + 100):
            with self.assertRaises(ValueError):
                labels(wrong, 0)
        for invalid in (np.ones(15), np.zeros(16), np.ones(16, dtype=bool), np.full(16, np.nan)):
            with self.assertRaises(ValueError):
                drill.act(rows, invalid, 1)
        rows[0, 0] = CANDIDATES[0]
        with self.assertRaises(ValueError):
            drill.act(rows, np.ones(16), 0)


if __name__ == "__main__":
    unittest.main()
