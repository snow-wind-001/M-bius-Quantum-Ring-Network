"""Offline E42 checks of causality, board symmetry and tactical features."""
from __future__ import annotations

import unittest

import numpy as np

from mqr.go import GoBoard
from mqr.studies.crossing42_shape import NAMES, enrich
from mqr.studies.strait41_tape import encode


def _frame(black: tuple, white: tuple) -> np.ndarray:
    x = np.zeros((3, 32, 10, 10), np.float32)
    x[0, 0] = np.asarray(GoBoard.from_stones(10, black=black, white=white).board).reshape(10, 10)
    return enrich(x)[0].reshape(32, 100)


_HISTORY = [12, 2, 1, 13, 10, 22, 21, 11, 79, 80, 87, 98, 75, 44, 48, 37, 4, 17, 92, 46]


class PublicShapeChecks(unittest.TestCase):
    def test_enrich_causal_preserved_and_never_mutates(self) -> None:
        tape = encode(_HISTORY)
        original = tape.copy()
        tape.setflags(write=False)
        result = enrich(tape)
        self.assertEqual(result.dtype, np.float32)
        self.assertEqual(len(set(NAMES)), 32)
        np.testing.assert_array_equal(tape, original)
        np.testing.assert_array_equal(result[:, :24], original[:, :24])
        self.assertFalse(np.shares_memory(result, tape))
        self.assertTrue(np.all(np.abs(result[:, 24:]) <= 1.))
        for view, age in enumerate((0, 4, 8)):
            short = encode(_HISTORY[:len(_HISTORY)-age], direct=True)
            np.testing.assert_array_equal(result[view], enrich(short)[0])
            isolated = np.zeros_like(tape)
            isolated[view, 0] = original[view, 0]
            np.testing.assert_array_equal(result[view, 24:], enrich(isolated)[view, 24:])

    def test_square_dihedral_equivariance(self) -> None:
        tape = encode(_HISTORY)
        result = enrich(tape)
        for reflected in (False, True):
            for k in range(4):
                def transform(x):
                    a = np.swapaxes(x, -2, -1) if reflected else x
                    return np.rot90(a, k, axes=(-2, -1))
                np.testing.assert_array_equal(enrich(transform(tape)), transform(result))

    def test_hypothetical_liberties_against_go_rules(self) -> None:
        for view in enrich(encode(_HISTORY)).reshape(3, 32, 100):
            board = GoBoard(10)
            board.board = list(map(int, view[0]))
            for sign, row in ((1, 30), (-1, 31)):
                board.to_play = sign
                for i, color in enumerate(board.board):
                    if color != 0:
                        self.assertEqual(view[row, i], 0.)
                        _, lib = board._group_and_liberties(board.board, i)
                        self.assertEqual(view[24, i], color if len(lib) == 4 else 0.)
                        continue
                    try:
                        _, _, count = board._simulate_stone(i)
                        expected = np.float32(min(count, 6)/6.)
                    except ValueError:  # Suicide. Ko is deliberately outside this check.
                        expected = -1.
                    self.assertEqual(view[row, i], expected)

    def test_region_stability_and_suicide(self) -> None:
        board = _frame((1, 10), (98, 89))
        self.assertEqual(board[25, 0], 1.)
        self.assertEqual(board[25, 99], -1.)
        self.assertEqual(board[25, 44], 0.)
        self.assertEqual(board[31, 0], -1.)
        self.assertEqual(board[30, 99], -1.)
        board = _frame((44,), (77,))
        self.assertEqual(board[26, 44], 1.)
        self.assertEqual(board[26, 77], -1.)

    def test_attack_and_defense(self) -> None:
        # Both attacks on the corner leave only an extension with one liberty.
        attack = _frame((0,), (11,))
        self.assertEqual(attack[27, 0], 1.)
        self.assertEqual(attack[29, 1], -1.)
        self.assertEqual(attack[29, 10], -1.)
        trapped = _frame((0,), (1, 11))
        self.assertEqual(trapped[27, 0], 1.)
        self.assertEqual(trapped[28, 10], 0.)
        saved = _frame((11,), (1, 10, 12))
        self.assertEqual(saved[27, 11], 0.)
        self.assertEqual(saved[28, 21], 1.)
        inverted = _frame((1, 10, 12), (11,))
        np.testing.assert_array_equal(inverted[24:30], -saved[24:30])
        np.testing.assert_array_equal(inverted[30:32], saved[31:29:-1])

    def test_invalid_inputs(self) -> None:
        for x in (np.zeros((3, 32, 10, 10)), np.zeros((3, 31, 10, 10), np.float32),
                  np.full((3, 32, 10, 10), 2., np.float32)):
            with self.assertRaises(ValueError):
                enrich(x)


if __name__ == '__main__':
    unittest.main()
