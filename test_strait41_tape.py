"""Offline checks of E41 historical encoding, independent of teacher and study data."""
from __future__ import annotations

import random
import unittest

import numpy as np

from mqr.go import GoBoard
from mqr.studies.strait41_tape import BASE, NAMES, TURN, WINDOW, Tape, encode


KO = [12, 2, 1, 13, 10, 22, 21, 11]


def legal_game(seed: int) -> list[int]:
    """Include passes, keep the first 48 plies nonterminal."""
    rng = random.Random(seed)
    board = GoBoard(10)
    for i in range(48):
        candidates = list(range(100))
        rng.shuffle(candidates)
        move = next(p for p in candidates if board.is_legal(p))
        board.play(100 if i in (9, 24, 36) else move)
    return board.move_history


class TapeChecks(unittest.TestCase):
    def test_orthogonal_shift_and_fifo_budget(self) -> None:
        np.testing.assert_array_equal(TURN.T @ TURN, np.eye(WINDOW))
        np.testing.assert_array_equal(np.linalg.matrix_power(TURN, WINDOW), -np.eye(WINDOW))
        ring, fifo = Tape(), Tape(True)
        a, b = GoBoard(10), GoBoard(10)
        for point in legal_game(4101):
            ring.play(a, point)
            fifo.play(b, point)
            self.assertEqual(ring.state.nbytes, fifo.state.nbytes)
            self.assertEqual(ring.state.nbytes, 6400)
            if ring.count >= 8 and ring.count % 2 == 0:
                np.testing.assert_array_equal(ring.read(), fifo.read())
        self.assertFalse(np.array_equal(ring.state, fifo.state))

    def test_independent_per_ply_reconstruction(self) -> None:
        for moves in (legal_game(4102), KO + [79, 80, 87, 98],
                      [0, 10, 1, 11, 50, 65, 90, 2]):
            board = GoBoard(10)
            states = [board.board.copy()]
            for point in moves:
                board.play(point)
                states.append(board.board.copy())
            frames = encode(moves)
            self.assertEqual(frames.shape, (3, 32, 10, 10))
            self.assertEqual(frames.dtype, np.float32)
            self.assertTrue(np.isfinite(frames).all())
            self.assertEqual(len(set(NAMES)), 32)
            for frame, age in zip(frames.reshape(3, 32, 100), (0, 4, 8)):
                k = len(moves) - age
                for offset in (0, 1, 2, 3, 4, 8):
                    name = f'board_{offset}' if offset else 'stone'
                    np.testing.assert_array_equal(frame[NAMES.index(name)], states[max(0, k-offset)])
                for step in range(1, 9):
                    t = k + 1 - step
                    changes = np.zeros(100)
                    if t > 0:
                        changes = .5 * np.subtract(states[t], states[t-1])
                        point = moves[t-1]
                        if point != 100:
                            changes[point] = states[t][point]
                    np.testing.assert_array_equal(frame[NAMES.index(f'event_{step}')], changes)

    def test_causal_and_exact_when_wrapped(self) -> None:
        for seed in (4103, 4104):
            moves = legal_game(seed)
            for n in (16, 18, 20, 24, 32, 40, 48):
                frames = encode(moves[:n])
                for age in (4, 8):
                    past = encode(moves[:n-age])
                    np.testing.assert_array_equal(frames[age//4], past[0])

    def test_same_board_and_different_history(self) -> None:
        moves = [0, 66, 33, 44, 70, 75, 27, 95]
        other = moves[:-4] + [moves[-2], moves[-1], moves[-4], moves[-3]]
        a, b = encode(moves)[0], encode(other)[0]
        np.testing.assert_array_equal(a[:BASE], b[:BASE])
        self.assertFalse(np.array_equal(a[BASE:], b[BASE:]))
        self.assertEqual(a[0, 0, 0], 1.)
        self.assertEqual(a[0, 6, 6], -1.)

    def test_ko_captures_and_pass(self) -> None:
        after = encode(KO)[0].reshape(32, 100)
        self.assertEqual(after[NAMES.index('simple_ko'), 12], 1.)
        self.assertEqual(after[NAMES.index('recent_capture'), 12], -1.)
        self.assertEqual(after[NAMES.index('event_1'), 12], -.5)
        self.assertEqual(after[NAMES.index('event_1'), 11], -1.)
        self.assertEqual(after[NAMES.index('atari'), 11], -1.)
        self.assertEqual(after[NAMES.index('black_capture'), 12], .25)
        with self.assertRaises(ValueError):
            encode(KO + [12, 23])
        multi = encode([0, 10, 1, 11, 50, 65, 90, 2])[0]
        self.assertEqual(multi[NAMES.index('recent_capture')].sum(), -2.)
        self.assertEqual(multi[NAMES.index('simple_ko')].sum(), 0.)
        passed = encode(KO + [60, 100])[0]
        self.assertTrue((passed[NAMES.index('pass')] == 1).all())
        self.assertEqual(np.count_nonzero(passed[NAMES.index('event_1')]), 0)
        self.assertEqual(np.count_nonzero(passed[NAMES.index('simple_ko')]), 0)

    def test_invalid_inputs(self) -> None:
        for moves in (KO[:-2], KO + [50], KO + [101, 29], KO + [30, 30],
                      KO + [100, 100, 25, 45]):
            with self.assertRaises(ValueError):
                encode(moves)
        with self.assertRaises(ValueError):
            Tape().play(GoBoard(9), 1)
        board = GoBoard(10)
        board.play(1)
        with self.assertRaises(ValueError):
            Tape().play(board, 0)


if __name__ == '__main__':
    unittest.main()
