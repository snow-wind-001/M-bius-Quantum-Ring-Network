"""E10 independent GoBoard replay, three-block interventions and selective billing."""
from __future__ import annotations

from itertools import product
import unittest

import numpy as np

from experiments.orbit_arena import draw
from mqr.go import BLACK, WHITE, GoBoard
from mqr.studies.bridge_board import CANDIDATES


def sign(p: int) -> tuple[int, int]:
    r, c = divmod(p, 10)
    return (1 if r >= 5 else -1, 1 if c >= 5 else -1)


def replay(row: np.ndarray) -> GoBoard:
    board = GoBoard(10)
    for point in row.tolist():
        if board.play(point).captures:
            raise AssertionError("Unexpected capture")
    return board


class OrbitArenaTests(unittest.TestCase):
    def test_three_blocks_orientations_full_cross_and_shared_nuisance(self) -> None:
        seen, orders = set(), set()
        for seed in range(96):
            delay = 2*(seed % 16)
            sample = draw(seed, delay)
            moves, truth = sample.moves, sample.truth
            self.assertEqual(moves.shape, (16, 12+delay))
            self.assertEqual(truth.shape, (16, 3, 4))
            self.assertEqual(moves.dtype, np.int64)
            self.assertEqual(truth.dtype, np.int64)
            self.assertTrue(((moves >= 0) & (moves < 100)).all())
            self.assertFalse(np.isin(moves, CANDIDATES).any())
            self.assertTrue(np.all(moves[:, 12:] == moves[0, 12:]))
            for row, observed in zip(moves, truth):
                self.assertEqual(len(set(row)), len(row))
                for j, (b, w, x, y) in enumerate(row[:12].reshape(3, 4)):
                    self.assertEqual(tuple(observed[j]), sign(b)+sign(w))
                    self.assertEqual(sign(x), tuple(-v for v in sign(b)))
                    self.assertEqual(sign(y), tuple(-v for v in sign(w)))
            # The same two placements are exchanged inside each block for each color.
            for block in range(3):
                for color in (0, 1):
                    pos = 4*block + color
                    self.assertEqual(len({tuple(sorted(r[[pos, pos+2]])) for r in moves}), 1)
            black = [tuple(x) for x in truth[:, :, 0]]
            white = [tuple(x) for x in truth[:, :, 2]]
            self.assertEqual(set(black), set(product((-1, 1), repeat=3)))
            self.assertEqual(len(set(white)), 2)
            self.assertIn(tuple(-v for v in white[0]), set(white))
            self.assertEqual(set(zip(black, white)), set(product(set(black), set(white))))
            orient = truth[:, :, ::2]*truth[:, :, 1::2]
            self.assertTrue((orient == orient[0]).all())
            seen.add(tuple(orient[0].ravel()))
            orders.add(tuple(black))
        self.assertGreater(len(seen), 30)
        self.assertGreater(len(orders), 80)

    def test_seed_delay_pairing_and_immutable_windows(self) -> None:
        sample = draw(177, 30)
        other = draw(np.int64(177), np.int32(30))
        np.testing.assert_array_equal(sample.moves, other.moves)
        np.testing.assert_array_equal(sample.truth, other.truth)
        for delay in range(0, 32, 2):
            shorter = draw(177, delay)
            np.testing.assert_array_equal(sample.moves[:, :12+delay], shorter.moves)
            np.testing.assert_array_equal(sample.truth, shorter.truth)
        self.assertFalse(np.array_equal(sample.moves, draw(178, 30).moves))
        for values in (sample.moves, sample.truth, sample.fork().moves):
            with self.assertRaises(ValueError):
                values.flat[0] = 0
            with self.assertRaises(ValueError):
                values.setflags(write=True)
        for seed in (-1, True, 4.5, "3"):
            with self.assertRaises(ValueError):
                draw(seed)
        for delay in (-2, -1, 1, 3, 32, 6.0, False):
            with self.assertRaises(ValueError):
                draw(9, delay)

    def test_same_board_legal_masks_and_both_decisions_replayed_for_every_row(self) -> None:
        for delay in range(0, 32, 2):
            sample = draw(12100+delay, delay)
            trial = sample.fork()
            first = np.where(np.arange(16) % 2, 1, -1)
            second = np.where(np.arange(16) % 4 < 2, 1, -1)
            trial.play(action=first)
            branches, added = trial.reply()
            trial.finish(second=second)
            self.assertEqual(trial.complete, 16)
            np.testing.assert_array_equal(branches, first < 0)
            np.testing.assert_array_equal(added[:, 0], np.where(first > 0, 4, 95))
            np.testing.assert_array_equal(added[:, 1], np.where(first > 0, 3, 85))
            ref = replay(sample.moves[0])
            menu = ref.legal_moves()
            for i, row in enumerate(sample.moves):
                board = replay(row)
                self.assertEqual(board.position_key(), ref.position_key())
                self.assertEqual(board.legal_moves(), menu)
                self.assertEqual(board.to_play, BLACK)
                for point in CANDIDATES:
                    fork = board.copy()
                    first_move = fork.play(point)
                    self.assertEqual((first_move.player, first_move.captures), (BLACK, 0))
                    ordered = sorted(range(100), key=lambda p: (
                        abs(p // 10-point // 10)+abs(p % 10-point % 10), p))
                    reply = next(p for p in ordered if fork.is_legal(p))
                    move = fork.play(reply)
                    self.assertEqual((move.player, move.captures), (WHITE, 0))
                    options = [p for p in ordered if fork.is_legal(p)][:2]
                    self.assertEqual(len(options), 2)
                    for j, option in enumerate(options):
                        finished = fork.copy()
                        last = finished.play(option)
                        self.assertEqual((last.player, last.captures), (BLACK, 0))
                        finished.play(finished.pass_action)
                        finished.play(finished.pass_action)
                        self.assertTrue(finished.game_over)
                        if point == added[i, 0] and j == int(second[i] < 0):
                            self.assertEqual(reply, added[i, 1])
                            shared = trial._games[i]
                            self.assertEqual(shared.position_key(), finished.position_key())
                            self.assertEqual(shared.move_history[-5:], finished.move_history[-5:])
                            self.assertEqual(shared.consecutive_passes, 2)

    def test_only_after_finish_one_settlement_and_independent_forks(self) -> None:
        sample = draw(991, 4)
        a, b = sample.fork(), sample.fork()
        labels, second = sample.truth[:, 0, 0], sample.truth[:, 2, 3]
        mask = np.arange(16) % 3 == 0
        action = labels.copy()
        action[::2] *= -1
        expected = (action[mask] == labels[mask]).tolist()
        with self.assertRaises(RuntimeError):
            a.feedback(labels, mask)
        with self.assertRaises(RuntimeError):
            a.reply()
        a.play(action)
        action[:] *= -1
        with self.assertRaises(RuntimeError):
            a.feedback(labels, mask)
        with self.assertRaises(RuntimeError):
            a.play(action)
        with self.assertRaises(RuntimeError):
            a.finish(second)
        branch, added = a.reply()
        branch[:] = -4
        added[:] = -1
        with self.assertRaises(RuntimeError):
            a.feedback(labels, mask)
        self.assertEqual((a.complete, a.paid), (0, 0))
        a.finish(second)
        self.assertEqual((a.complete, a.paid), (16, 0))
        paid = a.feedback(labels, mask)
        self.assertEqual(paid, expected)
        self.assertTrue(all(type(v) is bool for v in paid))
        self.assertEqual(a.paid, int(mask.sum()))
        with self.assertRaises(RuntimeError):
            a.feedback(labels, ~mask)
        self.assertEqual((b.complete, b.paid, sample.complete, sample.paid), (0, 0, 0, 0))
        b.play(action)
        b.reply()
        b.finish(-second)
        self.assertEqual(b.feedback(labels, mask), [not v for v in expected])
        self.assertEqual((a.complete, a.paid), (16, int(mask.sum())))
        c = a.fork()
        self.assertEqual((c.complete, c.paid), (0, 0))
        c.play(labels)
        c.reply()
        c.finish(-second)
        self.assertEqual(c.feedback(labels, np.zeros(16, bool)), [])
        with self.assertRaises(RuntimeError):
            c.feedback(labels, mask)

    def test_invalid_calls_are_retryable_and_second_action_never_priced(self) -> None:
        sample = draw(1000)
        signs = np.ones(16, dtype=int)
        invalid = (np.ones(16, dtype=bool), signs*0, signs[:15], signs[:, None], signs*np.nan)
        for sign2 in (signs, -signs):
            test = sample.fork()
            for bad in invalid:
                with self.assertRaises(ValueError):
                    test.play(bad)
            test.play(signs)
            test.reply()
            for bad in invalid:
                with self.assertRaises(ValueError):
                    test.finish(bad)
            test.finish(sign2)
            for bad in invalid:
                with self.assertRaises(ValueError):
                    test.feedback(bad, signs > 0)
            for mask in (True, signs, signs[:15] > 0, signs[:, None] > 0):
                with self.assertRaises(ValueError):
                    test.feedback(signs, mask)
            self.assertEqual(test.paid, 0)
            self.assertEqual(test.feedback(signs, signs > 0), [True]*16)
            self.assertEqual((test.paid, test.complete), (16, 16))


if __name__ == "__main__":
    unittest.main()
