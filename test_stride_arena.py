"""Offline five-block interventions, direct GoBoard replay and payment checks."""
from __future__ import annotations

from itertools import product
import unittest
from unittest.mock import patch

import numpy as np

from experiments.stride_arena import _safe, draw
from mqr.go import BLACK, WHITE, GoBoard


class StrideArenaTests(unittest.TestCase):
    def test_exact_five_bit_cube_with_fixed_white_order_and_random_directions(self) -> None:
        white_patterns, orientations, permutations = set(), set(), set()
        for seed in range(96):
            lag = 2*(seed % 13)
            episode = draw(seed, lag)
            m, y = episode.moves, episode.truth
            self.assertEqual((m.shape, y.shape), ((32, 20+lag), (32, 5, 4)))
            self.assertEqual((m.dtype, y.dtype), (np.int64, np.int64))
            self.assertTrue(np.all((m >= 0) & (m < 100)))
            self.assertFalse(np.isin(m, (4, 95)).any())
            self.assertEqual(set(y.ravel()), {-1, 1})
            self.assertTrue(np.all(m[:, 20:] == m[0, 20:]))
            self.assertTrue(np.all(m[:, 1:20:2] == m[0, 1:20:2]))
            self.assertTrue(np.all(y[:, :, 2:] == y[0, :, 2:]))
            black = list(map(tuple, y[:, :, 0]))
            self.assertEqual(sorted(black), list(product((-1, 1), repeat=5)))
            self.assertEqual(sorted(map(tuple, y[:, :, 1])), list(product((-1, 1), repeat=5)))
            direction = y[:, :, ::2]*y[:, :, 1::2]
            self.assertTrue(np.all(direction == direction[0]))
            white_patterns.add(tuple(y[0, :, 2]))
            orientations.add(tuple(direction[0].ravel()))
            permutations.add(tuple(black))
            # Ascending row changes must independently flip any single black order.
            where = {word: i for i, word in enumerate(black)}
            i = 0
            for k in range(5):
                j = where[tuple(-v if k == t else v for t, v in enumerate(black[i]))]
                self.assertEqual(np.flatnonzero(m[i] != m[j]).tolist(), [4*k, 4*k+2])
                self.assertEqual(m[i, 4*k], m[j, 4*k+2])
            blocks = m[:, :20].reshape(32, 5, 4)
            for color in range(2):
                for offset in (0, 2):
                    point = blocks[:, :, color+offset]
                    high = np.stack((point // 10 >= 5, point % 10 >= 5), axis=-1)
                    expected = (1-offset)*(2*high.astype(int)-1)
                    np.testing.assert_array_equal(y[:, :, 2*color:2*color+2], expected)
        self.assertGreater(len(white_patterns), 20)
        self.assertGreater(len(orientations), 80)
        self.assertEqual(len(permutations), 96)

    def test_rejected_layout_cannot_resample_order_or_orientation(self) -> None:
        original = draw(11005, 12)
        calls = 0

        def reject_initial(points: set[int]) -> bool:
            nonlocal calls
            calls += 1
            return calls > 5 and _safe(points)

        with patch("experiments.stride_arena._safe", side_effect=reject_initial):
            altered = draw(11005, 12)
        self.assertGreater(calls, 5)
        self.assertFalse(np.array_equal(original.moves, altered.moves))
        np.testing.assert_array_equal(original.truth, altered.truth)

    def test_legal_masks_and_both_continuations_on_every_delay(self) -> None:
        for delay in range(0, 25, 2):
            ep = draw(11491+delay, delay)
            first = np.where(np.arange(32) % 2, 1, -1)
            second = np.where(np.arange(32) % 4 < 2, 1, -1)
            trial = ep.fork()
            trial.play(first)
            branch, additions = trial.reply()
            trial.finish(second)
            self.assertEqual(trial.complete, 32)
            np.testing.assert_array_equal(branch, first < 0)
            np.testing.assert_array_equal(additions[:, 0], np.where(first > 0, 4, 95))
            np.testing.assert_array_equal(additions[:, 1], np.where(first > 0, 3, 85))
            for i, row in enumerate(ep.moves):
                self.assertEqual(len(set(row)), len(row))
                board = GoBoard(10)
                for point in row.tolist():
                    self.assertEqual(board.play(point).captures, 0)
                self.assertEqual(board.to_play, BLACK)
                if i == 0:
                    key, menu = board.position_key(), board.legal_moves()
                self.assertEqual(board.position_key(), key)
                self.assertEqual(board.legal_moves(), menu)
                for choice in (4, 95):
                    game = board.copy()
                    self.assertTrue(game.is_legal(choice))
                    outcome = game.play(choice)
                    self.assertEqual((outcome.player, outcome.captures), (BLACK, 0))
                    near = sorted(range(100), key=lambda p: (
                        abs(p // 10-choice // 10)+abs(p % 10-choice % 10), p))
                    p = next(p for p in near if game.is_legal(p))
                    reply = game.play(p)
                    self.assertEqual((reply.player, reply.captures), (WHITE, 0))
                    options = [q for q in near if game.is_legal(q)][:2]
                    self.assertEqual(len(options), 2)
                    for j, q in enumerate(options):
                        final = game.copy()
                        move = final.play(q)
                        self.assertEqual((move.player, move.captures), (BLACK, 0))
                        final.play(final.pass_action)
                        final.play(final.pass_action)
                        self.assertTrue(final.game_over)
                        if choice == additions[i, 0] and j == int(second[i] < 0):
                            actual = trial._parts[i//16]._games[i % 16]
                            self.assertEqual(actual.position_key(), final.position_key())
                            self.assertEqual(actual.move_history[-5:], final.move_history[-5:])

    def test_postgame_boolean_receipts_and_fork_isolation(self) -> None:
        ep = draw(511, 18)
        a, b = ep.fork(), ep.fork()
        labels = ep.truth[:, 3, 0] * ep.truth[:, 4, 1]
        action = ep.truth[:, 1, 1].copy()
        second = ep.truth[:, 0, 0]
        mask = np.isin(np.arange(32), [0, 3, 6, 12, 15, 16, 21, 31])
        expected = (action[mask] == labels[mask]).tolist()
        with self.assertRaises(RuntimeError):
            a.feedback(labels, mask)
        with self.assertRaises(RuntimeError):
            a.reply()
        a.play(action)
        action *= -1
        with self.assertRaises(RuntimeError):
            a.feedback(labels, mask)
        with self.assertRaises(RuntimeError):
            a.finish(second)
        branch, additions = a.reply()
        branch[:] = 99
        additions[:] = -1
        with self.assertRaises(RuntimeError):
            a.feedback(labels, mask)
        self.assertEqual((a.complete, a.paid), (0, 0))
        a.finish(second)
        self.assertEqual((a.complete, a.paid), (32, 0))
        verdicts = a.feedback(labels, mask)
        self.assertEqual(verdicts, expected)
        self.assertTrue(all(type(v) is bool for v in verdicts))
        self.assertEqual(a.paid, 8)
        with self.assertRaises(RuntimeError):
            a.feedback(labels, ~mask)
        self.assertEqual((ep.paid, ep.complete, b.paid, b.complete), (0, 0, 0, 0))
        b.play(action)
        b.reply()
        b.finish(-second)
        self.assertEqual(b.feedback(labels, mask), [not v for v in expected])
        c = a.fork()
        c.play(labels)
        c.reply()
        c.finish(second)
        self.assertEqual(c.feedback(labels, np.zeros(32, bool)), [])
        self.assertEqual((c.paid, c.complete), (0, 32))
        with self.assertRaises(RuntimeError):
            c.feedback(labels, mask)

    def test_reproducibility_range_and_input_rejection_before_either_half_commits(self) -> None:
        ep = draw(np.int64(69), np.int64(24))
        for lag in range(0, 25, 2):
            np.testing.assert_array_equal(ep.moves[:, :20+lag], draw(69, lag).moves)
        for x in (ep.moves, ep.truth, ep.fork().moves):
            with self.assertRaises(ValueError):
                x.setflags(write=True)
        for seed in (True, -1, 7., "hello"):
            with self.assertRaises(ValueError):
                draw(seed)
        for delay in (False, -2, 1, 26, 4.0):
            with self.assertRaises(ValueError):
                draw(99, delay)
        valid = np.ones(32, dtype=np.int64)
        bad = (valid.astype(bool), valid[:16], valid[:, None], np.r_[valid[:-1], np.nan],
               np.r_[valid[:-1], 0])
        for wrong in bad:
            with self.assertRaises(ValueError):
                ep.play(wrong)
        ep.play(valid)
        ep.reply()
        for wrong in bad:
            with self.assertRaises(ValueError):
                ep.finish(wrong)
        ep.finish(-valid)
        for wrong in bad:
            with self.assertRaises(ValueError):
                ep.feedback(wrong, valid > 0)
        for mask in (valid, valid[:16] > 0, valid[:, None] > 0, True):
            with self.assertRaises(ValueError):
                ep.feedback(valid, mask)
        self.assertEqual(ep.paid, 0)
        self.assertEqual(ep.feedback(valid, valid > 0), [True]*32)
        self.assertEqual(ep.paid, 32)


if __name__ == "__main__":
    unittest.main()
