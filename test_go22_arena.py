"""Check Go22 paired matches, payment order and independent trace validation."""

import copy
import json
import random
import unittest

from mqr.go import GoBoard
from mqr.studies.go22_arena import play, verify


def opening(seed: int) -> list[int]:
    board = GoBoard(10)
    for point in random.Random(seed).sample(range(100), 100):
        if board.is_legal(point):
            board.play(point)
            if len(board.move_history) == 56:
                return board.move_history
    raise AssertionError("No legal opening")


def answer(moves: list[int], key: int) -> int:
    return moves[key] % 2


class Go22ArenaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.starts = [opening(i) for i in range(6)]
        cls.teach = [True, True, False, True, True, True]
        cls.payments, cls.events = [], []

        def predict(moves, key):
            cls.events.append("predict")
            return int(len(cls.payments) >= 2)

        def label(moves, key):
            cls.events.append("grade")
            return answer(moves, key)

        def update(rows):
            cls.events.append("update")
            cls.payments.append(rows)
            return len(cls.payments) == 2

        trace = play(cls.starts, cls.teach, predict, label, update)
        cls.live = json.loads(json.dumps(trace))
        cls.frozen = play(cls.starts, cls.teach, lambda moves, key: 0, answer)

    def test_prequential_payment_and_rejection(self):
        summary = verify(self.live, self.starts, self.teach, answer)
        self.assertEqual((summary["feedback"], summary["pending"], summary["sealed_total"]), (40, 8, 8))
        self.assertEqual((summary["attempts"], summary["accepted"], self.live["final_version"]), (2, 1, 1))
        expected_events, rows = [], []
        for j, game in enumerate(self.live["games"]):
            self.assertEqual(game["moves"][-2:], [100, 100])
            self.assertEqual(sorted(d["key"] for d in game["decisions"]), list(range(4)))
            for d in game["decisions"]:
                expected_events.extend(["predict", "grade"])
                self.assertEqual((d["pick"], d["version"]), (int(j >= 10), int(j >= 10)))
                if self.teach[j // 2]:
                    rows.append((self.starts[j // 2], d["key"], d["label"]))
                    if len(rows) % 16 == 0:
                        expected_events.append("update")
        self.assertEqual(self.events, expected_events)
        self.assertEqual(self.payments, [rows[:16], rows[16:32]])

    def test_frozen_games_use_no_feedback(self):
        summary = verify(self.frozen, self.starts, self.teach, answer)
        self.assertEqual((summary["feedback"], summary["attempts"], summary["pending"]), (0, 0, 0))
        for live, frozen in zip(self.live["games"][:10], self.frozen["games"][:10]):
            self.assertEqual(live["moves"], frozen["moves"])

    def test_reject_tampering_and_split_overlap(self):
        for field in ("label", "key", "version", "paid", "pick"):
            damaged = copy.deepcopy(self.live)
            damaged["games"][0]["decisions"][0][field] ^= 1
            with self.assertRaises(AssertionError):
                verify(damaged, self.starts, self.teach, answer)
        for field in ("accepted", "game", "ply"):
            damaged = copy.deepcopy(self.live)
            damaged["updates"][0][field] ^= 1
            with self.assertRaises(AssertionError):
                verify(damaged, self.starts, self.teach, answer)
        damaged = copy.deepcopy(self.live)
        damaged["games"][0]["moves"][57] = 100
        with self.assertRaises(AssertionError):
            verify(damaged, self.starts, self.teach, answer)
        with self.assertRaises(ValueError):
            play(self.starts[:1] * 2, [True, False], answer, answer)


if __name__ == "__main__":
    unittest.main()
