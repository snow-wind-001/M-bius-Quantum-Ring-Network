"""Offline tests of E19's finite, frozen Student policy."""
from dataclasses import replace
from hashlib import sha256
import unittest

import numpy as np

from experiments.shore_retire import Offline, graduate, verify
from mqr.studies.shore_agent import Student


def student() -> Student:
    p = Student()
    p.activate("root", np.eye(64)[0])
    rows = np.eye(8)
    rows[1, :2] = [.5, .5]
    rows[2] = [.04, .96] + [0.] * 6
    rows[3] = [.040000001, .959999999] + [0.] * 6
    rows[4] = [.5 + 1e-12, .5 - 1e-12] + [0.] * 6
    p._write("root", rows, None)
    p.book["root"].visits[:] = np.arange(8)
    return p


class TestRetire(unittest.TestCase):
    def test_thresholds_and_integrity(self) -> None:
        p = student()
        snapshot = p.weights.copy()
        session, count = graduate(p)
        self.assertEqual(count, 8 * 256 * 4)
        np.testing.assert_array_equal(snapshot, p.weights)
        np.testing.assert_array_equal(p.book["root"].visits, np.arange(8))
        self.assertIsNone(p.pending)
        table = session.policy
        self.assertEqual(table.dense.bit_count(), 3)
        self.assertEqual(len(table.pack()), 7 + 5 + 3 * 64)
        for index, expected in enumerate([(1, False), (0, True), (0, False),
                                          (0, True), (0, True)]):
            self.assertEqual(table.decide(index, 1, False), expected)
            self.assertEqual(table.decide(index, 1, True), (expected[0], True))
        for pos in (0, 1):
            bad = bytearray(table.blocks)
            bad[pos] ^= 1
            with self.assertRaises(ArithmeticError):
                verify(p, replace(table, blocks=bytes(bad)))

    def test_session_matches_skipped_receipts(self) -> None:
        p = student()
        session, _ = graduate(p)
        for obj in (p, session):
            for move in (100, 1, 2, 3, 4, 5, 6, 7):
                obj.observe(move)
        with self.assertRaises(ValueError):
            session.offer("root", 2, True, (0, 99))
        with self.assertRaises(ValueError):
            session.offer("unknown", 2, True, (0, 99))
        rng = np.random.default_rng(92199)
        for k in range(192):
            move, a, b = map(int, rng.choice(100, 3, replace=False))
            p.observe(move)
            session.observe(move)
            self.assertEqual(p.delay.rows, list(session.fifo))
            index, far = k % 8, bool((k // 8) % 2)
            asked = p.offer("root", p.names["root"], index, far, (a, b))
            self.assertEqual(session.offer("root", index, far, (a, b)), (asked.choice, asked.buy))
            p.settle(None, skip=asked.buy)
            self.assertEqual(list(session.phase), list(p.book["root"].visits % 8))
            if k == 43:
                snapshot = session.pack()
                digest = sha256(snapshot).hexdigest()
                with self.assertRaises(ValueError):
                    Offline.restore(snapshot[:-1], digest)
                session = Offline.restore(snapshot, digest)
                self.assertEqual(session.pack(), snapshot)
        p.offer("root", p.names["root"], 0, False, (0, 99))
        with self.assertRaises(ValueError):
            graduate(p)
        session.clear_board()
        self.assertEqual(sum(session.fifo), 0)


if __name__ == "__main__":
    unittest.main()
