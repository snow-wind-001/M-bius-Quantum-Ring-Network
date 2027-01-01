"""Offline E8 checkpoint tests on real lesson proposals and purchased verdicts."""
from __future__ import annotations

import base64
import hashlib
import json
import unittest

import numpy as np

from mqr.studies.compose_checkpoint import dump as dump_base, load as load_base
from mqr.studies.compose_portable import Portable
from mqr.studies.compose_student import sign
from mqr.studies.factor_checkpoint import dump, load
from mqr.studies.factor_student import Book, Lesson, MODES
from test_compose_student import BITS, QUERIES, SAME, STATES, trained

VERSION = "synthetic-factors-v1"
A, B, C, D = BITS.T


def lesson(book: Book, pair: tuple[int, int], y: np.ndarray, *, seed: int = 8851,
           reject: bool = False) -> tuple[list, dict]:
    """Run four real commitments. Only the final eight verdicts may be inverted."""
    trial = Lesson(book, seed)
    trace = []
    for j in range(4):
        query = QUERIES[pair[int(j == 3)]]
        scores, mask = trial.action(STATES[4], query)
        truth = -y if reject and j == 3 else y
        row = trial.feedback((sign(scores[mask]) == truth[mask]).tolist())
        trace.append((scores.tolist(), mask.tolist(), row))
    return trace, trial.result


def revised(raw: bytes, mutate) -> bytes:
    """Recompute the transport digest so we test content checks, not just bit rot."""
    header, payload = raw.split(b"\n", 1)
    data = json.loads(payload[32:])
    mutate(data)
    body = json.dumps(data).encode()
    return header+b"\n"+hashlib.sha256(body).digest()+body


def replace(item: dict, pos: tuple, value: float) -> None:
    a = np.frombuffer(base64.b64decode(item["values"]), dtype=item["dtype"])
    a = a.reshape(item["shape"]).copy()
    a[pos] = value
    item["values"] = base64.b64encode(a.tobytes()).decode("ascii")


class FactorCheckpointTests(unittest.TestCase):
    def test_empty_book_and_portable_base(self) -> None:
        student = load_base(dump_base(trained(), VERSION), VERSION, student_type=Portable)
        book = Book(student, capacity=6)
        raw = dump(book, VERSION)
        clone = load(raw, VERSION)
        self.assertIsInstance(clone.base, Portable)
        self.assertEqual(clone.capacity, 6)
        self.assertEqual(clone.paid, 0)
        self.assertEqual(dump(clone, VERSION), raw)
        self.assertEqual(lesson(book, (4, 5), A*C), lesson(clone, (4, 5), A*C))
        self.assertEqual(dump(clone, VERSION), dump(book, VERSION))

    def test_resume_every_mode_and_compare_next_paid_actions(self) -> None:
        for mode in MODES:
            with self.subTest(mode=mode):
                book = Book(trained(), mode)
                for pair, truth in [((4, 5), SAME), ((6, 7), A*D)]:
                    self.assertEqual(lesson(book, pair, truth)[1]["action"], "add")
                self.assertEqual(lesson(book, (8, 9), SAME)[1]["action"], "bind")
                raw = dump(book, VERSION)
                clone = load(raw, VERSION)
                self.assertEqual(dump(clone, VERSION), raw)
                self.assertEqual((book.mode, book.capacity), (clone.mode, clone.capacity))
                self.assertEqual(clone.cost(), book.cost())
                self.assertEqual(clone.receipts, book.receipts)
                self.assertFalse(np.shares_memory(book.w, clone.w))
                self.assertFalse(np.shares_memory(book.base.w, clone.base.w))
                self.assertEqual(clone.base.check(), book.base.check())
                self.assertLessEqual(clone.check(), 1e-8)
                for q in QUERIES:
                    np.testing.assert_array_equal(book.score(STATES[4], q), clone.score(STATES[4], q))
                    before, a = book.prior(q)
                    after, b = clone.prior(q)
                    self.assertEqual(a, b)
                    np.testing.assert_array_equal(before, after)
                # This new query requires ranking unseen candidates and committing
                # action masks. The next lesson's external seed is held fixed.
                self.assertEqual(lesson(book, (10, 11), B*C, seed=8852),
                                 lesson(clone, (10, 11), B*C, seed=8852))
                self.assertEqual(dump(clone, VERSION), dump(book, VERSION))
                self.assertEqual(sum(r["n"] for r in clone.receipts), clone.paid)

    def test_failures_and_reuse_charge_without_republishing(self) -> None:
        book = Book(trained(), capacity=1)
        cases = [((0, 5), False, "protected"), ((4, 4), False, "duplicate"),
                 ((4, 5), True, "freeze"), ((4, 5), False, "add"),
                 ((4, 5), False, "reuse"), ((6, 7), False, "capacity")]
        for queries, reject, outcome in cases:
            previous = book.w.copy()
            previous_paid = book.paid
            _, receipt = lesson(book, queries, SAME, reject=reject)
            self.assertEqual(receipt["action"], outcome)
            self.assertEqual(book.paid-previous_paid, receipt["n"])
            if outcome != "add":
                np.testing.assert_array_equal(previous, book.w)
            book = load(dump(book, VERSION), VERSION)
        self.assertEqual(len(book.ids), 2)
        self.assertEqual(len(book.receipts), len(cases))

    def test_paid_partial_or_unreceipted_work_is_rejected(self) -> None:
        book = Book(trained())
        trial = Lesson(book, 8853)
        action, mask = trial.action(STATES[4], QUERIES[4])
        trial.feedback((sign(action[mask]) == SAME[mask]).tolist())
        self.assertEqual(book.paid, 4)
        with self.assertRaises(RuntimeError):
            dump(book, VERSION)
        book = Book(trained())
        book.register((QUERIES[4], QUERIES[5]), 9)
        with self.assertRaises(ValueError):
            dump(book, VERSION)
        book = Book(trained())
        book.base.begin()
        with self.assertRaises(RuntimeError):
            dump(book, VERSION)

    def test_reject_unobserved_direction_even_when_old_scores_do_not_move(self) -> None:
        book = Book(trained())
        lesson(book, (4, 5), SAME)
        drift = book.check()
        book.w[0, -1] += 1.
        self.assertEqual(book.check(), drift)
        with self.assertRaises(ValueError):
            dump(book, VERSION)

    def test_corruption_and_invalid_evidence_are_rejected(self) -> None:
        book = Book(trained())
        lesson(book, (4, 5), SAME)
        raw = dump(book, VERSION)
        with self.assertRaises(ValueError):
            load(raw, VERSION+"-other")
        for broken in (b"", b"invalid", raw[:-1], raw+b"!", raw[:90]+bytes([raw[90]^1])+raw[91:]):
            with self.assertRaises(ValueError):
                load(broken, VERSION)
        for case, change in {
            "base": lambda d: d.update(base="AAAA"),
            "type": lambda d: d.update(base_type="unsafe"),
            "mode": lambda d: d.update(mode="unknown"),
            "capacity": lambda d: d.update(capacity=0),
            "paid": lambda d: d.update(paid=0),
            "cost": lambda d: d["cost"].update(keys=4),
            "keys": lambda d: d.update(keys=1),
            "shape": lambda d: d["weights"]["shape"].reverse(),
            "typecode": lambda d: d["ids"].update(dtype="O"),
            "weights": lambda d: replace(d["weights"], (0, 0), np.nan),
            "identity": lambda d: replace(d["ids"], (0,), 2),
            "dictionary": lambda d: replace(d["programs"], (0, 2), 8),
            "factors": lambda d: replace(d["factors"], (0, 0), 3),
            "context": lambda d: replace(d["contexts"], (0, 0), 0.),
            "index": lambda d: d["receipts"][0].update(index=200),
            "verdict": lambda d: d["receipts"][0].update(action="bind"),
            "step": lambda d: d["receipts"][0].update(step=0.),
            "drift": lambda d: d["receipts"][0].update(drift=.01),
            "too few labels": lambda d: d["receipts"][0].update(n=8),
            "validation": lambda d: d["receipts"][0].update(hits=6),
            "ties": lambda d: d["receipts"][0].update(ties=2),
            "errors": lambda d: d["receipts"][0].update(errors=4),
        }.items():
            with self.subTest(case=case), self.assertRaises(ValueError):
                load(revised(raw, change), VERSION)


if __name__ == "__main__":
    unittest.main()
