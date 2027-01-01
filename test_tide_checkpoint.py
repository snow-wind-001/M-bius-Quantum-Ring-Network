"""Offline E12 replay checks with a synthetic published E11 readout."""
from __future__ import annotations

import base64
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from mqr.studies.compose_student import sign
from mqr.studies.stride_language import bodies as pair_text
from mqr.studies.tide_checkpoint import MAGIC, dump, load, receipt, write
from mqr.studies.tide_language import bodies
from mqr.studies.tide_student import Learner
from test_stride_student import Q, code, make_student, teach

ROOT = "3"*64
KEY = (0, 1, 2)


def learner() -> Learner:
    parent = make_student()
    teach(parent, (0, 1), code(0, 4), 4)
    parent.stored = set(range(5))
    parent.counts[[0, 1, 2], [0, 4, 8]] += 4
    return Learner(parent, "active")


def offer(s: Learner, j: int) -> tuple:
    rng = np.random.default_rng([13390, j])
    bits = rng.choice([-1, 1], (32, 5, 4))
    draw = np.array([29, 31])
    if j >= 8:
        bits[draw, 2, 0] = np.array([-1, 1])*bits[draw, 0, 0]*bits[draw, 1, 0]
    target = bits[:, 0, 0]*bits[:, 1, 0]*bits[:, 2, 0]
    q = Q[6+int(j >= 8)]
    body = bodies("P" if j >= 8 else "T", *KEY)
    scores, ids = s.offer(bits, body, q, draw)
    a = sign(scores)
    return body, q, bits, draw, a, ids, (target[ids] == a[ids]).tolist()


def settle(s: Learner, j: int, reject: bool = False) -> tuple:
    body, q, bits, draw, a, ids, correct = offer(s, j)
    if reject and j >= 8:
        correct = [not x for x in correct]
    out = s.feedback(correct)
    return receipt(body, q, bits, draw, a, ids, correct), out


def rebuilt(record: dict) -> bytes:
    buf = json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
    return MAGIC+sha256(buf).digest()+buf


class CheckpointTests(unittest.TestCase):
    def test_closed_window_restart_includes_monitor_only_and_no_buy(self) -> None:
        s = learner()
        rows = []
        old = s.parent.w.copy()
        for j in range(12):
            buf = dump(s, ROOT, rows)
            other, history = load(buf, s.parent, ROOT)
            self.assertEqual(history, rows)
            self.assertEqual(other.j, j)
            self.assertEqual((s.tracker.finished, other.tracker.finished), (int(j >= 8),)*2)
            self.assertEqual(other.tracker.busy is None, j == 0 or j >= 8)
            np.testing.assert_array_equal(s.tracker.fast, other.tracker.fast)
            np.testing.assert_array_equal(s.tracker.mass, other.tracker.mass)
            if j:
                np.testing.assert_array_equal(s.trial.corr, other.trial.corr)
                np.testing.assert_array_equal(s.trial.evidence, other.trial.evidence)
            item, result = settle(s, j)
            self.assertEqual((item, result), settle(other, j))
            rows.append(item)
        self.assertNotEqual(rows[0]["requested"], rows[0]["lottery"])
        self.assertTrue(any(not x["requested"] for x in rows))
        self.assertEqual(result["decision"]["monitor"], 8)
        self.assertTrue(result["decision"]["code"])
        self.assertEqual(s.paid, sum(len(x["correct"]) for x in rows))
        after, restored = load(dump(s, ROOT, rows), s.parent, ROOT)
        self.assertEqual(restored, rows)
        np.testing.assert_array_equal(s.w, after.w)
        np.testing.assert_array_equal(s.parent.w, old)
        self.assertFalse(np.shares_memory(after.w, s.w))
        frame = SimpleNamespace(bits=np.random.default_rng(1645).choice([-1, 1], (32, 5, 4)))
        for family, q in zip("TPH", Q[4:7]):
            word = pair_text(family, 0, 1)
            np.testing.assert_array_equal(after.answer(frame, word, q), s.parent.answer(frame, word, q))
        for family, q in zip("TPHU", Q[6:10]):
            self.assertEqual(after.read(KEY, q), result["decision"]["code"])
            np.testing.assert_array_equal(after.answer(frame, bodies(family, *KEY), q),
                                          s.answer(frame, bodies(family, *KEY), q))

    def test_full_window_bits_but_only_paid_verdicts_and_no_aliases(self) -> None:
        s = learner()
        body, q, bits, lottery, a, ids, paid = offer(s, 0)
        row = receipt(body, q, bits, lottery, a, ids, paid)
        self.assertEqual(len(base64.b64decode(row["bits"])), 80)
        self.assertEqual(len(base64.b64decode(row["actions"])), 4)
        self.assertEqual(len(row["correct"]), len(row["requested"]))
        s.feedback(paid)
        raw = dump(s, ROOT, [row])
        bits[:] = 1
        lottery[:] = 0
        ids[:] = 5
        paid.clear()
        a[:] = 0
        self.assertEqual(load(raw, s.parent, ROOT)[1], [row])
        row["answers"] = [True]*32
        with self.assertRaises(ValueError):
            dump(s, ROOT, [row])

    def test_rejection_keeps_old_matrix_and_tracker_updates(self) -> None:
        s = learner()
        rows = [settle(s, j, reject=True)[0] for j in range(12)]
        other, _ = load(dump(s, ROOT, rows), s.parent, ROOT)
        self.assertEqual(other.ledger[KEY]["reasons"], ["monitor"])
        self.assertEqual(other.index, {})
        self.assertEqual(other.tracker.finished, 1)
        self.assertGreater(other.paid, 8)
        np.testing.assert_array_equal(other.w, s.parent.w)
        np.testing.assert_array_equal(other.tracker.mass, s.tracker.mass)
        self.assertGreater(other.tracker.mass.sum(), 1.)

    def test_unsettled_and_mutated_posterior_rejected(self) -> None:
        for j in (0, 4, 8):
            s = learner()
            rows = [settle(s, k)[0] for k in range(j)]
            offer(s, j)
            with self.assertRaises(ValueError):
                dump(s, ROOT, rows)
        for name in ("corr", "prior", "evidence", "p", "pos", "neg"):
            s = learner()
            row, _ = settle(s, 0)
            getattr(s.trial, name)[0] += 1
            with self.assertRaises(ValueError):
                dump(s, ROOT, [row])
        s = learner()
        rows = [settle(s, j)[0] for j in range(10)]
        s.tracker.mass[0] += 1.
        with self.assertRaises(ValueError):
            dump(s, ROOT, rows)

    def test_corruption_mismatched_parent_and_recomputed_checksums(self) -> None:
        s = learner()
        rows = [settle(s, j)[0] for j in range(12)]
        blob = dump(s, ROOT, rows)
        with self.assertRaises(ValueError):
            load(blob, s.parent, "4"*64)
        fake = deepcopy(s.parent)
        fake.counts[0, 0] += 1
        with self.assertRaises(ValueError):
            load(blob, fake, ROOT)
        for invalid in (blob[:-1], blob+b"data", blob[1:], b"", None):
            with self.assertRaises(ValueError):
                load(invalid, s.parent, ROOT)
        data = json.loads(blob[len(MAGIC)+32:])
        for path, val in [(("state", "paid"), 3), (("state", "evidence"), "invalid"),
                          (("steps", 0, 2), [29, 31]), (("steps", 0, 3), "not encoded"),
                          (("steps", 0, 4), "AAAAAA=="), (("steps", 0, 5), [0, 1]),
                          (("steps", 1, 5), [False, False]), (("unpaid",), [])]:
            with self.subTest(path=path):
                altered = deepcopy(data)
                here = altered
                for k in path[:-1]:
                    here = here[k]
                here[path[-1]] = val
                with self.assertRaises(ValueError):
                    load(rebuilt(altered), s.parent, ROOT)

    def test_atomic_new_file_only(self) -> None:
        raw = dump(learner(), ROOT, [])
        with TemporaryDirectory() as d:
            path = Path(d)/"course.e12"
            write(path, raw)
            with self.assertRaises(ValueError):
                write(path, raw)
            with self.assertRaises(ValueError):
                write(path.with_suffix(".e11"), raw)
            with patch("mqr.studies.tide_checkpoint.os.link", side_effect=OSError("busy")):
                with self.assertRaises(OSError):
                    write(Path(d)/"second.e12", raw)
            self.assertEqual(list(Path(d).iterdir()), [path])
            self.assertEqual(path.read_bytes(), raw)


if __name__ == "__main__":
    unittest.main()
