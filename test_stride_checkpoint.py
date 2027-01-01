"""Offline continuation and receipt validation for E11, using synthetic predecessors."""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from mqr.studies.stride_checkpoint import MAGIC, dump, load, receipt, write
from mqr.studies.stride_language import bodies
from test_stride_student import Q, code, make_student, observation

ROOT_ID = "a"*64


def step(student, index: int, k: int = 0) -> tuple:
    """Two overlapping exercises, a stored route and an expansion proposal."""
    offset = 4+2*k
    pair = (0, k+1)
    target = code(0, 4) if k == 0 else -code(0, 12)
    bits, lottery, y = observation(11060+offset, index, target)
    if k == 2 and index >= 8:
        y = -y
    q = Q[offset+int(index >= 8)]
    text = bodies("P" if index >= 8 else "T", *pair)
    a, ids = student.offer(bits, text, q, lottery)
    paid = (y[ids] == a[ids]).tolist()
    info = student.feedback(paid)
    return receipt(text, q, bits, lottery, a, ids, paid), a.tolist(), info


def repack(data: dict) -> bytes:
    buf = json.dumps(data, separators=(",", ":"), sort_keys=True).encode()
    return MAGIC+sha256(buf).digest()+buf


class SettledWindows(unittest.TestCase):
    def test_interrupted_interleaving_repeats_actions_updates_and_rejection(self) -> None:
        for mode in ("qwen", "factor"):
            with self.subTest(mode=mode):
                student = make_student(mode)
                history = []
                for j in range(10):
                    for k in range(2):
                        history.append(step(student, j, k)[0])
                self.assertTrue(any(not r["correct"] for r in history))
                payload = dump(student, ROOT_ID, history)
                twin, rows = load(payload, student.parent, ROOT_ID)
                self.assertEqual(rows, history)
                self.assertEqual(payload, dump(twin, ROOT_ID, rows))
                for j in range(10, 12):
                    for k in range(2):
                        result = step(student, j, k)
                        replay = step(twin, j, k)
                        self.assertEqual(result, replay)
                        history.append(result[0])
                        rows.append(replay[0])
                self.assertEqual(student.codes, [code(0, 4), -code(0, 12)])
                self.assertIn(3, twin.stored)
                before = twin.w.copy()
                for j in range(12):
                    rows.append(step(twin, j, 2)[0])
                self.assertEqual(twin.ledger[(0, 3)]["action"], "freeze")
                loaded, verified = load(dump(twin, ROOT_ID, rows), twin.parent, ROOT_ID)
                self.assertEqual(loaded.paid, sum(len(r["correct"]) for r in verified))
                self.assertEqual(loaded.ledger, twin.ledger)
                self.assertEqual(twin.bindings, loaded.bindings)
                np.testing.assert_array_equal(before, loaded.w)
                np.testing.assert_array_equal(twin.counts, loaded.counts)
                self.assertLessEqual(loaded.check(), 1e-8)
                self.assertFalse(np.shares_memory(loaded.w, twin.w))

    def test_unpurchased_observations_and_actions_never_enter_storage(self) -> None:
        student = make_student()
        bits, draw, y = observation(11064, 0, code(0, 4))
        body = bodies("T", 0, 1)
        a, ids = student.offer(bits, body, Q[4], draw)
        correct = (y[ids] == a[ids]).tolist()
        student.feedback(correct)
        row = receipt(body, Q[4], bits, draw, a, ids, correct)
        unpaid = ~np.isin(np.arange(32), ids)
        bits[unpaid] *= -1
        a[unpaid] *= -1
        self.assertEqual(row, receipt(body, Q[4], bits, draw, a, ids, correct))
        bits[ids] *= -1
        a[ids] *= -1
        correct.clear()
        matching = dump(student, ROOT_ID, [row])
        rows = [row]+[step(student, j)[0] for j in range(1, 8)]
        self.assertEqual(rows[-1]["correct"], [])
        self.assertEqual((rows[-1]["bits"], rows[-1]["actions"]), ([], []))
        settled, recovered = load(dump(student, ROOT_ID, rows), student.parent, ROOT_ID)
        self.assertEqual(settled.attempts[(0, 1)].j, 8)
        self.assertTrue(settled.attempts[(0, 1)].stop)
        self.assertEqual(rows, recovered)
        self.assertEqual(load(matching, student.parent, ROOT_ID)[1], [row])

    def test_pending_including_empty_purchase_and_changed_state_are_rejected(self) -> None:
        for stop in (0, 6):
            s = make_student()
            rows = [step(s, j)[0] for j in range(stop)]
            good = dump(s, ROOT_ID, rows)
            bits, lottery, _ = observation(11064, stop, code(0, 4))
            _, req = s.offer(bits, bodies("T", 0, 1), Q[4], lottery)
            self.assertEqual(len(req), 2 if not stop else 0)
            with self.assertRaises(ValueError):
                dump(s, ROOT_ID, rows)
            after, _ = load(good, s.parent, ROOT_ID)
            self.assertIsNone(after.pending)
        s = make_student()
        rows = [step(s, j)[0] for j in range(6)]
        s.attempts[(0, 1)].log_prior[0] += 1.
        with self.assertRaises(ValueError):
            dump(s, ROOT_ID, rows)
        s = make_student()
        rows = [step(s, j)[0] for j in range(12)]
        with self.assertRaises(ValueError):
            dump(s, ROOT_ID, rows[:-1])
        s.ledger[(0, 1)]["step"] += 1.
        with self.assertRaises(ValueError):
            dump(s, ROOT_ID, rows)

    def test_wrong_parent_version_corrupt_payload_and_extra_fields(self) -> None:
        s = make_student()
        rows = [step(s, j)[0] for j in range(7)]
        blob = dump(s, ROOT_ID, rows)
        other = deepcopy(s.parent)
        other.source.seed += 1
        with self.assertRaises(ValueError):
            load(blob, other, ROOT_ID)
        with self.assertRaises(ValueError):
            load(blob, s.parent, "b"*64)
        with self.assertRaises(ValueError):
            dump(s, "not a hash", rows)
        for bad in (blob[:-1], b"v2"+blob, blob+b"\x00", b"", None):
            with self.assertRaises(ValueError):
                load(bad, s.parent, ROOT_ID)
        data = json.loads(blob[len(MAGIC)+32:])
        for path, change in [
            (("unused",), "forbidden"),
            (("state", "paid"), 900),
            (("steps", 0, 4, 0), -1),
            (("steps", 0, 2), [3, 3]),
            (("steps", 2, 1), [0, 1]),
            (("steps", 0, 5, 0), 1),
            (("steps", 0, 0), -1),
            (("steps", 0, 3, 0, 1, 0), 0),
            (("steps", 6, 3), data["steps"][0][3]),
            (("prompts", 0, 1), "not valid base64"),
        ]:
            with self.subTest(path=path):
                forged = deepcopy(data)
                p = forged
                for name in path[:-1]:
                    p = p[name]
                p[path[-1]] = change
                with self.assertRaises(ValueError):
                    load(repack(forged), s.parent, ROOT_ID)
        rows[0]["target"] = [1]*32
        with self.assertRaises(ValueError):
            dump(s, ROOT_ID, rows)

    def test_new_only_atomic_file_and_failed_install_cleans_up(self) -> None:
        s = make_student()
        blob = dump(s, ROOT_ID, [])
        with TemporaryDirectory() as d:
            path = Path(d)/"saved.e11"
            write(path, blob)
            self.assertEqual(path.read_bytes(), blob)
            with self.assertRaises(ValueError):
                write(path, blob)
            with self.assertRaises(ValueError):
                write(path.with_suffix(".e10"), blob)
            link = Path(d)/"missing.e11"
            link.symlink_to(Path(d)/"unused")
            with self.assertRaises(ValueError):
                write(link, blob)
            with patch("mqr.studies.stride_checkpoint.os.link", side_effect=OSError("busy")):
                with self.assertRaises(OSError):
                    write(Path(d)/"failed.e11", blob)
            self.assertEqual(set(Path(d).iterdir()), {path, link})
            self.assertEqual(path.read_bytes(), blob)


if __name__ == "__main__":
    unittest.main()
