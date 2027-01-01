"""Offline E13 recovery from action commitments and purchased labels only."""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from mqr.studies.compose_student import sign
from mqr.studies.harbor_checkpoint import MAGIC, dump, load, write
from mqr.studies.harbor_prompt import bodies
from mqr.studies.harbor_turn import Adaptive
from mqr.studies.relay_student import Query
from mqr.studies.tide_checkpoint import canonical, receipt
from test_tide_checkpoint import KEY, ROOT, learner


def student() -> Adaptive:
    """Enlarge the synthetic E12 readout with zeros. Its first two protected cues stay fixed."""
    p = learner()
    p.c, p.w = (np.pad(x, ((0, 0), (0, 513-x.shape[1]))) for x in (p.c, p.w))
    base = p.parent.parent.source.book.base
    base.keys = [np.pad(x, (0, 512-len(x))) for x in base.keys]
    return Adaptive(p)


def offer(s: Adaptive, j: int, reject: bool = False) -> tuple:
    rng = np.random.default_rng([15311, j])
    bits = rng.choice([-1, 1], (32, 5, 4))
    y = np.sign(bits[:, :3, 0].sum(1))
    monitor = int(j >= 8)
    if monitor and reject:
        y *= -1
    draw = np.array([19, 30])
    text = bodies(KEY)[monitor]
    q = Query(s.parent.c[monitor, 1:], 0., 1.)
    action, ids = s.offer(bits, text, q, draw)
    a = sign(action)
    return text, q, bits, draw, a, ids, (y[ids] == a[ids]).tolist()


def settle(s: Adaptive, j: int, reject: bool = False) -> dict:
    args = offer(s, j, reject)
    s.feedback(args[-1])
    return receipt(*args)


def rebuilt(data: dict) -> bytes:
    body = canonical(data)
    return MAGIC+sha256(body).digest()+body


class HarborCheckpointTests(unittest.TestCase):
    def test_restart_between_all_windows_and_coordinate_retry(self) -> None:
        s, rows = student(), []
        for j in range(12):
            clone, recovered = load(dump(s, ROOT, rows), s.parent, ROOT)
            self.assertEqual(recovered, rows)
            self.assertEqual(clone.paid, sum(len(x["correct"]) for x in rows))
            if j:
                self.assertEqual(clone.trial.window, j)
                for attr in ("audit", "p", "prior", "corr", "joint"):
                    np.testing.assert_array_equal(getattr(clone.trial, attr), getattr(s.trial, attr))
            rows.append(settle(s, j))
            self.assertEqual(rows[-1], settle(clone, j))
        self.assertTrue(any(not r["requested"] for r in rows))
        self.assertEqual(s.choices, {KEY:1})
        self.assertEqual(s.ledger[KEY]["failed"][0]["chart"], 0)
        restored, recovered = load(dump(s, ROOT, rows), s.parent, ROOT)
        self.assertEqual(restored.chart, 1)
        self.assertEqual(restored.ledger, s.ledger)
        self.assertEqual(restored.choices, s.choices)
        for a in ("q", "w", "expected", "c"):
            np.testing.assert_array_equal(getattr(s, a), getattr(restored, a))
            self.assertFalse(np.shares_memory(getattr(s, a), getattr(restored, a)))
        recovered[-1]["correct"].append(False)
        self.assertNotEqual(recovered, rows)

    def test_rejection_keeps_protected_rows_and_teaching_evidence(self) -> None:
        s = student()
        rows = [settle(s, j, True) for j in range(12)]
        restored, _ = load(dump(s, ROOT, rows), s.parent, ROOT)
        self.assertEqual(restored.ledger[KEY]["reasons"], ["monitor"])
        self.assertEqual(restored.chart, 0)
        self.assertFalse(restored.choices)
        np.testing.assert_array_equal(restored.c, s.parent.c)
        self.assertGreater(restored.context.mass[1].sum(), 1.)
        self.assertEqual(restored.paid, sum(len(x["requested"]) for x in rows))

    def test_unsettled_and_modified_state_cannot_be_dumped(self) -> None:
        for j in (0, 6, 9):
            s = student()
            rows = [settle(s, k) for k in range(j)]
            offer(s, j)
            with self.assertRaises(ValueError):
                dump(s, ROOT, rows)
        s = student()
        rows = [settle(s, k) for k in range(10)]
        for x in (s.trial.audit, s.trial.p, s.context.mass[0], s.q):
            old = x.flat[0]
            x.flat[0] += 1
            with self.assertRaises(ValueError):
                dump(s, ROOT, rows)
            x.flat[0] = old
        rows[-1]['reward'] = 1
        with self.assertRaises(ValueError):
            dump(s, ROOT, rows)

    def test_recomputed_checksums_cannot_hide_inconsistent_records(self) -> None:
        s = student()
        rows = [settle(s, j) for j in range(12)]
        blob = dump(s, ROOT, rows)
        for bad in (blob[1:], blob[:-1], blob+b'!'):
            with self.assertRaises(ValueError):
                load(bad, s.parent, ROOT)
        with self.assertRaises(ValueError):
            load(blob, s.parent, 'f'*64)
        fake = deepcopy(s.parent)
        fake.preferred[0] = 16
        with self.assertRaises(ValueError):
            load(blob, fake, ROOT)
        for change in ('chart', 'charges', 'ids', 'actions', 'solver', 'failure', 'extra_verdict'):
            data = json.loads(blob[len(MAGIC)+32:])
            state, step = data['state'], data['steps'][0]
            if change == 'chart':
                state['choices'][0][1] = 0
            elif change == 'charges':
                state['paid'] += 1
            elif change == 'ids':
                step[2] = [30,31] if step[2] != [30,31] else [2,3]
            elif change == 'actions':
                step[4] = 'AAAAAA==' if step[4] != 'AAAAAA==' else '/////w=='
            elif change == 'solver':
                state['solver'] = 'a'*64
            elif change == 'failure':
                state['ledger'][0][1]['failed'].clear()
            else:
                step[5].append(False)
            with self.subTest(change=change), self.assertRaises(ValueError):
                load(rebuilt(data), s.parent, ROOT)

    def test_new_path_only(self) -> None:
        s = student()
        blob = dump(s, ROOT, [])
        with TemporaryDirectory() as folder:
            path = Path(folder)/'first.e13'
            write(path, blob)
            alias = path.with_name('link.e13')
            alias.symlink_to(path)
            for bad in (path, alias, path.with_suffix('.e12')):
                with self.assertRaises(ValueError):
                    write(bad, blob)
            self.assertEqual(path.read_bytes(), blob)


if __name__ == '__main__':
    unittest.main()
