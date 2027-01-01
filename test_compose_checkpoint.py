"""Offline E7 checkpoint audits, including reproducible paid requests after a restart."""
from __future__ import annotations

import base64
import hashlib
import itertools
import json
import unittest

import numpy as np

from mqr.studies.compose_checkpoint import dump, load
from mqr.studies.compose_portable import Portable
from mqr.studies.compose_student import Student
from mqr.studies.relay_student import Query, design

VERSION = "synthetic-encoder-v1"
BITS = np.array(list(itertools.product((-1., 1.), repeat=4)))
A, B, C, D = BITS.T
STATE = BITS.reshape(16, 2, 2)
STATES = {k: STATE for k in (0, 2, 4, 6, 8)}
QUESTIONS = [Query(row, 0., 1.) for row in np.eye(12)]


def teach(s: Student, query: Query, truth: np.ndarray) -> tuple[list, dict]:
    """Four consecutive paid windows, with requests recorded before each label."""
    s.begin()
    trace = []
    for _ in range(4):
        action = s.predict(STATES, query)
        mask = s.request(STATES)
        trace.append((action.tolist(), mask.tolist()))
        s.observe(STATES, query, np.where(mask, truth, 0).astype(int), action)
    return trace, s.publish()


def exercise(policy: str = "active", **kw) -> Student:
    student = Student(2, policy=policy, seed=717, **kw)
    for q, y in zip(QUESTIONS, (A, B, A*B, C)):
        teach(student, q, y)
    return student


def with_revision(blob: bytes, mutate) -> bytes:
    """Keep the digest valid to exercise semantic checks separately from bit rot."""
    line, data = blob.split(b"\n", 1)
    meta = json.loads(data[32:])
    mutate(meta)
    body = json.dumps(meta).encode()
    return line+b"\n"+hashlib.sha256(body).digest()+body


def overwrite(array: dict, value: float) -> None:
    replacement = np.full(array["shape"], value, dtype=array["_dtype"])
    array["data"] = base64.b64encode(replacement.tobytes()).decode("ascii")


class CheckpointTests(unittest.TestCase):
    def test_only_evidenced_dense_heads_become_inputs_to_future_tables(self) -> None:
        old = Student(2, policy="full")
        self.assertEqual(teach(old, QUESTIONS[0], A*C)[1]["operation"], "dense")
        self.assertEqual(load(dump(old, VERSION), VERSION).atoms, [])

        s = Portable(2, policy="full")
        for i, truth in enumerate((A*C, B*D)):
            decision = teach(s, QUESTIONS[i], truth)[1]
            self.assertEqual((decision["dense_pre_hits"], decision["dense_pre_trials"]), (48, 48))
        blob = dump(s, VERSION)
        r = load(blob, VERSION)
        self.assertIs(type(r), Student)
        self.assertEqual(r.atoms, [0, 1])
        self.assertEqual(teach(s, QUESTIONS[2], A*B*C*D), teach(r, QUESTIONS[2], A*B*C*D))
        self.assertEqual(r.rules[-1].program, (0, 1, 9))
        self.assertEqual(dump(s, VERSION), dump(r, VERSION))
        for correction in ({"dense_pre_hits": 40}, {"dense_pre_hits": 49},
                           {"dense_pre_hits": 48.0}, {"dense_pre_trials": 47},
                           {"portable_dense": 1}, {"portable_dense": False}):
            with self.subTest(correction=correction), self.assertRaises(ValueError):
                load(with_revision(blob, lambda m: m["operations"][0].update(correction)), VERSION)
        with self.assertRaises(ValueError):
            load(with_revision(dump(r, VERSION), lambda m: m["operations"][2].update(
                portable_dense=True, dense_pre_hits=48, dense_pre_trials=48)), VERSION)

    def test_dense_thresholds_and_six_atom_limit(self) -> None:
        for counts, hits in (((16, 15), 15), ((16, 16), 16), ((16, 16, 4), 17)):
            s = Student(2, programs=False)
            teach(s, QUESTIONS[0], A)
            s.begin()
            for i, count in enumerate(counts):
                y = A*C
                if i == 1 and len(counts) == 3:
                    y[[0, 2, 8]] *= -1  # Three errors in 20 paid trials give exactly 85%.
                y[count:] = 0
                s.observe(STATES, QUESTIONS[1], y, s.predict(STATES, QUESTIONS[1]))
            self.assertEqual(s.work["hits"][1], hits)
            trials = s.work["tried"]
            op = s.publish()
            self.assertEqual(op["operation"], "dense")
            op.update(portable_dense=True, dense_pre_hits=hits, dense_pre_trials=trials)
            s.atoms.append(1)
            if trials < 16:
                with self.assertRaises(ValueError):
                    dump(s, VERSION)
            else:
                self.assertEqual(load(dump(s, VERSION), VERSION).atoms, [0, 1])

        s = Student(3, programs=False, policy="full")
        basis = (A, B, C, D, A*B, C*D)
        states = {k: np.stack(basis, axis=1).reshape(16, 2, 3) for k in s.search.gates}
        for q, y in zip(QUESTIONS, (*basis, A*D)):
            s.begin()
            for _ in range(4):
                s.observe(states, q, y, s.predict(states, q))
            s.publish()
        self.assertEqual(s.atoms, list(range(6)))
        self.assertEqual(s.operations[-1]["operation"], "dense")
        dump(s, VERSION)
        s.operations[-1].update(portable_dense=True, dense_pre_hits=48, dense_pre_trials=48)
        s.atoms.append(6)
        with self.assertRaises(ValueError):
            dump(s, VERSION)

    def test_cold_and_resumed_gate(self) -> None:
        s = Student(2, slots=11, seed=445)
        raw = dump(s, VERSION)
        restored = load(raw, VERSION)
        self.assertEqual(dump(restored, VERSION), raw)
        self.assertEqual(restored.search.seen, 0)
        self.assertEqual(restored.search.gates, tuple(restored.search.probes))
        self.assertEqual(s.limit, restored.limit)
        self.assertEqual(teach(s, QUESTIONS[0], A), teach(restored, QUESTIONS[0], A))
        self.assertEqual(restored.search.seen, 64)
        self.assertEqual(restored.search.probes, {})
        self.assertEqual(dump(restored, VERSION), dump(s, VERSION))

    def test_boundary_restores_full_behavior_and_follow_reassignment(self) -> None:
        for policy in ("active", "random", "reuse", "cheap", "matched", "full"):
            with self.subTest(policy=policy):
                s = exercise(policy)
                self.assertTrue(s.verified)
                self.assertEqual(s.atoms, [0, 1, 3])
                # A paid auxiliary alias changes, while a protected primary resists.
                s.confirm(STATE, QUESTIONS[7], A)
                s.confirm(STATE, QUESTIONS[7], B)
                s.confirm(STATE, QUESTIONS[0], B)
                self.assertEqual([r["action"] for r in s.log], ["rebound", "protected"])
                s.confirm(STATE[:7], QUESTIONS[7], A[:7])
                s.confirm(STATE[:3], QUESTIONS[8], B[:3])
                self.assertEqual(len(s.pending), 2)
                payload = dump(s, VERSION)
                r = load(payload, VERSION)
                self.assertFalse(np.shares_memory(r.w, s.w))
                self.assertEqual(r.rng.bit_generator.state, s.rng.bit_generator.state)
                self.assertEqual(r.operations, s.operations)
                self.assertEqual(r.verified, s.verified)
                self.assertEqual(r.rules, s.rules)
                self.assertEqual(r.log, s.log)
                self.assertEqual(r.cost(), s.cost())
                self.assertEqual(r.search.selected, s.search.selected)
                self.assertEqual(r.search.risk, s.search.risk)
                self.assertEqual(r.check(), s.check())
                for q in QUESTIONS:
                    self.assertEqual(r.retrieve(q), s.retrieve(q))
                    np.testing.assert_array_equal(r.score(design(STATE), q), s.score(design(STATE), q))
                self.assertEqual(payload, dump(r, VERSION))
                # Buy the remaining confirmations. Then apply the verified truth table
                # to a previously unseen input pair under the restored random stream.
                for current in (s, r):
                    current.confirm(STATE[7:], QUESTIONS[7], A[7:])
                    current.confirm(STATE[3:], QUESTIONS[8], B[3:])
                    self.assertEqual(current.pending, {})
                    self.assertEqual(current.retrieve(QUESTIONS[7]), (0, True))
                    self.assertEqual(current.retrieve(QUESTIONS[8]), (1, True))
                self.assertEqual(teach(s, QUESTIONS[4], B*C), teach(r, QUESTIONS[4], B*C))
                self.assertEqual(teach(s, QUESTIONS[5], B*C), teach(r, QUESTIONS[5], B*C))
                self.assertEqual(s.operations[-1]["operation"], "reuse")
                self.assertEqual(s.follow_paid, 80)
                self.assertEqual(s.paid, sum(row["labels"] for row in s.operations))
                self.assertEqual(dump(r, VERSION), dump(s, VERSION))

    def test_open_lesson_always_refused(self) -> None:
        s = exercise()
        s.begin()
        with self.assertRaises(RuntimeError):
            dump(s, VERSION)
        pred = s.predict(STATES, QUESTIONS[6])
        mask = s.request(STATES)
        s.observe(STATES, QUESTIONS[6], B*C*mask, pred)
        with self.assertRaises(RuntimeError):
            dump(s, VERSION)

    def test_disabled_features_and_immutable_snapshot(self) -> None:
        s = exercise("full", programs=False, prior=False, protected=False, credit=False)
        payload = dump(s, VERSION)
        r = load(payload, VERSION)
        self.assertFalse(any((r.programs, r.prior, r.protected, r.credit)))
        self.assertEqual(r.cost(), s.cost())
        self.assertEqual(r.operations, s.operations)
        r.w[0, 0] += 5
        self.assertEqual(payload, dump(s, VERSION))

    def test_freeze_and_bounded_pending(self) -> None:
        s = Student(2, slots=1)
        teach(s, QUESTIONS[0], A)
        teach(s, QUESTIONS[1], B)
        self.assertEqual(s.operations[-1]["operation"], "freeze")
        for _ in range(5):
            s.confirm(STATE, QUESTIONS[9], B)
        self.assertEqual(s.follow_paid, 80)
        blob = dump(s, VERSION)
        r = load(blob, VERSION)
        self.assertEqual(r.follow_paid, 80)
        self.assertEqual(len(r.pending[QUESTIONS[9].cue.tobytes()][1]), 48)
        self.assertEqual(dump(r, VERSION), blob)

    def test_format_version_and_structural_corruption(self) -> None:
        s = exercise()
        s.confirm(STATE, QUESTIONS[7], A)
        s.confirm(STATE, QUESTIONS[7], B)
        s.confirm(STATE[:7], QUESTIONS[9], A[:7])
        blob = dump(s, VERSION)
        for bad in (b"", b"junk", blob[:-1], blob+b"!", blob[:77]+bytes([blob[77]^1])+blob[78:]):
            with self.assertRaises(ValueError):
                load(bad, VERSION)
        with self.assertRaises(ValueError):
            load(blob, VERSION+"-wrong")
        for case, change in {
            "work": lambda m: m.update(work={}),
            "config": lambda m: m["config"].update(programs=1),
            "rng": lambda m: m["rng"].update(bit_generator="wrong"),
            "ledger": lambda m: m["counters"].update(paid=0),
            "follow": lambda m: m["counters"].update(follow_paid=0),
            "paid_window": lambda m: m["operations"][0]["windows"][0].update(n=1),
            "gate": lambda m: m["gate"].update(selected=12),
            "empty_log": lambda m: m.update(operations=[]),
            "history": lambda m: m["log"][0].update(candidate=0),
            "program": lambda m: m["rules"][2][1].__setitem__(0, 6),
            "atoms": lambda m: m["atoms"].reverse(),
            "credits": lambda m: m.update(verified=[]),
            "evidence": lambda m: m["operations"][2].update(pretest=4),
            "invalid_dtype": lambda m: m["weights"].update(_dtype="O"),
            "shape": lambda m: m["weights"]["shape"].reverse(),
            "nan": lambda m: overwrite(m["weights"], np.nan),
            "behavior": lambda m: overwrite(m["weights"], 0.),
            "protection": lambda m: overwrite(m["witnesses"][0][-1], 100.),
            "binding": lambda m: m["binding"].__setitem__(0, 23),
            "key": lambda m: m["keys"].__setitem__(0, m["keys"][1]),
            "queue": lambda m: overwrite(m["pending"][0][2], 0),
            "duplicate": lambda m: m["pending"].append(m["pending"][0]),
        }.items():
            with self.subTest(case=case), self.assertRaises(ValueError):
                load(with_revision(blob, change), VERSION)


if __name__ == "__main__":
    unittest.main()
