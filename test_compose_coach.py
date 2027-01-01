"""Offline checks of the external teacher, committed votes and durable publication."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from mqr.studies.compose_alias import Teaching
from mqr.studies.compose_checkpoint import dump
from mqr.studies.compose_coach import Coach, observe_moves, persist, resume
from mqr.studies.compose_portable import Portable
from mqr.studies.compose_student import Student, separating_rows, sign
from mqr.studies.relay_student import Query
from test_compose_student import BITS, QUERIES, SAME, STATES, X, trained

VERSION = "synthetic-coach-v1"
# Each of the first two placements encodes two bits. The two other stones have
# zero vectors, so all five write gates return the same four-bit observation.
MOVES = np.array([p for p in range(100) if p not in (4, 95)])[:64].reshape(4, 16).T
EVENT = np.zeros((2, 100, 2))
EVENT[0, MOVES[:, 0]] = -BITS[:, :2]
EVENT[1, MOVES[:, 1]] = -BITS[:, 2:]


def feedback(coach: Coach, query: Query, truth: np.ndarray) -> tuple:
    margins, ids = coach.action(MOVES.tolist(), query, teach=True)
    bits = (sign(margins)[ids] == truth[ids]).tolist()
    return margins, ids, coach.feedback(bits)


def invalid_queries() -> list[Query]:
    cue = QUERIES[0].cue
    return [Query(cue*0., 0., 1.), Query(cue*2., 0., 1.), Query(cue*np.nan, 0., 1.),
            Query(cue[:, None], 0., 1.), Query(cue, np.inf, 1.), Query(cue, 0., 0.),
            Query(cue, 0., -1.), Query(cue, 0., np.nan), Query(np.eye(5)[0], 0., 1.),
            Query(cue.astype(np.float32), 0., 1.), Query(cue.astype(int), 0., 1.)]


class CoachTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/"current.e7"
        self.s = resume(dump(trained(), VERSION), VERSION)
        self.coach = Coach(self.s, EVENT.copy(), VERSION)

    def test_legal_replay_and_invalid_queries_or_events(self) -> None:
        gates = self.s.search.gates
        actual = observe_moves(EVENT, MOVES.tolist(), gates)
        for k in gates:
            np.testing.assert_array_equal(actual[k], STATES[k])
        score, ids = self.coach.action(MOVES[:3].tolist(), QUERIES[2])
        np.testing.assert_array_equal(sign(score), BITS[:3, 2])
        self.assertEqual(ids, [])
        self.assertIsNone(self.coach.pending)
        for moves in ([], MOVES[:1, :2], MOVES[:1, :3], MOVES.astype(float), np.tile(MOVES, (2, 1)),
                      [[1, 2, 3, 1]], [[-1, 2, 3, 5]], [[1, 2, 3, 100]],
                      [[4, 21, 31, 41]], [[1, 2, 3, 95]]):
            with self.assertRaises(ValueError):
                self.coach.action(moves, QUERIES[0])
        bad_event = EVENT.copy()
        bad_event[0, 1, 0] = np.nan
        for event in (bad_event, EVENT[:, :90], EVENT[:, :, :1]):
            with self.assertRaises(ValueError):
                Coach(self.s, event, VERSION)
        self.coach.begin()
        with self.assertRaises(ValueError):
            Coach(self.coach.trial, EVENT, VERSION)
        for q in invalid_queries():
            with self.assertRaises(ValueError):
                self.coach.action(MOVES.tolist(), q, teach=True)
            self.assertIsNone(self.coach.pending)
        self.assertEqual(self.coach.trial.paid, self.s.paid)

    def test_request_is_committed_and_settled_once_before_publication(self) -> None:
        c, q = self.coach, QUERIES[6]
        before = dump(c.student, VERSION)
        with self.assertRaises(RuntimeError):
            c.action(MOVES, q, teach=True)
        with self.assertRaises(RuntimeError):
            c.feedback([])
        c.begin()
        with self.assertRaises(RuntimeError):
            c.begin()
        with self.assertRaises(RuntimeError):
            c.action(MOVES[:15], q, teach=True)
        with self.assertRaises(RuntimeError):
            c.publish(self.path)
        source = Query(q.cue.copy(), q.bias, q.scale)
        margins, ids = c.action(MOVES, source, teach=True)
        self.assertEqual(ids, sorted(set(ids)))
        self.assertTrue(0 < len(ids) < 16)
        rewards = (sign(margins)[ids] == SAME[ids]).tolist()
        source.cue[:] = QUERIES[7].cue
        margins[:] = -999.
        with self.assertRaises(RuntimeError):
            c.publish(self.path)
        with self.assertRaises(RuntimeError):
            c.action(MOVES, q, teach=True)
        for invalid in (rewards[:-1], rewards+[False], tuple(rewards), list(map(int, rewards)),
                        [None]*len(ids), [np.bool_(True)]*len(ids)):
            with self.assertRaises(ValueError):
                c.feedback(invalid)
            self.assertEqual(c.trial.paid, self.s.paid)
            self.assertIsNotNone(c.pending)
        result = c.feedback(rewards)
        self.assertEqual(result["paid"], len(ids))
        self.assertEqual(result["total"], self.s.paid+len(ids))
        archived, _, paid = c.trial.work["bank"][0]
        np.testing.assert_array_equal(archived.cue, q.cue)
        np.testing.assert_array_equal(paid, SAME[ids])
        with self.assertRaises(RuntimeError):
            c.feedback(rewards)
        self.assertEqual(dump(c.student, VERSION), before)
        self.assertFalse(self.path.exists())
        frozen = c.publish(self.path)
        self.assertEqual(frozen["operation"], "freeze")
        self.assertEqual(frozen["labels"], len(ids))
        self.assertFalse(c.student.retrieve(q)[1])
        self.assertFalse(c.student.verified)
        self.assertIsNone(c.trial)
        self.assertEqual(self.path.read_bytes(), dump(c.student, VERSION))

    def test_publish_resume_and_consistent_next_action(self) -> None:
        c = self.coach
        initial, _ = c.action(MOVES, QUERIES[0])
        live, _ = c.action(MOVES, QUERIES[4])
        c.begin()
        n = sum(feedback(c, QUERIES[4], SAME)[2]["paid"] for _ in range(2))
        # The serving model stays unchanged while the improved shadow is visible only to teaching.
        np.testing.assert_array_equal(c.action(MOVES, QUERIES[4])[0], live)
        report = c.publish(self.path)
        self.assertEqual(report["operation"], "table")
        self.assertEqual(report["labels"], n)
        self.assertEqual(report["total"], self.s.paid+n)
        self.assertEqual(report["slots"], 5)
        self.assertEqual(report["checkpoint_bytes"], self.path.stat().st_size)
        np.testing.assert_allclose(c.action(MOVES, QUERIES[0])[0], initial, atol=1e-12)
        np.testing.assert_array_equal(sign(c.action(MOVES, QUERIES[4])[0]), SAME)
        self.assertGreaterEqual(c.student.check(), -1e-8)
        restarted = resume(self.path.read_bytes(), VERSION)
        self.assertIsInstance(restarted, Portable)
        with self.assertRaises(ValueError):
            resume(self.path.read_bytes(), VERSION+"-other")
        other = Coach(restarted, EVENT, VERSION)
        for coach in (c, other):
            coach.begin()
        target = BITS[:, 0]*BITS[:, 2]
        for _ in range(4):
            left = feedback(c, QUERIES[5], target)
            right = feedback(other, QUERIES[5], target)
            np.testing.assert_array_equal(left[0], right[0])
            self.assertEqual(left[1:], right[1:])
        self.assertEqual(c.publish(self.path), other.publish(self.path.with_name("other.e7")))
        self.assertEqual(dump(c.student, VERSION), dump(other.student, VERSION))

    def test_unsettled_gate_and_window_limit(self) -> None:
        c = Coach(Portable(2, seed=773), EVENT, VERSION)
        c.begin()
        for _ in range(3):
            self.assertEqual(feedback(c, QUERIES[0], BITS[:, 0])[2]["paid"], 16)
        with self.assertRaises(RuntimeError):
            c.publish(self.path)
        self.assertEqual((c.student.paid, c.trial.paid), (0, 48))
        for _ in range(5):
            feedback(c, QUERIES[0], BITS[:, 0])
        with self.assertRaises(RuntimeError):
            c.action(MOVES, QUERIES[0], teach=True)
        self.assertEqual(c.publish(self.path)["labels"], 128)

    def test_cold_lesson_locks_the_first_cue_width_and_dtype_before_charging(self) -> None:
        c = Coach(Portable(2, seed=775), EVENT, VERSION)
        c.begin()
        feedback(c, QUERIES[0], BITS[:, 0])
        self.assertEqual(c.trial.keys, [])
        for wrong in (np.eye(5)[0], QUERIES[1].cue.astype(np.float32), QUERIES[1].cue.astype(int)):
            with self.assertRaises(ValueError):
                c.action(MOVES, Query(wrong, 0., 1.), teach=True)
            self.assertIsNone(c.pending)
            self.assertEqual(c.trial.paid, 16)
        for _ in range(3):
            feedback(c, QUERIES[1], BITS[:, 0])
        self.assertEqual(c.publish(self.path)["labels"], 64)
        self.assertEqual(c.student.binding, [0, 0])

    def test_failed_validation_and_atomic_file_replace_preserve_live_model(self) -> None:
        c = self.coach
        persist(c.student, VERSION, self.path)
        original = self.path.read_bytes()
        c.begin()
        for _ in range(2):
            feedback(c, QUERIES[5], SAME)
        total = c.trial.paid
        with patch.object(Portable, "check", return_value=-.1):
            with self.assertRaises(ArithmeticError):
                c.publish(self.path)
        with patch("mqr.studies.compose_coach.os.replace", side_effect=OSError("disk busy")):
            with self.assertRaises(OSError):
                c.publish(self.path)
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(dump(c.student, VERSION), original)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
        self.assertEqual(c.trial.paid, total)
        self.assertEqual(c.publish(self.path)["operation"], "table")
        self.assertEqual(c.student.paid, total)
        self.assertNotEqual(self.path.read_bytes(), original)

    def test_refuse_overwriting_incompatible_or_unrelated_files(self) -> None:
        wrong = self.path.with_suffix(".txt")
        linked = self.path.with_name("linked.e7")
        self.path.write_bytes(b"unrelated data")
        linked.symlink_to(self.path)
        for path in (wrong, linked, self.path):
            with self.assertRaises(ValueError):
                persist(self.s, VERSION, path)
        self.assertFalse(wrong.exists())
        self.assertEqual(self.path.read_bytes(), b"unrelated data")
        self.path.write_bytes(dump(self.s, VERSION+"-old"))
        with self.assertRaises(ValueError):
            persist(self.s, VERSION, self.path)
        self.assertEqual(self.path.read_bytes(), dump(self.s, VERSION+"-old"))


class AliasTests(unittest.TestCase):
    def setUp(self) -> None:
        self.s = trained()
        self.alias = Teaching(self.s)

    def test_commitment_cannot_be_mutated_or_reused(self) -> None:
        t, q = self.alias, QUERIES[8]
        state = STATES[4].copy()
        original = self.s.w.copy()
        caller = Query(q.cue.copy(), q.bias, q.scale)
        item = t.propose(state, caller, 8)
        self.assertEqual(int(item.mask.sum()), 8)
        self.assertTrue(item.mask[separating_rows(item.votes)].all())
        np.testing.assert_array_equal(item.votes, BITS)
        np.testing.assert_array_equal(item.choice, sign(self.s.score(X, q)))
        for name in ("choice", "votes", "mask"):
            array = getattr(item, name)
            self.assertFalse(array.flags.writeable)
            self.assertFalse(np.shares_memory(array, getattr(t.pending, name)))
        self.assertFalse(np.shares_memory(item.query.cue, t.pending.query.cue))
        self.assertFalse(item.query.cue.flags.writeable)
        self.assertFalse(np.shares_memory(caller.cue, t.pending.query.cue))
        state[:] = 0.
        caller.cue[:] = QUERIES[9].cue
        truth = np.where(item.mask, BITS[:, 1], 0)
        report = t.settle(truth)
        self.assertEqual((report["status"], report["paid"], report["candidate"]), ("bound", 8, 1))
        self.assertEqual(report["correct"], int(np.sum(item.choice[item.mask] == truth[item.mask])))
        self.assertEqual(self.s.retrieve(q), (1, True))
        self.assertFalse(self.s.retrieve(QUERIES[9])[1])
        self.assertEqual(self.s.follow_paid, 8)
        np.testing.assert_array_equal(original, self.s.w)
        with self.assertRaises(ValueError):
            t.settle(truth)
        self.assertEqual(self.s.follow_paid, 8)

    def test_known_alias_ties_and_conflict_leave_routes_intact(self) -> None:
        s, t = self.s, self.alias
        routes = s.binding.copy()
        for target, outcome in ((BITS[:, 1], "confirmed"), (BITS[:, 3], "conflict"),
                                (SAME, "insufficient")):
            item = t.propose(STATES[4], QUERIES[1], 16, shuffle=True)
            self.assertTrue(item.mask.all())
            self.assertEqual(t.settle(target)["status"], outcome)
            self.assertEqual(s.binding, routes)
        self.assertEqual(s.follow_paid, 48)
        np.testing.assert_array_equal(sign(s.score(X, QUERIES[1])), BITS[:, 1])
        # Two different learned behaviors make identical predictions on this batch.
        same = np.repeat(STATES[4][:1], 16, axis=0)
        item = t.propose(same, QUERIES[5])
        self.assertEqual(t.settle(np.where(item.mask, -1, 0))["status"], "insufficient")
        self.assertFalse(s.retrieve(QUERIES[5])[1])

    def test_invalid_requests_and_unpurchased_labels_do_not_charge(self) -> None:
        s, t = self.s, self.alias
        rng_state = s.rng.bit_generator.state
        with self.assertRaises(ValueError):
            Teaching(Student(2)).propose(STATES[4], QUERIES[4])
        for q in invalid_queries():
            with self.assertRaises(ValueError):
                t.propose(STATES[4], q)
        for states, count in ((STATES[4][:15], 8), (STATES[4]*np.nan, 16),
                              (STATES[4], 7), (STATES[4], 17), (STATES[4], 8.0),
                              (STATES[4], np.float64(16.)), (STATES[4], "8")):
            with self.assertRaises(ValueError):
                t.propose(states, QUERIES[4], count)
        self.assertIsNone(t.pending)
        self.assertEqual(rng_state, s.rng.bit_generator.state)
        self.assertEqual(s.follow_paid, 0)
        s.begin()
        with self.assertRaises(ValueError):
            t.propose(STATES[4], QUERIES[4])
        s = trained()
        t = Teaching(s)
        item = t.propose(STATES[4], QUERIES[4])
        with self.assertRaises(ValueError):
            t.propose(STATES[4], QUERIES[5])
        y = np.where(item.mask, BITS[:, 2], 0)
        for invalid in (BITS[:, 2], np.zeros(16), y*2, y*np.nan, y[:-1], y[:, None]):
            with self.assertRaises(ValueError):
                t.settle(invalid)
            self.assertEqual(s.follow_paid, 0)
            self.assertIsNotNone(t.pending)
        self.assertEqual(t.settle(y)["paid"], 8)

    def test_failed_floor_removes_only_the_unapproved_alias(self) -> None:
        s, t = self.s, self.alias
        original = s.w.copy()
        keys, bindings = np.stack(s.keys), s.binding.copy()
        q = QUERIES[6]
        item = t.propose(STATES[4], q)
        target = np.where(item.mask, BITS[:, 2], 0)
        with patch.object(s, "check", return_value=-.25):
            with self.assertRaises(ArithmeticError):
                t.settle(target)
        self.assertEqual(s.follow_paid, 8)
        self.assertIsNone(t.pending)
        np.testing.assert_array_equal(np.stack(s.keys), keys)
        self.assertEqual(s.binding, bindings)
        np.testing.assert_array_equal(original, s.w)
        self.assertFalse(s.retrieve(q)[1])
        self.assertGreaterEqual(s.check(), -1e-8)

    def test_full_key_capacity_cannot_overwrite_published_names(self) -> None:
        s = self.s
        s.limit = len(s.rules)
        rng = np.random.default_rng(774)
        while len(s.keys) < 5*s.limit:
            v = rng.normal(size=len(s.keys[0]))
            s._bind(Query(v/np.linalg.norm(v), 0., 1.), 0)
        initial = s.binding.copy()
        self.alias.propose(STATES[4], QUERIES[8], 16)
        self.assertEqual(self.alias.settle(BITS[:, 2])["status"], "capacity")
        self.assertEqual(s.binding, initial)
        self.assertEqual(s.follow_paid, 16)
        self.assertFalse(s.retrieve(QUERIES[8])[1])


if __name__ == "__main__":
    unittest.main()
