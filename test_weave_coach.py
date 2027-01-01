"""Offline E9 live-teacher tests with a synthetic four-skill E8 student."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.weave_coach import Live
from mqr.studies.compose_student import sign
from mqr.studies.factor_checkpoint import dump as pack_book
from mqr.studies.factor_student import Book
from mqr.studies.relay_student import Query
from mqr.studies.weave_checkpoint import dump, load
from mqr.studies.weave_coach import Coach, resume
from mqr.studies.weave_student import Memory
from test_compose_coach import EVENT, MOVES, invalid_queries
from test_compose_student import BITS, QUERIES, SAME, trained

VERSION = "e9-external-fixture"


def settle(c: Coach, q: Query, y: np.ndarray, histories: np.ndarray = MOVES) -> dict:
    scores, ids = c.action(histories.tolist(), q, teach=True)
    return c.feedback((sign(scores[ids]) == y[ids]).tolist(), commitment=c.commitment)


def teach(c: Coach, first: int = 4, y: np.ndarray = SAME, fail: bool = False) -> list:
    c.begin()
    return [settle(c, QUERIES[first+int(j == 5)], -y if fail and j == 5 else y)
            for j in range(6)]


class WeaveCoachTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/"student.e9"
        self.book = Book(trained(), capacity=2)
        self.memory = Memory(self.book, "watch", seed=9801, capacity=2)
        self.coach = Coach(self.memory, EVENT, VERSION)

    def test_import_policy_new_and_resume_restore_seed_and_accounting(self) -> None:
        raw = pack_book(self.book, VERSION)
        fresh = resume(raw, VERSION, base=True)
        self.assertEqual((fresh.mode, fresh.capacity, fresh.seed), ("watch", 32, 9801))
        for mode in ("active", "moment"):
            other = resume(raw, VERSION, base=True, mode=mode, seed=700)
            self.assertEqual((other.mode, other.seed), (mode, 700))
        for opts in (dict(mode="fixed"), dict(seed=True), dict(seed=-1)):
            with self.assertRaises(ValueError):
                resume(raw, VERSION, base=True, **opts)
        with self.assertRaises(ValueError):
            resume(raw, VERSION)
        with self.assertRaises(ValueError):
            resume(raw, "wrong", base=True)
        c = self.coach
        old = [c.action(MOVES, q)[0] for q in QUERIES[:4]]
        initial = c.action(MOVES, QUERIES[4])[0]
        rows = teach(c)
        self.assertEqual([r["paid"] for r in rows], [4, 4, 4, 4, 8, 8])
        self.assertEqual(c.memory.paid, 0)
        np.testing.assert_array_equal(c.action(MOVES, QUERIES[4])[0], initial)
        self.assertFalse(self.path.exists())
        report = c.publish(self.path)
        self.assertEqual(report["operation"], "add")
        self.assertEqual(report["labels"], 32)
        self.assertEqual(report["validation_hits"], 8)
        self.assertEqual(report["total"], self.book.base.paid+self.book.base.follow_paid+32)
        self.assertEqual(report["checkpoint_bytes"], self.path.stat().st_size)
        self.assertEqual(self.memory.paid, 0)
        self.assertEqual(pack_book(c.memory.book, VERSION), raw)
        payload = self.path.read_bytes()
        for opts in (dict(mode="active"), dict(seed=41), dict(seed=True)):
            with self.assertRaises(ValueError):
                resume(payload, VERSION, **opts)
        restarted = Coach(resume(payload, VERSION), EVENT, VERSION)
        for q, expected in zip(QUERIES, old):
            np.testing.assert_array_equal(restarted.action(MOVES, q)[0], expected)
        for q in QUERIES[4:6]:
            np.testing.assert_array_equal(sign(restarted.action(MOVES, q)[0]), SAME)
        truth = BITS[:, 1]*BITS[:, 3]
        self.assertEqual(teach(c, 6, truth), teach(restarted, 6, truth))
        self.assertEqual(c.publish(self.path), restarted.publish(self.path.with_name("next.e9")))
        self.assertEqual(dump(c.memory, VERSION), dump(restarted.memory, VERSION))
        for q in QUERIES[4:6]:
            np.testing.assert_array_equal(sign(c.action(MOVES, q)[0]), SAME)
        with self.assertRaises(RuntimeError):
            c.begin()

    def test_capacity_and_protected_wording_rejected_before_payment(self) -> None:
        c = self.coach
        teach(c)
        c.publish(self.path)
        saved = self.path.read_bytes()
        for cap in (-1, 0, 1, 7, 129, 2., True):
            with self.assertRaises(ValueError):
                Coach(c.memory, EVENT, VERSION, capacity=cap)
        extended = Coach(c.memory, EVENT, VERSION, capacity=6)
        status = extended.status()
        self.assertEqual((status["capacity_before"], status["capacity"]), (2, 6))
        self.assertEqual((status["rank_left"], status["available"]), (11, 5))
        extended.begin()
        for q in QUERIES[:6]:
            with self.assertRaises(ValueError):
                extended.action(MOVES, q, teach=True)
        self.assertFalse(extended.status()["pending"])
        self.assertEqual(extended.status()["trial_paid"], 0)
        for j in range(6):
            settle(extended, QUERIES[6+int(j == 5)], SAME)
        larger = self.path.with_name("expanded.e9")
        extended.publish(larger)
        self.assertEqual(load(larger.read_bytes(), VERSION).capacity, 6)
        self.assertEqual(self.path.read_bytes(), saved)
        self.assertEqual(c.memory.capacity, 2)

    def test_request_once_feedback_types_retry_and_prompt_schedule(self) -> None:
        c = self.coach
        q, p = QUERIES[4:6]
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
        request = Query(q.cue.copy(), q.bias, q.scale)
        scores, ids = c.action(MOVES, request, teach=True)
        key = c.commitment
        self.assertTrue(key)
        self.assertEqual(ids, sorted(set(ids)))
        good = (sign(scores[ids]) == SAME[ids]).tolist()
        scores[:] = -100.
        request.cue[:] = p.cue
        with self.assertRaises(RuntimeError):
            c.action(MOVES, q, teach=True)
        for bad in ([1]*4, [np.bool_(True)]*4, tuple(good), good[:-1], good+[False]):
            with self.assertRaises(ValueError):
                c.feedback(bad)
            self.assertEqual(c.commitment, key)
            self.assertEqual(c.status()["trial_paid"], 0)
        c.feedback(good, commitment=key)
        with self.assertRaises(RuntimeError):
            c.feedback(good)
        for changed in (p, Query(q.cue, .1, 1.), Query(q.cue, q.bias, 2.)):
            with self.assertRaises(ValueError):
                c.action(MOVES, changed, teach=True)
        scores, ids = c.action(MOVES, q, teach=True)
        with self.assertRaises(ValueError):
            c.feedback(good, commitment=key)
        self.assertEqual(c.status()["trial_paid"], 4)
        c.feedback((sign(scores[ids]) == SAME[ids]).tolist())
        for _ in range(3):
            settle(c, q, SAME)
        with self.assertRaises(ValueError):
            c.action(MOVES, q, teach=True)
        self.assertEqual(c.status()["trial_paid"], 24)
        self.assertTrue(settle(c, p, SAME)["ready"])
        with self.assertRaises(RuntimeError):
            c.action(MOVES, p, teach=True)
        self.assertEqual(c.publish(self.path)["operation"], "add")
        with self.assertRaises(RuntimeError):
            c.publish(self.path)

    def test_empty_action_receipt_and_insufficient_evidence_still_billed_once(self) -> None:
        c = self.coach
        c.begin()
        repeated = np.repeat(MOVES[:1], 16, axis=0)
        y = np.ones(16, dtype=int)
        self.assertEqual(settle(c, QUERIES[4], y, repeated)["paid"], 1)
        for _ in range(3):
            _, ids = c.action(repeated, QUERIES[4], teach=True)
            self.assertEqual(ids, [])
            with self.assertRaises(ValueError):
                c.feedback([True])
            self.assertEqual(c.feedback([])["paid"], 0)
        settle(c, QUERIES[4], y, repeated)
        settle(c, QUERIES[5], -y, repeated)
        info = c.publish(self.path)
        self.assertEqual((info["operation"], info["validation_hits"]), ("freeze", 0))
        self.assertEqual((info["primary"], info["pairs"]), (17, 0))
        restored = load(self.path.read_bytes(), VERSION)
        self.assertEqual(restored.paid, 17)
        self.assertGreater(restored.same.sum(), 0)
        np.testing.assert_array_equal(restored.w, self.memory.w)

    def test_invalid_observations_queries_and_native_failure_do_not_advance_rng(self) -> None:
        for bad in (EVENT*np.nan, EVENT[:, :-1], EVENT[:, :, :1], EVENT.astype(int)):
            with self.assertRaises(ValueError):
                Coach(self.memory, bad, VERSION)
        c = self.coach
        other = Coach(self.memory, EVENT, VERSION)
        for coach in (c, other):
            coach.begin()
            for _ in range(5):
                settle(coach, QUERIES[4], SAME)
        for q in invalid_queries():
            with self.assertRaises(ValueError):
                c.action(MOVES, q, teach=True)
        for histories in ([[1, 3, 1, 2]], [[4, 5, 7, 11]], MOVES[:3, :3]):
            with self.assertRaises(ValueError):
                c.action(histories, QUERIES[4])

        def fail(scores: np.ndarray) -> None:
            raise ArithmeticError("Vocabulary mismatch")

        with self.assertRaises(ArithmeticError):
            c.action(MOVES, QUERIES[5], teach=True, verify=fail)
        self.assertIsNone(c.commitment)
        self.assertEqual(c.status(), other.status())
        actual = c.action(MOVES, QUERIES[5], teach=True)
        expected = other.action(MOVES, QUERIES[5], teach=True)
        np.testing.assert_array_equal(actual[0], expected[0])
        self.assertEqual(actual[1], expected[1])

    def test_disk_errors_and_directory_sync_retry_do_not_rebill(self) -> None:
        c = self.coach
        teach(c, fail=True)
        self.assertEqual(c.publish(self.path)["operation"], "freeze")
        old = self.path.read_bytes()
        teach(c)
        with patch("mqr.studies.weave_coach.os.replace", side_effect=OSError("busy")):
            with self.assertRaises(OSError):
                c.publish(self.path)
        self.assertEqual(self.path.read_bytes(), old)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
        with patch("mqr.studies.weave_coach._sync_directory", side_effect=OSError("sync")):
            with self.assertRaises(OSError):
                c.publish(self.path)
        self.assertTrue(c.status()["sync_pending"])
        self.assertEqual(c.memory.paid, 32)
        self.assertEqual(c.status()["trial_paid"], 32)
        visible = self.path.read_bytes()
        self.assertEqual(load(visible, VERSION).paid, 64)
        with patch("mqr.studies.weave_coach._install", side_effect=AssertionError("double write")):
            self.assertEqual(c.publish(self.path)["primary"], 64)
        self.assertFalse(c.status()["sync_pending"])
        self.assertEqual(dump(c.memory, VERSION), visible)
        self.assertEqual(len(c.memory.receipts), 2)
        teach(c, 6)
        self.path.write_bytes(b"external")
        with self.assertRaises(ValueError):
            c.publish(self.path)
        self.assertEqual(self.path.read_bytes(), b"external")

    def test_never_replace_unrelated_files(self) -> None:
        c = self.coach
        teach(c)
        other = self.path.with_name("occupied.e9")
        other.write_bytes(b"reserved")
        self.path.symlink_to(other)
        for path in (self.path, other, self.path.with_suffix(".e8")):
            with self.assertRaises(ValueError):
                c.publish(path)
        self.assertEqual(other.read_bytes(), b"reserved")
        self.assertEqual(c.memory.paid, 0)

    def test_json_lines_six_windows_and_cpu_vocabulary(self) -> None:
        live = Live.__new__(Live)
        live.coach, live.output, live.device, live.question = self.coach, self.path, "cpu", None
        head = torch.nn.Linear(2, 3, bias=False, device="cpu")
        with torch.no_grad():
            head.weight.copy_(torch.tensor([[1., 0.], [-1., 0.], [0., 20.]], device="cpu"))
        live.model = SimpleNamespace(lm_head=head, model=SimpleNamespace(norm=torch.nn.Identity()))
        live.tokenizer, live.eps = object(), 1e-6
        live.v, live.direction, live.ids = np.array([2., 0.]), np.array([.5, 0.]), np.array([0, 1])

        def synthetic(model, tokenizer, texts, device):
            self.assertEqual(device, "cpu")
            cue = QUERIES[5 if "paraphrase" in texts[0] else 4].cue
            return dict(cue=cue[None, :], question=np.array([[0., 1.]]))

        msg = dict(op="act", question="wording?", histories=MOVES.tolist())
        live.handle(dict(op="begin"))
        with (patch("experiments.weave_coach.encode", side_effect=synthetic),
              patch("experiments.weave_coach.token_pair", return_value=(None, live.ids))):
            for j in range(6):
                if j == 1:
                    with self.assertRaises(ValueError):
                        live.handle(dict(msg, question="different wording?"))
                if j == 5:
                    with self.assertRaises(ValueError):
                        live.handle(msg)
                    msg["question"] = "paraphrase?"
                response = live.handle(msg)
                self.assertEqual(response["top_token"], [2]*16)
                actions = np.where(np.asarray(response["answer"]) == "A", 1, -1)
                np.testing.assert_array_equal(response["point"], np.where(actions == 1, 4, 95))
                ids = response["requested"]
                correct = (actions[ids] == SAME[ids]).tolist()
                with self.assertRaises(ValueError):
                    live.handle(dict(op="feedback", commitment=None, correct=correct))
                live.handle(dict(op="feedback", commitment=response["commitment"], correct=correct))
            self.assertEqual(live.handle(dict(op="publish"))["operation"], "add")
            result = live.handle(dict(msg, op="predict", question="wording?"))
            np.testing.assert_array_equal(result["answer"], np.where(SAME == 1, "A", "B"))
            self.assertEqual(result["requested"], [])
            self.assertIsNone(result["commitment"])


if __name__ == "__main__":
    unittest.main()
