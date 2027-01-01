"""Offline E8 external-teacher checks. Synthetic events and a CPU-only vocabulary."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.factor_coach import Live
from mqr.studies.compose_checkpoint import dump as dump_base
from mqr.studies.compose_student import sign
from mqr.studies.factor_checkpoint import dump, load
from mqr.studies.factor_coach import Coach, resume
from mqr.studies.factor_student import Book
from mqr.studies.relay_student import Query
from test_compose_coach import EVENT, MOVES
from test_compose_student import BITS, QUERIES, SAME, trained

VERSION = "external-question-fixture"
LEGACY = "legacy-encoder-fixture"


def settle(coach: Coach, q: Query, y: np.ndarray) -> dict:
    scores, ids = coach.action(MOVES.tolist(), q, teach=True)
    return coach.feedback((sign(scores[ids]) == y[ids]).tolist())


def course(coach: Coach, pair: tuple[int, int], y: np.ndarray, fail: bool = False) -> list[dict]:
    coach.begin()
    return [settle(coach, QUERIES[pair[int(j == 3)]], -y if fail and j == 3 else y)
            for j in range(4)]


class FactorCoachTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/"live.e8"
        self.book = Book(trained(), capacity=2)
        self.coach = Coach(self.book, EVENT, VERSION)

    def test_legacy_import_keeps_exact_old_scores_and_reloads_new_bindings(self) -> None:
        base = self.book.base
        blob = dump_base(base, LEGACY)
        current = resume(blob, VERSION, base_version=LEGACY)
        self.assertEqual(current.capacity, 6)  # 13 coordinates, two per publication
        with self.assertRaises(ValueError):
            resume(blob, VERSION, base_version="wrong")
        with self.assertRaises(ValueError):
            resume(blob, VERSION)
        c = Coach(current, EVENT, VERSION)
        old = [c.action(MOVES, q)[0] for q in QUERIES[:4]]
        rows = course(c, (4, 5), SAME)
        self.assertEqual([r["paid"] for r in rows], [4, 0, 0, 8])
        self.assertEqual(c.book.paid, 0)
        self.assertEqual(c.status()["trial_paid"], 12)
        self.assertFalse(self.path.exists())
        record = c.publish(self.path)
        self.assertEqual(record["operation"], "add")
        self.assertEqual(record["checkpoint_bytes"], self.path.stat().st_size)
        self.assertEqual(record["total"], base.paid+base.follow_paid+12)
        self.assertEqual(dump_base(base, LEGACY), blob)
        self.assertEqual(len(current.ids), 0)
        other = Coach(resume(self.path.read_bytes(), VERSION), EVENT, VERSION)
        for j, values in enumerate(old):
            np.testing.assert_array_equal(other.action(MOVES, QUERIES[j])[0], values)
        for q in QUERIES[4:6]:
            np.testing.assert_array_equal(sign(other.action(MOVES, q)[0]), SAME)
        target = BITS[:, 1]*BITS[:, 3]
        self.assertEqual(course(c, (6, 7), target), course(other, (6, 7), target))
        self.assertEqual(c.publish(self.path), other.publish(self.path.with_name("next.e8")))
        self.assertEqual(dump(c.book, VERSION), dump(other.book, VERSION))

    def test_explicit_growth_is_rank_limited_and_does_not_edit_source(self) -> None:
        c = Coach(Book(trained(), capacity=1), EVENT, VERSION)
        course(c, (4, 5), SAME)
        c.publish(self.path)
        old = self.path.read_bytes()
        self.assertEqual(c.status()["available"], 0)
        with self.assertRaises(RuntimeError):
            c.begin()
        for count in (0, 7, 2.0, True):
            with self.assertRaises(ValueError):
                Coach(c.book, EVENT, VERSION, capacity=count)
        larger = Coach(c.book, EVENT, VERSION, capacity=6)
        info = larger.status()
        self.assertEqual((info["rank_left"], info["available"]), (11, 5))
        self.assertEqual((info["capacity_before"], info["capacity"]), (1, 6))
        course(larger, (6, 7), BITS[:, 0]*BITS[:, 2])
        second = self.path.with_name("expanded.e8")
        self.assertEqual(larger.publish(second)["capacity"], 6)
        self.assertEqual(load(second.read_bytes(), VERSION).capacity, 6)
        self.assertEqual(self.path.read_bytes(), old)
        self.assertEqual(c.book.capacity, 1)

    def test_commit_before_feedback_and_four_windows_only(self) -> None:
        c, q = self.coach, QUERIES[4]
        before = dump(c.book, VERSION)
        with self.assertRaises(RuntimeError):
            c.feedback([])
        with self.assertRaises(RuntimeError):
            c.action(MOVES, q, teach=True)
        c.begin()
        with self.assertRaises(RuntimeError):
            c.begin()
        with self.assertRaises(RuntimeError):
            c.action(MOVES[:15], q, teach=True)
        scores, ids = c.action(MOVES, q, teach=True)
        reward = (sign(scores[ids]) == SAME[ids]).tolist()
        self.assertEqual(len(ids), 4)
        scores[:] = 100.
        with self.assertRaises(RuntimeError):
            c.action(MOVES, q, teach=True)
        for bad in ([], [1]*4, (True,)*4, [np.bool_(True)]*4, [True]*5):
            with self.assertRaises(ValueError):
                c.feedback(bad)
            self.assertTrue(c.status()["pending"])
            self.assertEqual(c.status()["trial_paid"], 0)
        c.feedback(reward)
        with self.assertRaises(RuntimeError):
            c.feedback(reward)
        with self.assertRaises(ValueError):
            c.action(MOVES, QUERIES[5], teach=True)
        with self.assertRaises(ValueError):
            c.action(MOVES, Query(q.cue, q.bias, 2.), teach=True)
        for _ in range(2):
            _, ids = c.action(MOVES, q, teach=True)
            self.assertEqual(ids, [])
            with self.assertRaises(RuntimeError):
                c.publish(self.path)
            with self.assertRaises(ValueError):
                c.feedback([True])
            self.assertEqual(c.feedback([])["paid"], 0)
        with self.assertRaises(ValueError):
            c.action(MOVES, q, teach=True)
        with self.assertRaises(RuntimeError):
            c.publish(self.path)
        self.assertTrue(settle(c, QUERIES[5], SAME)["ready"])
        with self.assertRaises(RuntimeError):
            c.action(MOVES, q, teach=True)
        self.assertEqual(dump(c.book, VERSION), before)
        self.assertEqual(c.publish(self.path)["operation"], "add")
        with self.assertRaises(RuntimeError):
            c.publish(self.path)

    def test_failed_vocabulary_check_preserves_validation_draw(self) -> None:
        c, other = self.coach, Coach(self.book, EVENT, VERSION)
        for coach in (c, other):
            coach.begin()
            for _ in range(3):
                settle(coach, QUERIES[4], SAME)

        def failed(scores: np.ndarray) -> None:
            raise ArithmeticError("inconsistent vocabulary")

        with self.assertRaises(ArithmeticError):
            c.action(MOVES, QUERIES[5], teach=True, verify=failed)
        self.assertFalse(c.status()["pending"])
        before = c.action(MOVES, QUERIES[5], teach=True)
        after = other.action(MOVES, QUERIES[5], teach=True)
        self.assertEqual(before[1], after[1])
        np.testing.assert_array_equal(before[0], after[0])

    def test_failed_validation_and_disk_errors_preserve_old_book(self) -> None:
        c = self.coach
        course(c, (4, 5), SAME, fail=True)
        self.assertEqual(c.publish(self.path)["operation"], "freeze")
        self.assertEqual(c.book.paid, 12)
        self.assertFalse(len(c.book.ids))
        old = self.path.read_bytes()
        course(c, (4, 5), SAME)
        with patch("mqr.studies.factor_coach.os.replace", side_effect=OSError("disk busy")):
            with self.assertRaises(OSError):
                c.publish(self.path)
        self.assertEqual(self.path.read_bytes(), old)
        self.assertEqual(dump(c.book, VERSION), old)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
        self.assertEqual(c.publish(self.path)["operation"], "add")
        self.assertEqual(c.book.paid, 24)
        course(c, (6, 7), SAME)
        self.path.write_bytes(b"external change")
        with self.assertRaises(ValueError):
            c.publish(self.path)
        self.assertEqual(self.path.read_bytes(), b"external change")

    def test_retry_after_directory_sync_failure_does_not_rebill(self) -> None:
        c = self.coach
        course(c, (4, 5), SAME)
        with patch("mqr.studies.factor_coach._sync_directory", side_effect=OSError("sync failed")):
            with self.assertRaises(OSError):
                c.publish(self.path)
        self.assertEqual(c.book.paid, 0)
        self.assertEqual(c.status()["trial_paid"], 12)
        self.assertEqual(load(self.path.read_bytes(), VERSION).paid, 12)
        self.assertEqual(c.publish(self.path)["primary"], 12)
        self.assertEqual(len(c.book.receipts), 1)

    def test_invalid_inputs_and_unrelated_files(self) -> None:
        c = self.coach
        for histories in ([[1, 2, 1, 3]], [[4, 23, 57, 98]], MOVES[:2, :3]):
            with self.assertRaises(ValueError):
                c.action(histories, QUERIES[0])
        for bad in (EVENT*np.nan, EVENT[:, :90], EVENT[:, :, :1]):
            with self.assertRaises(ValueError):
                Coach(self.book, bad, VERSION)
        course(c, (4, 5), SAME)
        existing = self.path.with_name("existing.e8")
        existing.write_bytes(b"existing")
        self.path.symlink_to(existing)
        for bad_path in (self.path, existing, self.path.with_suffix(".txt")):
            with self.assertRaises(ValueError):
                c.publish(bad_path)
        self.assertEqual(existing.read_bytes(), b"existing")
        self.assertEqual(c.book.paid, 0)

    def test_json_protocol_with_synthetic_cpu_vocabulary(self) -> None:
        # h has a non-answer top token. The A/B sign still determines the legal point.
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
            cue = QUERIES[5 if "second" in texts[0] else 4].cue
            return dict(cue=cue[None, :], question=np.array([[0., 1.]]))

        task = dict(op="act", question="first wording?", histories=MOVES.tolist())
        with (patch("experiments.factor_coach.encode", side_effect=synthetic),
              patch("experiments.factor_coach.token_pair", return_value=(None, live.ids))):
            self.assertEqual(live.handle({"op": "status"})["lesson"], "idle")
            live.handle({"op": "begin"})
            for j in range(4):
                if j == 3:
                    with self.assertRaises(ValueError):
                        live.handle(task)
                    task["question"] = "second wording?"
                if j == 1:
                    with self.assertRaises(ValueError):
                        live.handle(dict(task, question="different prompt but same cue?"))
                out = live.handle(task)
                self.assertEqual(out["top_token"], [2]*16)
                observed = np.where(np.asarray(out["answer"]) == "A", 1, -1)
                np.testing.assert_array_equal(out["point"], np.where(observed == 1, 4, 95))
                ids = out["requested"]
                live.handle(dict(op="feedback", correct=(observed[ids] == SAME[ids]).tolist()))
            self.assertEqual(live.handle({"op": "publish"})["operation"], "add")
            result = live.handle(dict(task, op="predict", question="first wording?"))
            np.testing.assert_array_equal(result["answer"], np.where(SAME == 1, "A", "B"))
            self.assertEqual(result["requested"], [])


if __name__ == "__main__":
    unittest.main()
