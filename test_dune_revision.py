"""Offline E28 lifecycle, causal purchase, and protected semantic revision tests."""
import unittest

import numpy as np

from analysis.dune_revision_verify import times
from experiments.dune_revision_focus import Monitor
from mqr.studies.buoyant_agent import MATCH, PROGRAMS, Cue
from mqr.studies.dune_revision import EDITS, Revision


def fixture(mode="revision", student=None):
    student = student or Revision(mode)
    cues = [Cue(np.eye(1, 1024, i, dtype=float).ravel(), np.ones(n)/n)
            for i, n in enumerate((6, 2, 4, 2))]
    first = tuple(cues[:3])
    second = (cues[0], cues[3], cues[2])
    for q, target in ((first, (0, 0, 0)), (second, (0, 1, 0))):
        for role, (i, y) in enumerate(zip(student._lookup(q, True), target)):
            if i not in student.labels:
                student.domain[i] = MATCH[role][y]
                student.labels[i] = y
                mem = student.mem[role]
                mem.commit(mem.prepare(q[role].vector, y))
    return student, first, second


def bit(s, correct, code):
    s.pending = (1 << code, 0, True)
    s.settle(correct)


class RevisionTest(unittest.TestCase):
    def test_hypotheses_change_exactly_one_role(self):
        for code, variants in enumerate(EDITS):
            self.assertEqual(len(variants), 9)
            for r, v, altered in variants:
                self.assertEqual(PROGRAMS[altered][r], v)
                self.assertEqual(sum(x != y for x, y in zip(PROGRAMS[code], PROGRAMS[altered])), 1)

    def test_new_game_cross_request_and_two_fresh_receipts(self):
        s, first, second = fixture()
        s.begin(first)
        s.open()
        for _ in range(5):
            bit(s, False, 8)
        self.assertEqual(s.best, 0)
        s.open()
        for _ in range(2):
            bit(s, False, 8)
        self.assertEqual(s.best, 0)
        s.finish()
        s.begin(second)
        s.open()
        bit(s, False, 12)
        self.assertEqual(s.best, 12)
        self.assertEqual(s.infer(first), (8, 1 << 8))
        self.assertEqual(s.count["write"], 1)
        self.assertEqual(s.saved[(0, 0)], 0)
        self.assertLess(max(m.drift for m in s.mem), 1.e-10)

    def test_veto_does_not_change_deployed_memory(self):
        s, first, second = fixture()
        s.begin(first)
        s.open()
        bit(s, False, 8)
        bit(s, False, 8)
        s.finish()
        s.begin(second)
        s.open()
        bit(s, True, 12)
        self.assertFalse(s.trials)
        self.assertEqual(s.count["veto"], 1)
        self.assertEqual(s.infer(first), (0, 1))
        self.assertFalse(s.saved)

    def test_sleep_is_never_an_automatic_rollback(self):
        s, first, second = fixture()
        s.saved[(0, 0)] = 1
        s.begin(first)
        s.open()
        bit(s, False, 8)
        self.assertEqual(len(s.trials), 1)
        s.finish()
        s.begin(second)
        s.open()
        bit(s, False, 12)
        self.assertEqual(s.best, 4)
        bit(s, False, 12)
        self.assertEqual(s.best, 12)
        self.assertEqual(s.count["wake"], 1)
        self.assertEqual(s.saved[(0, 0)], 0)

    def test_no_unpaid_teacher_hint_and_no_missing_bit(self):
        s, first, _ = fixture()
        s.begin(first)
        s.open()
        s.pending = (1, 1, False)
        with self.assertRaises(ValueError):
            s.settle(True)
        s.settle(None)
        self.assertEqual(s.count["paid"], 0)
        s.pending = (1, 1, True)
        with self.assertRaises(ValueError):
            s.settle(None)

    def test_budgets_include_unused_history_allocations(self):
        for mode in ("periodic", "revision", "freeze", "local_edit"):
            s, first, _ = fixture(mode)
            s.begin(first)
            s.open()
            for i in range(32):
                s.push(i)
            purchases = 0
            for _ in range(16):
                _, buy = s.offer([0]*100, (0, 99))
                purchases += int(buy)
                s.settle(True if buy else None)
            self.assertEqual(purchases, 4)
            self.assertEqual(s.count["slots"], 32)
            self.assertEqual(s.count["paid"], 4)

    def test_lower_quota_and_receipt_costs(self):
        for policy in ("four", "two", "target", "adaptive"):
            s, first, _ = fixture(student=Monitor(policy))
            s.begin(first)
            s.open()
            for i in range(32):
                s.push(i)
            for _ in range(16):
                _, buy = s.offer([0]*100, (0, 99))
                s.settle(True if buy else None)
            self.assertEqual(s.purchases, 4 if policy == "four" else 2)
            self.assertEqual(s.count["paid"], s.purchases)

    def test_only_one_field_changes_per_deployment(self):
        s, first, second = fixture()
        original = [(m.keys.copy(), m.dual.copy()) for m in s.mem[1:]]
        s.begin(first)
        s.open()
        bit(s, False, 8)
        bit(s, False, 8)
        s.finish()
        s.begin(second)
        s.open()
        bit(s, False, 12)
        bit(s, False, 12)
        self.assertEqual(s.best, 12)
        for (x, y), m in zip(original, s.mem[1:]):
            np.testing.assert_array_equal(x, m.keys)
            np.testing.assert_array_equal(y, m.dual)

    def test_n80_falling_back_and_failure(self):
        p = dict(targets=4, paths=[[0,4,0],[1,3,0],[8,4,0]])
        self.assertEqual(times(p), (0,8))
        p["paths"].pop()
        self.assertEqual(times(p), (0,np.inf))


if __name__ == "__main__":
    unittest.main()
