"""Offline E10 audit tests. No model weights, .external files or experiment runners."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from types import SimpleNamespace
import unittest

import numpy as np

from analysis.orbit_audit import (MODES, answer, compare, dictionary, grade_end, paired,
                                  schedule, symbols, teacher, truth, verify_window)
from experiments.orbit_arena import draw


class OrbitAuditTests(unittest.TestCase):
    def test_exogenous_rules_truth_and_dictionary_indices(self) -> None:
        rules, names = schedule(9311)
        self.assertEqual(sorted(names), list(range(16)))
        self.assertEqual(sum(bool(r) for r, sign in rules), 15)
        self.assertEqual(rules[-1], [[], 0])
        self.assertEqual(len({tuple(r) for r, _ in rules}), 16)
        ep = draw(99, 16)
        actual = truth(ep.moves)
        np.testing.assert_array_equal(actual, ep.truth.reshape(16, 12))
        x = dictionary(actual)
        self.assertEqual(x.shape, (16, 60))
        np.testing.assert_array_equal(x[:, :12], actual)
        np.testing.assert_array_equal(x[:, 12], actual[:, 0]*actual[:, 4])
        np.testing.assert_array_equal(x[:, 59], actual[:, 7]*actual[:, 11])
        np.testing.assert_array_equal(answer(x, -13, .2), teacher([[0, 4], -1], actual, 4))
        for rule in rules:
            self.assertEqual(int(teacher(rule, actual, 10).sum()), 0)

    def test_regrade_only_bought_rows_after_actual_terminal_sequence(self) -> None:
        ep = draw(121, 10)
        values = truth(ep.moves)
        labels = values[:, 4]
        first = values[:, 1]
        branch = (first < 0).astype(int)
        follow = values[:, [0, 2, 1, 3]]
        second = values[np.arange(16), 1+2*branch]
        ids = np.array([1, 3])
        row = dict(actions=first.tolist(), rows=ids.tolist(), axis=1, branch=branch.tolist(),
                   second=symbols(second), completed=16, n=2,
                   correct=(first[ids] == labels[ids]).tolist(),
                   hits=int(np.sum(first[ids] == labels[ids])), correct_first=8, correct_both=8)

        def check(item: dict) -> np.ndarray:
            return verify_window(ep, item, first, ids, labels, follow, values, 1)

        np.testing.assert_array_equal(check(row), labels[ids])
        for field, bad in (("n", 4), ("completed", 12), ("correct", [True]*4),
                           ("actions", (-first).tolist()), ("rows", [1, 5]),
                           ("second", symbols(-second)), ("correct_both", 7)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                check(dict(row, **{field: bad}))

    def test_admission_net_gain_and_wrong_incumbent(self) -> None:
        monitor = np.tile(np.array([2, 3, 4]), (4, 1))
        hits = np.array([13, 0, 0, 0, 1])
        d = dict(monitor=(monitor/4).tolist(), candidates=[
            dict(code=1, train=13, valid=12, add=[], wake=[], reference=0, error=0.,
                 score=.25, eligible=False),
            dict(code=-5, train=15, valid=16, add=[1], wake=[], reference=1, error=0.,
                 score=.22, eligible=True)])

        def run(item: dict) -> int:
            return compare([1, -5], monitor, 16, hits, {0}, {0}, item)

        self.assertEqual(run(d), -5)
        for key, wrong in (("train", 14), ("valid", 15), ("score", .47),
                           ("eligible", False), ("reference", 0), ("add", []), ("wake", [1])):
            altered = deepcopy(d)
            altered["candidates"][1][key] = wrong
            with self.subTest(field=key), self.assertRaises(ValueError):
                run(altered)
        d["monitor"][1][1] = .5
        with self.assertRaisesRegex(ValueError, "Monitor fractions"):
            run(d)

    def test_paid_prefix_vs_active_stopping_and_monitor_masks(self) -> None:
        lesson = dict(trace=[dict(rows=[0, 4] if i < 8 else [0, 1, 4, 5]) for i in range(12)],
                      decision=dict(code=1), actions=[])
        record = dict(results=[dict(mode=m, lessons=[deepcopy(lesson) for _ in range(16)])
                               for m in MODES])
        active = record["results"][-1]["lessons"][1]["trace"]
        active[7]["rows"] = []
        counts = paired(record)
        self.assertEqual(counts["matched_six_windows"], 191)
        self.assertEqual(counts["matched_six_monitor_windows"], 64)
        active[8]["rows"] = []
        with self.assertRaisesRegex(ValueError, "active requests"):
            paired(record)
        active[8]["rows"] = [0, 1, 4, 5]
        record["results"][2]["lessons"][0]["trace"][1]["rows"] = [5, 6]
        with self.assertRaisesRegex(ValueError, "fixed-arm requests"):
            paired(record)

    def test_registered_candidate_can_still_fail_independent_exam(self) -> None:
        values = truth(draw(9409, 12).moves)
        data = dict(exam_y=values, exam=dictionary(values))
        record = dict(rules=[[[0], 1], [[4], 1]], seed=9301)
        wrong = symbols(values[:, 0])
        item = dict(accuracy=[.5]*3, truth=symbols(values[:, 4]),
                    end=[wrong]*3, actions=[wrong]*3, located=[0]*3)
        prompts = [SimpleNamespace(bias=.05)]*3
        counts = Counter()
        grade_end(data, record, 1, item, prompts, 1, 0, counts)
        self.assertEqual(counts["qualified"], 0)
        self.assertEqual(counts["bad_admissions"], 1)
        self.assertEqual(counts["missed_required_slot"], 1)
        item["accuracy"][2] = 1.
        with self.assertRaisesRegex(ValueError, "Terminal action"):
            grade_end(data, record, 1, item, prompts, 1, 0, counts)


if __name__ == "__main__":
    unittest.main()
