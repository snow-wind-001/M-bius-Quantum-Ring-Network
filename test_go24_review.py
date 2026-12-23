"""Matched teaching, branch safety and feedback timing in the cohort-IV follow-up."""
from __future__ import annotations

import unittest
from copy import deepcopy
from dataclasses import replace

import torch

from experiments import go24_review as study


class FollowUpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.source = study.study.stream(23001)
        cls.data, cls.indices = study.conditions(cls.source)

    def test_same_examples_exactly_balanced_and_separated(self) -> None:
        task = self.data["balanced"]
        observed = study.composition(task)
        for k in "CD":
            info = self.indices["balanced"][k]
            original = self.source["stream"][info["phase"]]
            rows = task["stream"][info["phase"]]["windows"]
            before = study.Lesson.join(original["windows"])
            order = sum(info["row_indices"], [])
            self.assertEqual(sorted(order), list(range(64)))
            for i, ids in enumerate(info["row_indices"]):
                self.assertEqual({j//4 for j in ids}, set(range(16)))
                self.assertEqual(observed[k][i], dict(cells=[4]*4, positive=8))
                self.assertTrue(torch.equal(before.view.signs[ids], rows[i].view.signs))
                self.assertTrue(torch.equal(before.view.ages[ids], rows[i].view.ages))
                self.assertTrue(torch.equal(before.labels[ids], rows[i].labels))

    def test_d_only_keeps_every_other_lesson(self) -> None:
        idx = self.source["order"].index("D")
        for mode in ("split", "balanced", "independent"):
            task = self.data["d_"+mode]
            for i, phase in enumerate(self.source["stream"]):
                if i == idx:
                    self.assertIs(task["stream"][i], self.data[mode]["stream"][i])
                else:
                    self.assertIs(task["stream"][i], phase)
            self.assertIs(task["sealed"], self.source["sealed"])

    def test_branch_replays_prefix_and_keeps_protection(self) -> None:
        task = self.data["d_balanced"]
        path = study.study.fit("combined", task)
        alt, reason = study.intervene(task, path)
        self.assertEqual(reason["blocked"], [])
        self.assertFalse(reason["current"])
        self.assertIsNotNone(alt)
        i = 4*task["order"].index("D")
        self.assertEqual(alt["decisions"][i]["operation"], reason["candidate"])
        self.assertEqual(path["decisions"][i]["operation"], "reuse")
        self.assertEqual(path["vectors"][:i+1], alt["vectors"][:i+1])
        for key in ("steps", "terms", "labels", "pre"):
            self.assertEqual(path["decisions"][i][key], alt["decisions"][i][key])
        for block in ("old", "recall", "numerical", "floors"):
            changed = deepcopy(path)
            trial = changed["decisions"][i]["steps"][reason["candidate"]]
            if block == "numerical":
                trial["step"]["accepted"] = False
            elif block == "floors":
                trial["feasible"] = False
            else:
                trial["checks"][block] = False
            replacement, veto = study.intervene(task, changed)
            self.assertIsNone(replacement)
            self.assertIn(block, veto["blocked"])

    def test_correlation_cannot_see_current_labels(self) -> None:
        clean = study.correlation(self.source)
        self.assertEqual(clean["result"]["hits"], 488)
        self.assertEqual(clean["result"]["constant"], 496)
        altered = deepcopy(self.source)
        win = altered["stream"][0]["windows"]
        win[0] = replace(win[0], labels=-win[0].labels)
        other = study.correlation(altered)
        self.assertEqual(clean["decisions"][0]["pre"], other["decisions"][0]["pre"])
        self.assertNotEqual(clean["decisions"][1]["pre"], other["decisions"][1]["pre"])


if __name__ == "__main__":
    unittest.main()
