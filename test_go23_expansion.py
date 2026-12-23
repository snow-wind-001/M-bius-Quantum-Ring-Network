"""Checks for the routing replication and regrouping experiment."""

import unittest
from dataclasses import replace

import torch

from experiments.go23_bridge import variant
from experiments.go23_expansion import Lesson, dictionary, fit, stream


class Go23ExpansionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = stream(23001)

    def test_split_preserves_every_label_and_age(self) -> None:
        changed, detail = variant(self.data, "split")
        for key in "CD":
            index = self.data["order"].index(key)
            before = self.data["stream"][index]
            after = changed["stream"][index]
            self.assertIs(before["panels"], after["panels"])
            source = Lesson.join(before["windows"])
            reordered = Lesson.join(after["windows"])
            schedule = torch.tensor(detail[key]["row_indices"])
            self.assertEqual(sorted(schedule.flatten().tolist()), list(range(64)))
            for row in schedule:
                self.assertEqual(len(set((row // 4).tolist())), 16)
            expected = source.select(schedule.flatten())
            for field in ("signs", "ages", "keys"):
                self.assertTrue(torch.equal(getattr(expected.view, field),
                                            getattr(reordered.view, field)))
            self.assertTrue(torch.equal(expected.labels, reordered.labels))

    def test_unseen_labels_cannot_select_an_update(self) -> None:
        original = fit("combined", self.data)
        altered = dict(self.data)
        # Change only the formal D exam, leaving the entire feedback stream intact.
        altered["sealed"] = self.data["sealed"].copy()
        exam = altered["sealed"][3]
        altered["sealed"][3] = replace(exam, labels=-exam.labels)
        counterfactual = fit("combined", altered)
        self.assertNotEqual(original["grades"], counterfactual["grades"])
        for field in ("decisions", "vectors"):
            self.assertEqual(original[field], counterfactual[field])
        self.assertEqual(original["result"]["cold"], [0, 8])
        for metric in ("hits", "constant"):
            self.assertEqual(original["result"][metric], dictionary(self.data)[metric])

    def test_costs_and_replay_are_charged_for_entire_stream(self) -> None:
        for arm, labels, count in (("fixed", 640, 32), ("fixed_extra", 1152, 64),
                                   ("combined_m16", 768, 32), ("combined_m32", 896, 32),
                                   ("combined", 1152, 32)):
            with self.subTest(arm=arm):
                trial = fit(arm, self.data)
                result = trial["result"]
                self.assertEqual(result["labels"], labels)
                self.assertEqual(len(trial["grades"]), count + 1)
                self.assertEqual(result["selected"]["attempts"], count)
                self.assertEqual(result["cost"], sum(r["terms"] for r in trial["decisions"]))
                self.assertLessEqual(count, result["attempted"]["attempts"])


if __name__ == "__main__":
    unittest.main()
