"""Offline E1a controls for paired grouping, causal timing and failure accounting."""

from __future__ import annotations

import unittest
from dataclasses import replace

import torch

from experiments import readout_go as trial
from experiments.readout_go_correlations import correlate, first_d
from experiments.readout_go_summary import audit_within, metrics, summarize


class ReadoutGoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.source = trial.study.stream(33003)
        cls.conditions = {mode: trial.condition(cls.source, mode) for mode in trial.MODES}
        cls.rows = {mode: {arm: trial.study.fit(arm, data) for arm in trial.ARMS}
                    for mode, (data, _) in cls.conditions.items()}

    @classmethod
    def tearDownClass(cls) -> None:
        torch.set_num_threads(cls.threads)

    def test_schedules_preserve_rows_interventions_and_monitor_access(self) -> None:
        for mode, (variant, schedule) in self.conditions.items():
            self.assertIs(variant["sealed"], self.source["sealed"])
            self.assertIs(variant["prior"], self.source["prior"])
            for t, current in enumerate(variant["stream"]):
                original = self.source["stream"][t]
                key = variant["order"][t]
                self.assertIs(current["panels"], original["panels"])
                if key not in "CD" or t != variant["order"].index(key):
                    self.assertIs(current, original)
                    continue
                prior = trial.study.Lesson.join(original["windows"])
                self.assertEqual(sorted(sum(schedule[key], [])), list(range(64)))
                for ids, row in zip(schedule[key], current["windows"]):
                    self.assertTrue(torch.equal(row.view.signs, prior.view.signs[ids]))
                    self.assertTrue(torch.equal(row.view.ages, prior.view.ages[ids]))
                    self.assertTrue(torch.equal(row.labels, prior.labels[ids]))
                    self.assertEqual(int((row.labels > 0).sum()), 8)
                    self.assertEqual(len({i // 4 for i in ids}), 16 if mode == "balanced" else 4)
                if mode == "within":
                    self.assertEqual(sorted(schedule[key][-1][:8]), list(range(48, 56)))
            for counts in trial.review.composition(variant).values():
                self.assertTrue(all(item["cells"] == [4, 4, 4, 4] for item in counts))

    def test_window_permutation_preserves_deployed_path(self) -> None:
        raw = dict(runs=self.rows, order=self.source["order"],
                   schedules={m: ids for m, (_, ids) in self.conditions.items()})
        for arm in trial.ARMS:
            self.assertTrue(audit_within(raw, arm)["passed"])

    def test_first_d_raw_correlations_and_physical_reconstruction(self) -> None:
        raw = dict(seed=self.source["seed"], rule=self.source["rule"], order=self.source["order"],
                   layouts=self.source["checked_layouts"],
                   schedules={m: ids for m, (_, ids) in self.conditions.items()},
                   runs=self.rows)
        result = first_d(raw)
        for mode, (variant, _) in self.conditions.items():
            win = variant["stream"][variant["order"].index("D")]["windows"][0]
            observed = correlate(win.view.signs, win.labels, *variant["rule"][2:])
            self.assertEqual(result[mode], observed)
            self.assertEqual(len(observed["c"]), 48)
            self.assertEqual(observed["c"][observed["target"]], 1)
        self.assertEqual(result["complete"]["energy"], 0)
        self.assertEqual(result["complete"], result["within"])
        self.assertGreater(result["balanced"]["count"], 0)

    def test_reveal_timing_and_first_d_intervention(self) -> None:
        data = self.conditions["balanced"][0]
        base = self.rows["balanced"]["combined"]
        self.assertEqual(data["order"][0], "D")
        start = data["stream"][0]
        win = start["windows"][0]
        altered = dict(start, windows=[replace(win, labels=-win.labels), *start["windows"][1:]])
        flipped = trial.study.fit("combined", dict(data, stream=[altered, *data["stream"][1:]]))
        self.assertEqual(base["decisions"][0]["pre"], flipped["decisions"][0]["pre"])
        self.assertNotEqual(base["decisions"][0]["labels"], flipped["decisions"][0]["labels"])
        alt, eligibility = trial.review.intervene(data, base)
        self.assertEqual(eligibility["blocked"], [])
        self.assertFalse(eligibility["current"])
        self.assertIsNotNone(alt)
        self.assertEqual(alt["decisions"][0]["pre"], base["decisions"][0]["pre"])
        self.assertEqual(alt["decisions"][0]["steps"], base["decisions"][0]["steps"])
        self.assertEqual(alt["decisions"][0]["new"], 1)
        self.assertEqual(base["decisions"][0]["new"], 0)

    def test_unreached_cases_and_monitor_charges(self) -> None:
        order = self.source["order"]
        observed = [metrics(row["combined"], order) for row in self.rows.values()]
        stats = summarize(observed)
        self.assertEqual(sum(stats["D_n80"].values()), len(observed))
        self.assertGreater(stats["D_n80"]["unreached"], 0)
        self.assertEqual(stats["mean"]["labels"], 1152)
        fixed = metrics(self.rows["complete"]["fixed"], order)
        self.assertEqual(fixed["labels"], 640)
        self.assertEqual(fixed["all_steps"], 32)
        self.assertFalse(fixed["D_growth"])


if __name__ == "__main__":
    unittest.main()
