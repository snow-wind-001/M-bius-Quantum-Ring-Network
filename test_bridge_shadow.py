"""Offline invariants for the independent cohort-IV delayed admission experiment."""
from __future__ import annotations

import unittest
from dataclasses import replace

import torch

from experiments import bridge_shadow as study
from mqr.studies.bridge_shadow import Bank, phase, select
from mqr.studies.go22_control import Lesson
from mqr.studies.go22_ring import View


class ShadowStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.n = torch.get_num_threads()
        torch.set_num_threads(1)
        data, _ = study.condition(study.study.stream(23003), "balanced")
        cls.prior = data["prior"]
        cls.stream, cls.split = study.disjoint_panels(data["seed"], cls.prior,
                                                       data["stream"], data["rule"])

    @classmethod
    def tearDownClass(cls) -> None:
        torch.set_num_threads(cls.n)

    def test_all_monitor_inputs_disjoint_and_balanced(self) -> None:
        used = set(study.codes(Lesson.join(self.prior)))
        for batch in self.stream:
            used.update(study.codes(Lesson.join(batch["windows"])))
        for batch in self.stream:
            for panel in batch["panels"]:
                ids = study.codes(panel)
                self.assertEqual(len(set(ids)), 16)
                self.assertTrue(used.isdisjoint(ids))
                self.assertEqual(int((panel.labels > 0).sum()), 8)
                used.update(ids)
        self.assertEqual(len(used - self.split["teach"]), 512)

    def test_shadow_tied_and_private_jacobian_matches_finite_difference(self) -> None:
        bank = Bank()
        bank.grow(2, private=False)
        bank.grow(3, private=True)
        self.assertEqual(bank.angle_of, [0, 0, 1])
        self.assertEqual(len(bank.vector()), 152)
        rng = torch.Generator().manual_seed(7)
        bank.install(torch.randn(bank.vector().shape, dtype=torch.double, generator=rng) * .08)
        keys = torch.arange(16) % 4
        sample = self.prior[0].view
        view = View(sample.signs, sample.ages, keys)
        _, jac, _ = bank.evaluate(view, jac=True)
        for i in range(len(bank.vector())-4, len(bank.vector())):
            scores = []
            for direction in (-1, 1):
                copy = bank.copy()
                params = copy.vector()
                params[i] += 1e-6*direction
                copy.install(params)
                scores.append(copy.evaluate(view)[0])
            torch.testing.assert_close((scores[1]-scores[0])/2e-6, jac[:, i], rtol=1e-6, atol=1e-8)
        self.assertTrue((jac[keys == 2, -2:] == 0).all())
        self.assertTrue((jac[keys == 3, -4:-2] == 0).all())

    def test_failed_admission_leaves_frozen_parameters_and_routes(self) -> None:
        model = Bank()
        for batch in self.prior:
            study.study.update(model, batch.view, batch.labels, None)
        guard, replay = study.study.old_data(model, self.prior)
        before = model.copy()
        memory = [replay.select(slice(i, i+4)) for i in range(0, 16, 4)]
        # Give the incumbent 16/16 hits on both current panels. No one can gain a hit.
        windows = self.stream[0]["windows"]
        panels = list(self.stream[0]["panels"])
        for i in (0, 1):
            logits = model.evaluate(panels[i].view)[0]
            panels[i] = replace(panels[i], labels=2.*(logits > 0).double()-1)
        for mode in ("late", "early", "now"):
            states, record = phase(model, windows, panels, guard, memory, {}, mode)
            self.assertTrue(all(x is model for x in states))
            self.assertEqual(record["published"], "frozen")
            self.assertGreater(record["branches"]["reuse"]["steps"][0]["step"], 0)
            self.assertTrue(torch.equal(model.vector(), before.vector()))
            self.assertEqual(model.routes, before.routes)
            self.assertEqual(model.polarity, before.polarity)
            self.assertEqual(model.version, before.version)
            self.assertEqual(record["monitors"], 64)

    def test_publication_timing_does_not_replace_predictions(self) -> None:
        late, log = study.adapt(self.prior, self.stream[:2], "late")
        early, earlylog = study.adapt(self.prior, self.stream[:2], "early")
        frozen, baseline = study.adapt(self.prior, self.stream[:2], "frozen")
        for path in (late, early):
            for start in (0, 4):
                self.assertTrue(all(m is path[start] for m in path[start:start+4]))
        self.assertEqual(log[0]["predictions"], earlylog[0]["predictions"])
        self.assertEqual(log[0]["predictions"], baseline[0]["predictions"])
        self.assertTrue(all(x is frozen[0] for x in frozen))
        self.assertTrue(all(r["monitors"] == 0 and not r["branches"] for r in baseline))
        self.assertTrue(all(r["terms"]["live"] == 64 for r in log))
        self.assertTrue(all(len(b["steps"]) == 4 for b in log[0]["branches"].values()))

    def test_tie_and_no_eligible_fallback(self) -> None:
        branch = dict(checks=dict(old=True, hits=True), net=.5)
        self.assertEqual(select({"private": branch, "readout": branch}), "readout")
        self.assertEqual(select({"private": dict(branch, checks=dict(old=False))}), "frozen")


if __name__ == "__main__":
    unittest.main()
