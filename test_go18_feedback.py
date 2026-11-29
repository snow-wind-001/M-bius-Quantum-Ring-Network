"""Small regression tests for unlabelled teaching and conditional publication."""

import copy
import unittest
from collections import Counter

import torch

from mqr.studies.go17_history import HistorySet
from mqr.studies.go18_growth import FixedFloorsLearner, GrowthTrial, admission_rule, predict
from mqr.studies.go18_teaching import CELLS, OLD, ORDERS, SEEN, choose_lessons, compatible_rules, public_facts


class FeedbackGrowthTests(unittest.TestCase):
    def test_guidance_uses_public_pairs_and_keeps_factor_quotas(self):
        factory = HistorySet(7001)
        old = factory.sample(32, list(OLD), "old")
        table, total = compatible_rules(old)
        self.assertEqual((total, table.shape[1]), (72, 32))
        pool = torch.stack(
            [
                factory.sample(1, [group], "candidate", chronology=order).moves
                for group in SEEN
                for order in ORDERS
                for _ in range(2 if group[:2] in ((0, 1), (1, 0)) else 1)
            ]
        )
        lessons = choose_lessons(pool, table, 7001)
        flipped = choose_lessons(pool.flip(1), table, 7001)
        for name in ("guided", "random"):
            self.assertEqual(lessons[name].indices, flipped[name].indices)
            cells = [public_facts(pool[i, 0].tolist())[2:4] for i in lessons[name].indices]
            self.assertEqual([cells.count(k) for k in CELLS], [2] * 4)
        self.assertGreaterEqual(len(set(lessons["guided"].indices) & set(lessons["random"].indices)), 4)

    def test_gate_rejects_ties_unconfirmed_gains_and_old_drift(self):
        panel = dict(
            start=dict(loss=0.8, hits=12), stay=dict(loss=0.5, hits=16), grow=dict(loss=0.46, hits=17)
        )
        metrics = dict(
            first=copy.deepcopy(panel),
            confirm=copy.deepcopy(panel),
            old=dict(stay=dict(accuracy=0.97), grow=dict(accuracy=0.96)),
        )
        floors = {name: dict(count=16, violations=0) for name in ("stay", "grow")}
        self.assertTrue(admission_rule(metrics, 1.0, floors)["publish"])
        for part, who, field, value in (
            ("confirm", "grow", "loss", 0.5),
            ("old", "grow", "accuracy", 0.94),
            ("first", "grow", "hits", 15),
        ):
            broken = copy.deepcopy(metrics)
            broken[part][who][field] = value
            self.assertFalse(admission_rule(broken, 1.0, floors)["publish"])
        floors["grow"]["violations"] = 1
        self.assertFalse(admission_rule(metrics, 1.0, floors)["publish"])

    def test_committed_margin_one_ulp_outside_tolerance_is_rejected(self):
        batch = HistorySet(7001).sample(8, list(OLD), "boundary")
        learner = FixedFloorsLearner(7001, "single")
        with torch.no_grad():
            for parameter in learner.model.parameters():
                parameter.zero_()
            learner.model.decision[-1].bias.fill_(1.140370488166809)
        index = int((batch.labels == 1).nonzero()[0, 0])
        learner.anchors.insert(batch, index)
        learner.floors[0] = 1.1403805017471313
        self.assertEqual((learner.floors[0] - 1e-5).item(), learner.model.decision[-1].bias.item())
        with self.assertRaisesRegex(RuntimeError, "Committed state violates a saved floor"):
            learner.update(batch)

    def test_shadow_birth_and_mismatched_floors(self):
        torch.set_num_threads(1)
        data = HistorySet(7001).sample(8, list(OLD), "initial")
        incumbent = FixedFloorsLearner(7001, "single")
        incumbent.update(data, protect=False)
        incumbent.anchors.insert(data, 0)
        before = predict(incumbent.model, data.moves)
        trial = GrowthTrial(incumbent)
        self.assertEqual(incumbent.model.active, 1)
        self.assertEqual(trial.alternative.model.active, 2)
        self.assertTrue(torch.equal(before, predict(trial.alternative.model, data.moves)))
        trial.alternative.floors[0] += 0.01
        with self.assertRaisesRegex(RuntimeError, "Mismatched protected"):
            trial.finish(incumbent.model, {}, Counter())


if __name__ == "__main__":
    unittest.main()
