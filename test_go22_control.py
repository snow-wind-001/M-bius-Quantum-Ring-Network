"""Go22 candidate isolation and paid monitoring tests."""

import math
import unittest

import torch

from experiments.go22_functions import old_data, prepare, train
from mqr.studies.go22_control import admit, choices, transaction
from mqr.studies.go22_ring import Student, update


class Go22ControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = prepare(10197, audit=False, hybrid=True)

    def test_new_offer_must_pass_both_panels_and_old_behavior(self):
        def report(hits, loss):
            return dict(hits=hits, loss=loss, accuracy=hits/16, both_0=1., both_1=1.)

        strong, neutral = report(16, 0.2), report(8, 0.7)
        items = {"reuse": dict(scores=[neutral, neutral, strong, strong]),
                 "grow-1": dict(feasible=True, scores=[strong, strong, strong, strong])}
        self.assertEqual(admit(items), "grow-1")
        for index in range(4):
            scores = items["grow-1"]["scores"]
            scores[index] = neutral
            self.assertEqual(admit(items), "reuse")
            scores[index] = strong
        items["grow-1"]["recall"] = False
        self.assertEqual(admit(items), "reuse")
        items["off-0"] = dict(feasible=True, scores=[strong]*4)
        items["reuse"]["scores"] = [strong]*4
        self.assertEqual(admit(items), "off-0")

    def test_reversal_trial_cannot_rewrite_incumbent(self):
        learner = Student("linked")
        learner.polarity = [1]*4
        for batch in self.data["prior"]:
            update(learner, batch.view, batch.labels, None)
        bank, past = old_data(learner, self.data["prior"])
        old = learner.vector()
        row = self.data["stream"][0]["windows"][0]
        options = choices(learner, 2)
        self.assertEqual(learner.polarity, [1]*4)
        self.assertEqual(learner.issued, 1)
        self.assertEqual(options["grow-1"].issued, 2)
        before = learner.evaluate(row.view, jac=True)
        reverse = options["flip"].evaluate(row.view, jac=True)
        for i in (0, 1):
            self.assertTrue(torch.equal(before[i], -reverse[i]))
        result, receipt = transaction(learner, row, bank, past.select(slice(4)),
                                      self.data["stream"][0]["panels"])
        self.assertTrue(torch.equal(old, learner.vector()))
        self.assertEqual(receipt["operation"], "flip")
        self.assertEqual(receipt["steps"]["reuse"]["step"]["correct"], 0)
        self.assertEqual(receipt["steps"]["flip"]["step"]["correct"], 16)
        self.assertEqual(result.polarity, [1,1,-1,1])
        self.assertEqual(result.issued, 1)
        self.assertEqual(result.version, learner.version+1)
        self.assertGreaterEqual(float(bank.slack(result).min()), -1e-8)

    def test_no_grading_feedback_leaks_into_training(self):
        raw, student, _, _ = train("linked", self.data, balanced=True, polarity=True)
        alternate = prepare(10193, audit=False)
        other = dict(self.data, sealed=alternate["sealed"])
        changed, second, _, _ = train("linked", other, balanced=True, polarity=True)
        self.assertEqual(raw["receipts"], changed["receipts"])
        self.assertTrue(torch.equal(student.vector(), second.vector()))
        self.assertEqual(student.routes, second.routes)
        self.assertEqual(student.polarity, second.polarity)
        self.assertNotEqual(raw["stages"], changed["stages"])

    def test_tied_angles_add_both_route_adjoints(self):
        model = Student("linked")
        model.shared_memory = True
        model.grow(2)
        self.assertEqual(tuple(model.theta.shape), (1, 2))
        model.weights[0, 1] = 1
        model.weights[1, 3] = 1
        v = self.data["stream"][0]["windows"][0].view
        x, j, _ = model.evaluate(v, jac=True)
        self.assertGreater(float(j[:, -2].abs().max()), 0)
        model.theta[0, 0] = 1e-6
        plus = model.evaluate(v)[0]
        model.theta[0, 0] = -1e-6
        minus = model.evaluate(v)[0]
        torch.testing.assert_close(j[:, -2], (plus - minus)/2e-6, atol=1e-8, rtol=1e-8)

    def test_malformed_and_incompatible_updates(self):
        with self.assertRaises(ValueError):
            Student("linked", link_angle=math.pi)
        with self.assertRaises(ValueError):
            prepare(123, reverse=True, hybrid=True)
        with self.assertRaises(ValueError):
            train("linked", self.data, projection="initial")


if __name__ == "__main__":
    unittest.main()
