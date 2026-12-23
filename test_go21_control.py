"""Go21 route isolation, continuation at birth, and charged prospective trials."""

import copy
import unittest
from unittest.mock import patch

import torch

from mqr.studies.go18_growth import predict
from mqr.studies.go20_control import issue, proposals
from mqr.studies.go20_ring import intervention_loss
from mqr.studies.go21_control import context_keys, online_phase
from mqr.studies.go21_ring import QueryLearner, QueryStudent
from mqr.studies.go21_stream import DEV, WIDTH, make_data, reveal, task_order


def new_learner() -> QueryLearner:
    model = QueryStudent(DEV, arm="dynamic")
    return QueryLearner(DEV, "single", model=model, history_steps=WIDTH)


class ContextControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.data, _, _, _ = make_data(DEV)
        cls.phase = {k: task_order(DEV).index(k) for k in "ABCD"}
        cls.rows = {k: cls.data["stream"][i, 0].reshape(16, WIDTH) for k, i in cls.phase.items()}

    def test_complete_context_separates_late_cue_and_ignores_pass(self):
        moves = torch.cat(list(self.rows.values()))
        self.assertEqual(context_keys(moves).tolist(), [k for k in range(4) for _ in range(16)])
        moves[:, -1] = 100
        self.assertEqual(context_keys(moves).tolist(), [0] * 32 + [2] * 32)
        with self.assertRaises(ValueError):
            context_keys(moves[:, :-1])

    def test_split_and_wake_keep_expert_weights_and_moments(self):
        learner = new_learner()
        c, d = self.rows["C"], self.rows["D"]
        moves = torch.cat((c, d))
        before_birth = predict(learner.model, moves)
        issue(learner, 2)
        torch.testing.assert_close(predict(learner.model, moves), before_birth, atol=1e-6, rtol=0)
        learner.update(reveal(c), predict(learner.model, c), protect=False, feedback_loss=intervention_loss)
        model = learner.model
        self.assertIn(("share", 1), proposals(model, 3))
        model.dispatch[3] = 1
        self.assertIn(("grow", 2), proposals(model, 3))
        before_split = predict(model, moves)
        issue(learner, 3)
        self.assertEqual(model.dispatch.tolist(), [0, 0, 1, 2])
        torch.testing.assert_close(predict(model, moves), before_split, atol=1e-6, rtol=0)
        first, second = (slot.read.weight for slot in model.slots[1:])
        moments = learner.opt.state[first]["exp_avg"].clone()
        torch.testing.assert_close(learner.opt.state[second]["exp_avg"], moments)
        previous = predict(model, d)
        model.dispatch[3] = 0
        self.assertIn(("wake", 2), proposals(model, 3))
        torch.testing.assert_close(predict(model, c), before_split[:16], atol=1e-6, rtol=0)
        model.dispatch[3] = 2
        torch.testing.assert_close(predict(model, d), previous, atol=0, rtol=0)

    def test_shadow_is_charged_once_and_missing_old_guarantees_block_publication(self):
        learner = new_learner()
        issue(learner, 3)
        prior = copy.deepcopy(learner)
        index = self.phase["D"]
        counts = []

        def windows():
            for i, family in enumerate(self.data["stream"][index]):
                self.assertEqual(len(counts), i)
                yield family

        def coach(moves):
            counts.append(len(moves))
            return reveal(moves)

        def panels():
            self.assertEqual(len(counts), 4)
            return self.data["panels"][index]

        # Intentionally force a trial without a qualified bank to test the hard admission guard.
        with patch("mqr.studies.go21_control.reveal", side_effect=coach):
            student, versions, rec = online_phase(
                learner, prior, windows(), panels, adaptive=True, eligible=True
            )
        self.assertEqual(counts, [16] * 4 + [8] * 4)
        self.assertEqual(len(versions), 4)
        self.assertEqual(rec["key"], 3)
        self.assertEqual(rec["selected"], "reuse")
        self.assertEqual(student.model.dispatch.tolist(), [0, 0, 0, 1])
        branch = rec["branches"]["sleep-0"]
        self.assertIn("hard_floors", branch["rejected_by"])
        self.assertEqual(branch["cost"]["reused_teaching"], 48)
        self.assertEqual(branch["cost"]["shadow_windows"], 3)
        self.assertGreater(branch["serving_meter"]["affine_macs"], 0)
        self.assertLess(branch["serving_meter"]["affine_macs"], rec["serving_meter"]["affine_macs"])
        self.assertTrue(all({"change", "trials", "query_step"} <= u.keys() for u in rec["updates"]))


if __name__ == "__main__":
    unittest.main()
