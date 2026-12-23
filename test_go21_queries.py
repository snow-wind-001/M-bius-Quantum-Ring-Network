"""Clock, protected query fitting, and published-version invariants."""

import copy
import unittest

import torch

from experiments.go21_queries import prior
from mqr.studies.go17_online import Memory
from mqr.studies.go18_growth import check_floors, predict
from mqr.studies.go20_ring import intervention_loss
from mqr.studies.go21_ring import QueryStudent
from mqr.studies.go21_stream import DEV, WIDTH, make_data, reveal, swap_order, task_order


class QueryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        data, formal, _, _ = make_data(DEV)
        cls.prior, info = prior(DEV, "ring", data)
        assert all(info["qualified"])
        cls.data, cls.formal = data, formal

    def test_unrolled_clock_matches_recurrence_and_breaks_local_alias(self):
        model = QueryStudent(DEV)
        cases = self.formal["C"].reshape(-1, WIDTH)
        x, sites, _, _, cues = model.inputs(cases)
        reference = torch.zeros_like(cues[:, 2:])
        c, s = model.clock_kernel[1]
        matrix = torch.stack((torch.stack((c, s)), torch.stack((-s, c))))
        torch.testing.assert_close(matrix.T @ matrix, torch.eye(2))
        for t in range(sites.size(1)):
            active = x[:, t, 2].bool()
            reference[active] = reference[active] @ matrix
            reference[active, 0] += (sites[active, t] == 1).float() - (sites[active, t] == 0).float()
        torch.testing.assert_close(cues[:, 2:], reference)
        swapped = swap_order(cases)
        torch.testing.assert_close(model.inputs(swapped)[-1][:, 2:], -reference)
        local = QueryStudent(DEV, "query")
        torch.testing.assert_close(local(cases), local(swapped), rtol=0, atol=0)

    def test_paid_query_fit_preserves_old_model_and_updates_once(self):
        for name in "CD":
            learner = copy.deepcopy(self.prior)
            moves = self.data["stream"][task_order(DEV).index(name), 0].reshape(-1, WIDTH)
            previous = learner.model
            old_table = previous.decision.directions.clone()
            before = predict(previous, moves)
            version = learner.version
            result = learner.update(reveal(moves), before, feedback_loss=intervention_loss)
            self.assertEqual(result["change"], "query")
            self.assertEqual(learner.version, version + 1)
            self.assertEqual(result["pre_version"], version)
            self.assertTrue(torch.equal(predict(previous, moves), before))
            self.assertTrue(torch.equal(old_table, previous.decision.directions))
            changed = (old_table != learner.model.decision.directions).any(1).nonzero().flatten()
            self.assertEqual(changed.tolist(), ["ABCD".index(name)])
            self.assertEqual(check_floors(learner)["violations"], 0)
            self.assertEqual(result["replay_reads"], 4)
            self.assertEqual(result["meter"]["query_solves"], 1)
            held = reveal(self.formal[name])
            correct = (predict(learner.model, held.moves) > 0) == held.labels.bool()
            self.assertGreaterEqual(float(correct.float().mean()), 0.8)

    def test_conflicting_saved_actions_veto_a_query_change(self):
        learner = copy.deepcopy(self.prior)
        moves = self.data["stream"][task_order(DEV).index("D"), 0].reshape(-1, WIDTH)
        pre = predict(learner.model, moves)
        anchors = reveal(moves)
        anchors.labels.copy_(pre > 0)
        learner.anchors = Memory(16, WIDTH)
        for i in range(16):
            learner.anchors.insert(anchors, i)
        learner.floors.copy_(pre.abs() * 0.35)
        old_table = learner.model.decision.directions.clone()
        result = learner.update(reveal(moves), pre, feedback_loss=intervention_loss)
        self.assertEqual(result["trials"], 1)
        self.assertEqual(result["change"], "none")
        self.assertTrue(torch.equal(learner.model.decision.directions, old_table))
        self.assertEqual(check_floors(learner)["violations"], 0)

    def test_failed_gradient_does_not_publish_a_staged_query(self):
        learner = copy.deepcopy(self.prior)
        moves = self.data["stream"][task_order(DEV).index("D"), 0].reshape(-1, WIDTH)
        initial = learner.model
        pre = predict(initial, moves)
        version = learner.version

        def failed_loss(logits, labels):
            raise RuntimeError("interrupted")

        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            learner.update(reveal(moves), pre, feedback_loss=failed_loss)
        self.assertIs(learner.model, initial)
        self.assertEqual(learner.version, version)
        self.assertTrue(torch.equal(pre, predict(learner.model, moves)))


if __name__ == "__main__":
    unittest.main()
