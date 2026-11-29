"""Critical checks for quartet supervision, public binding, and conditional growth."""

import copy
import unittest

import torch

from mqr.studies.go19_learning import RoleStudent, growth_decision, measures, paired_loss, qualification
from mqr.studies.go19_roles import (
    ADMIT,
    CELLS,
    IDENTITY,
    QUALIFY,
    SEALED,
    TRAIN,
    WIDTH,
    Boards,
    answer,
    teaching_windows,
)


class RoleInterventionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_unseen_bijections_and_opposite_actions_on_one_board(self):
        self.assertEqual(len(set(TRAIN + QUALIFY + ADMIT + SEALED)), 24)
        for part in (TRAIN, QUALIFY, ADMIT, SEALED):
            for role in range(4):
                self.assertEqual({m[role] for m in part}, set(range(4)))
        rows = Boards(8101).quartet(SEALED[2], 1, 1, (1, 0), "test")
        self.assertEqual([answer(x) for x in rows.tolist()], [1, 1, 0, 0])
        self.assertEqual(len({tuple(sorted(x)) for x in rows.tolist()}), 1)
        self.assertEqual(int((rows[0] != rows[1]).sum()), 2)
        self.assertEqual(int((rows[0] != rows[2]).sum()), 2)

    def test_scatter_preserves_every_labelled_history(self):
        rows = torch.arange(4 * 4 * 4 * WIDTH).reshape(4, 4, 4, WIDTH)
        a, b = [teaching_windows(rows, grouped) for grouped in (True, False)]
        self.assertEqual(set(a[:, :, 0].flatten().tolist()), set(b[:, :, 0].flatten().tolist()))
        for window in b:
            self.assertEqual(len(set((window[:, 0] // (4 * WIDTH)).tolist())), 16)

    def test_constant_answers_fail_and_signed_pair_loss_rewards_the_correct_contrast(self):
        y = torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0])
        constant = measures(torch.zeros_like(y), y)
        self.assertEqual(
            (constant["irrelevant_changes"], constant["invariant"], constant["flip"]), (0.0, 0.5, 0.0)
        )
        correct = (2 * y - 1) * 3
        self.assertLess(paired_loss(correct, y), paired_loss(-correct, y))
        self.assertEqual(measures(correct, y)["all_four"], 1)

    def test_binding_exact_position_sum_and_equal_readout_budget(self):
        boards = Boards(8101)
        plain = RoleStudent(8101, "single", aligned=False)
        bound = copy.deepcopy(plain)
        bound.aligned = True
        old = boards.quartet(IDENTITY, 0, 0, (0, 0), "old")
        self.assertTrue(torch.equal(plain(old), bound(old)))
        fresh = boards.quartet(SEALED[0], 1, 0, (0, 1), "fresh")
        coupled = RoleStudent(8101, "coupled", aligned=True, conditional=True)
        self.assertTrue(torch.allclose(coupled(fresh), coupled(fresh, full_positions=True), atol=1e-6))
        factor = RoleStudent(8101, "single", aligned=True, conditional=True)
        self.assertEqual(
            plain.structural_bytes()["allocated_params"], factor.structural_bytes()["allocated_params"]
        )
        self.assertEqual(sum(p.numel() for p in factor.decision.parameters()), 817)
        # The per-example prediction is independent of sibling intervention rows.
        self.assertTrue(
            torch.allclose(factor(fresh), torch.cat([factor(row[None]) for row in fresh]), atol=1e-6)
        )

    def test_growing_must_improve_both_kinds_of_pairs(self):
        s = dict(loss=0.4, hits=52, invariant=0.8, flip=0.8, invariant_hits=26, flip_hits=26)
        g = dict(loss=0.35, hits=54, invariant=0.85, flip=0.85, invariant_hits=28, flip_hits=28)
        p = dict(start=dict(loss=0.5), stay=s, grow=g)
        old = {k: dict(accuracy=1.0) for k in ("stay", "grow", "prior")}
        floors = {k: dict(count=16, violations=0) for k in ("stay", "grow")}
        m = dict(first=copy.deepcopy(p), confirm=copy.deepcopy(p), old=old)
        self.assertTrue(growth_decision(m, floors)["publish"])
        for k in ("first", "confirm"):
            m[k]["grow"]["flip_hits"] = 26
        self.assertFalse(growth_decision(m, floors)["publish"])
        v = {"single": dict(invariant=0.9, flip=0.9, maps={"1230": dict(invariant=0.74, flip=1.0)})}
        self.assertFalse(
            qualification(v, dict(single=old["stay"], prior=old["prior"]), floors["stay"])["passed"]
        )


if __name__ == "__main__":
    unittest.main()
