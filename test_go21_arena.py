"""End-to-end checks of the paid and frozen Go21 match protocols."""

import copy
import unittest

import torch

from mqr.studies.go19_roles import Boards, WIDTH
from mqr.studies.go20_stream import SEALED, TRAIN
from mqr.studies.go21_arena import arena, verify_arena
from mqr.studies.go21_ring import QueryLearner, QueryStudent


class ArenaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        seed = 601
        boards = Boards(seed)
        cls.starts = [
            boards.quartet(mapping, 0, 0, (0, i % 2), "arena")[i].tolist()
            for i, mapping in enumerate((TRAIN[0], TRAIN[1], SEALED[2]))
        ]
        cls.student = QueryLearner(seed, "single", model=QueryStudent(seed), history_steps=WIDTH)
        cls.live = arena(cls.student, cls.starts, live=True)
        cls.frozen = arena(cls.student, cls.starts, live=False)

    def test_paired_games_and_no_feedback_to_sealed_openings(self):
        live = verify_arena(self.starts, self.live, live=True)
        frozen = verify_arena(self.starts, self.frozen, live=False)
        self.assertEqual((live["games"], live["feedback"], live["updates"]), (6, 16, 1))
        self.assertEqual((frozen["games"], frozen["feedback"], frozen["updates"]), (6, 0, 0))
        self.assertTrue(0 < live["sealed_semantic_count"] < live["answer_count"])
        self.assertLessEqual(live["sealed_semantic_hits"], live["sealed_semantic_count"])
        self.assertEqual([g["feedback"] for g in self.live["series"]["games"]], [4, 4, 4, 4, 0, 0])
        self.assertEqual((self.student.version, self.student.windows, len(self.student.replay)), (0, 0, 0))
        for live_game, frozen_game in zip(
            self.live["series"]["games"][:3], self.frozen["series"]["games"][:3]
        ):
            self.assertEqual(live_game["moves"], frozen_game["moves"])

    def test_audit_rejects_modified_rule_answer_and_update(self):
        bad_label = copy.deepcopy(self.live)
        decision = bad_label["series"]["games"][0]["decisions"][0]
        decision[5] = 1 - decision[5]
        with self.assertRaises(AssertionError):
            verify_arena(self.starts, bad_label, live=True)
        bad_version = copy.deepcopy(self.live)
        bad_version["series"]["updates"][0]["accepted"] = False
        with self.assertRaises(AssertionError):
            verify_arena(self.starts, bad_version, live=True)


if __name__ == "__main__":
    unittest.main()
