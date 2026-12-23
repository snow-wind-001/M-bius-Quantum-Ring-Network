"""Check the Go21 semantic holdout and order intervention directly on legal Go histories."""

import unittest

import torch

from mqr.studies.go19_roles import WIDTH
from mqr.studies.go20_ring import RoutedRingStudent
from mqr.studies.go21_stream import (
    DEV,
    SEEDS,
    answer,
    make_data,
    reveal,
    swap_order,
    task_order,
    trainable,
    truth,
    verify_data,
)


class Go21StreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.data, cls.formal, cls.starts, cls.manifest = make_data(DEV)

    def test_replayed_splits_and_semantic_coverage(self):
        stats = verify_data(DEV, self.data, self.formal, self.starts)
        self.assertEqual(stats["checked_quartets"], 528)
        self.assertEqual(stats["order_pairs"], 128)
        self.assertEqual(stats["order_flip_pairs"], 64)
        self.assertGreater(stats["first_event_move_5"], 0)
        self.assertGreater(stats["first_event_move_6"], 0)
        hashes = [h for layouts in self.manifest.values() for h in layouts]
        self.assertEqual(len(hashes), stats["mapped_layouts"])
        self.assertEqual(len(set(hashes)), len(hashes))
        for split in ("train_semantics", "sealed_semantics"):
            for left, right in ((0, 1), (0, 2), (1, 2)):
                self.assertEqual(len({(v[left], v[right]) for v in stats[split]}), 4)
        self.assertEqual(sum(task_order(s).index("D") == 2 for s in SEEDS), len(SEEDS) // 2)

    def test_order_swap_preserves_local_clocks_but_changes_target(self):
        rows = self.formal["C"].reshape(-1, WIDTH)
        swapped = swap_order(rows)
        torch.testing.assert_close(swap_order(swapped), rows)
        self.assertEqual(int((reveal(rows).labels != reveal(swapped).labels).sum()), 64)
        model = RoutedRingStudent(DEV)
        model.dispatch.fill_(model.allocate_slot())
        with torch.no_grad():
            model.edges[0].bias.fill_(0.3)
            torch.testing.assert_close(model(rows), model(swapped), rtol=0, atol=0)
        for task in "ABD":
            panel = self.formal[task]
            self.assertTrue(torch.equal(reveal(panel).labels, reveal(swap_order(panel)).labels))

    def test_teaching_pairs_and_paid_feedback_filter(self):
        windows = self.data["stream"]
        y = reveal(windows).labels.reshape(-1, 2, 2, 2, 2)
        self.assertTrue(torch.equal(y[:, 0], y[:, 1]))
        self.assertTrue(torch.equal(y[:, :, 0], 1 - y[:, :, 1]))
        self.assertTrue(torch.equal(y[..., 0, :], 1 - y[..., 1, :]))
        self.assertTrue(torch.equal(y[..., 0], y[..., 1]))
        self.assertTrue(all(trainable(row) for row in windows.reshape(-1, WIDTH).tolist()))
        self.assertFalse(any(trainable(row) for row in swap_order(windows).reshape(-1, WIDTH).tolist()))
        self.assertFalse(any(trainable(row) for row in self.formal["D"].reshape(-1, WIDTH).tolist()))
        self.assertEqual([trainable(row) for row in self.starts], [True, True, False, False] * 2)

    def test_live_pass_is_not_an_event_or_a_late_lower_half_cue(self):
        row = self.formal["D"][0, 0, 0].tolist()
        row[-1] = 100
        self.assertEqual(answer(row), truth(row))
        row[4:] = [100] * 10
        self.assertIsNone(answer(row))
        self.assertIsNone(truth(row))
        self.assertFalse(trainable(row))
        with self.assertRaises(ValueError):
            reveal(torch.tensor([row]))


if __name__ == "__main__":
    unittest.main()
