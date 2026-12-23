"""Legal long-history quartets, timing separation and counterfactual isolation."""

import unittest

import torch

from mqr.studies.go22_stream import CELLS, WIDTH, decode, make_batch, verify


class LongHistoryTests(unittest.TestCase):
    def test_public_decode_and_held_out_times(self):
        orders = []
        layouts = []
        for held in (False, True):
            batch = make_batch(112, 128, sealed=held)
            self.assertEqual(batch.shape, (128, WIDTH))
            self.assertEqual(batch.dtype, torch.long)
            self.assertTrue(torch.equal(batch, make_batch(112, 128, sealed=held)))
            audit = verify(batch, sealed=held)
            self.assertEqual(audit["quartets"], 32)
            self.assertLess(audit["min_delay"], audit["max_delay"])
            layouts.extend(audit["layouts"])
            bits, times = decode(batch)
            self.assertEqual(bits.dtype, torch.float32)
            self.assertEqual(times.dtype, torch.long)
            self.assertEqual(times.shape, (128, 2, 6))
            self.assertTrue((times[:, :, 1:] > times[:, :, :-1]).all())
            self.assertTrue((times.view(32, 4, 2, 6) == times[::4, None]).all())
            orders.append({tuple(t) for t in times[:, 0].tolist()})
            pairs = torch.stack((bits[:, 0, 1], bits[:, 1, 4]), dim=1)
            self.assertEqual(pairs.tolist(), [list(cell) for cell in CELLS] * 32)
        self.assertTrue(orders[0].isdisjoint(orders[1]))
        self.assertEqual(len(set(layouts)), len(layouts))

    def test_first_and_last_visits_within_one_address(self):
        targets = ((1, 5), (1, 0))
        batch = make_batch(551, 64, targets=targets)
        audit = verify(batch, targets, sealed=False)
        self.assertEqual((audit["min_delay"], audit["max_delay"]), (11, 55))
        bits, _ = decode(batch.to(torch.uint8))
        for i, cell in enumerate(CELLS):
            changed = (bits[i::4] != bits[::4]).sum((1, 2))
            self.assertTrue((changed == cell.count(1)).all())
            self.assertTrue((bits[i::4, 1, [5, 0]] == torch.tensor(cell)).all())

    def test_counterfactual_and_split_audit_rejects_tampering(self):
        batch = make_batch(831, 8)
        with self.assertRaises(AssertionError):
            verify(batch, sealed=True)
        with self.assertRaises(AssertionError):
            verify(torch.cat([batch, batch]))
        # Reordering same-colour distractor moves preserves the position and
        # legal mask. The independent intervention check must still fail.
        batch[3, [49, 51]] = batch[3, [51, 49]]
        with self.assertRaises(AssertionError):
            verify(batch)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            make_batch(13, 7)
        for targets in (((1, 1), (1, 1)), ((0, 6), (1, 2)), ((-1, 2), (1, 4))):
            with self.assertRaises(ValueError):
                make_batch(13, 8, targets=targets)
        batch = make_batch(13, 8)
        with self.assertRaises(ValueError):
            decode(batch[:, :-1])
        batch[0, 0] = 100
        with self.assertRaises(ValueError):
            decode(batch)
        batch[0, :48:4] = 0
        with self.assertRaises(ValueError):
            decode(batch)


if __name__ == "__main__":
    unittest.main()
