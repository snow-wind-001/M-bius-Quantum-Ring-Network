"""Offline E11 comparisons with the frozen E10 path and exact phase recurrence."""
from __future__ import annotations

from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from experiments.stride_arena import draw
from mqr.studies.orbit_state import Encoder as OrbitEncoder, Frame as OrbitFrame
from mqr.studies.orbit_student import Orbit
from mqr.studies.relay_student import phase_states
from mqr.studies.stride_state import Encoder
from mqr.studies.weave_named import Named
from test_compose_student import QUERIES
from test_orbit_state import full_width


class StrideStateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.book = full_width()
        cls.book.base.search.selected = 4
        cls.parent = Orbit(Named(cls.book, 9453), "compact")
        cls.parent.stored = {0, 1, 2}
        cls.event = np.random.default_rng(11115).normal(size=(2, 100, 32))

    def test_five_blocks_all_delays_exact_old_path_and_optional_gates(self) -> None:
        for dtype in (np.float64, np.float32):
            event = self.event.astype(dtype)
            enc = Encoder(self.parent, event)
            previous = OrbitEncoder(self.book, event)
            for delay in range(0, 25, 2):
                moves = draw(11235+delay, delay).moves
                old = previous.encode(moves, (0, 1, 2), compact=True)
                states = [phase_states(event[np.arange(4) % 2, moves[:, t:t+4]], (4,))[4]
                          for t in range(0, 20, 4)]
                for slots in ((0, 1, 2), (0, 1, 2, 3), (4, 1, 2, 0), (0, 1, 2, 3, 4)):
                    frame = enc.encode(moves, slots)
                    self.assertIsInstance(frame.old, OrbitFrame)
                    self.assertIs(frame.base, frame.old.base)
                    np.testing.assert_array_equal(frame.old.packed, old.packed)
                    np.testing.assert_array_equal(frame.old.bits, old.bits)
                    np.testing.assert_array_equal(frame.base, states[0])
                    self.assertEqual(frame.bits.shape, (32, 5, 4))
                    self.assertEqual(frame.bits.dtype, np.int64)
                    for k in range(5):
                        expected = self.book.bits(states[k]) if k in slots else np.zeros((32, 4))
                        np.testing.assert_array_equal(frame.bits[:, k], expected)
                    self.assertEqual(frame.dense, len(slots)-2)
                    self.assertEqual(frame.state_bytes, 64*event.itemsize*frame.dense+2)
                    self.assertEqual(frame.peak_bytes, frame.state_bytes+3)
                    self.assertEqual(frame.output_bytes, 256)
                    self.assertEqual(frame.write_bytes, 32*event.itemsize)
                    self.assertEqual(frame.decode_bytes, old.decode_bytes)
                    self.assertEqual(frame.decode_shared_bytes, old.decode_shared_bytes)

    def test_clock_direction_and_no_suffix_or_cross_row_information(self) -> None:
        enc = Encoder(self.parent, self.event)
        moves = draw(11381, 24).moves
        frame = enc.encode(moves)
        truncated = enc.encode(moves[:, :20])
        np.testing.assert_array_equal(frame.bits, truncated.bits)
        np.testing.assert_array_equal(frame.old.packed, truncated.old.packed)
        changed = moves.copy()
        changed[:, [16, 18]] = changed[:, [18, 16]]
        revision = enc.encode(changed)
        np.testing.assert_array_equal(frame.bits[:, :4], revision.bits[:, :4])
        self.assertTrue(np.any(frame.bits[:, 4] != revision.bits[:, 4]))
        order = np.random.default_rng(11381).permutation(32)
        np.testing.assert_array_equal(enc.encode(moves[order]).bits, frame.bits[order])
        np.testing.assert_array_equal(enc.encode(moves[17:18]).bits[0], frame.bits[17])
        for q in QUERIES[:4]:
            expected = self.parent.respond(truncated.old, q, "")
            np.testing.assert_array_equal(self.parent.respond(revision.old, q, ""), expected)

    def test_omitted_slots_never_decoded_and_costs_include_standby(self) -> None:
        enc = Encoder(self.parent, self.event)
        moves = draw(11301).moves
        with patch.object(self.book, "bits", wraps=self.book.bits) as bits:
            old = enc.encode(moves, (0, 1, 2))
            self.assertEqual(bits.call_count, 3)
            self.assertEqual((old.state_bytes, old.peak_bytes), (514, 517))
            one = enc.encode(moves, (0, 1, 2, 4))
            self.assertEqual(bits.call_count, 7)
            self.assertEqual((one.state_bytes, one.peak_bytes), (1026, 1029))
            self.assertFalse(one.bits[:, 3].any())
            both = enc.encode(moves)
            self.assertEqual(bits.call_count, 12)
            self.assertEqual((both.state_bytes, both.peak_bytes), (1538, 1541))
        self.assertIs(enc.event, enc.old.event)
        self.assertFalse(enc.event.flags.writeable)

    def test_invalid_predecessors_bad_histories_and_missing_old_slots(self) -> None:
        parent = deepcopy(self.parent)
        parent.folded = False
        with self.assertRaises(ValueError):
            Encoder(parent, self.event)
        parent.folded = True
        parent.stored.remove(2)
        with self.assertRaises(ValueError):
            Encoder(parent, self.event)
        with self.assertRaises(ValueError):
            Encoder(self.parent, self.event[:, :, :30])
        enc = Encoder(self.parent, self.event)
        moves = draw(11301, 2).moves
        for bad in (moves[:0], moves[0], moves[:, :18], moves[:, :21], moves.astype(float)):
            with self.assertRaises(ValueError):
                enc.encode(bad)
        for i in (0, 12, 17, 21):
            bad = moves.copy()
            bad[0, i] = 100
            with self.assertRaises(ValueError):
                enc.encode(bad, (0, 1, 2))
        for slots in ([0, 1, 2], (0, 1), (1, 2, 3), (0, 1, 2, 2), (0, 1, 2, True),
                      (0, 1, 2, 4.), (0, 1, 2, 5), (0, 1, 2, -2)):
            with self.assertRaises(ValueError):
                enc.encode(moves, slots)


if __name__ == "__main__":
    unittest.main()
