"""E10 dense and byte-compiled encoders tested without any pretrained files."""
from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from experiments.orbit_arena import draw
from mqr.studies.compose_student import Student
from mqr.studies.factor_student import Book
from mqr.studies.orbit_state import Encoder
from mqr.studies.relay_student import phase_states
from test_compose_coach import EVENT, MOVES
from test_compose_student import BITS, QUERIES, trained


def full_width() -> Book:
    """Fit four actual 32-dimensional old readouts on the signed synthetic cube."""
    hidden = np.zeros((16, 2, 32), dtype=np.float64)
    hidden[:, :, :2] = BITS.reshape(16, 2, 2)
    base = Student(width=32, seed=1093)
    states = {k: hidden for k in base.search.gates}
    for i in range(4):
        base.begin()
        for _ in range(4 if i == 0 else 2):
            action = base.predict(states, QUERIES[i])
            mask = base.request(states)
            base.observe(states, QUERIES[i], np.where(mask, BITS[:, i], 0), action)
        if base.publish()["operation"] != "linear":
            raise AssertionError("Could not fit the test fixture")
    return Book(base)


class OrbitStateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.book = full_width()
        cls.event = np.random.default_rng(10017).normal(size=(2, 100, 32))
        cls.small = Book(trained(), capacity=2)

    def test_phase_states_exact_for_all_slots_even_delays_and_two_precisions(self) -> None:
        for dtype in (np.float64, np.float32):
            event = self.event.astype(dtype)
            enc = Encoder(self.book, event)
            for delay in range(0, 32, 2):
                moves = draw(10021+delay, delay).moves
                reference = [phase_states(event[np.arange(4) % 2, moves[:, i:i+4]], (4,))[4]
                             for i in (0, 4, 8)]
                for slots in ((0,), (0, 1), (0, 2), (0, 1, 2), (2, 0, 1)):
                    expected = np.zeros((16, 3, 4), dtype=int)
                    for j in slots:
                        expected[:, j] = self.book.bits(reference[j])
                    for compact in (False, True):
                        frame = enc.encode(moves, slots, compact)
                        self.assertEqual(frame.base.dtype, dtype)
                        np.testing.assert_array_equal(frame.base, reference[0])
                        np.testing.assert_array_equal(frame.bits, expected)
                        self.assertEqual(frame.bits.dtype, np.int64)
                        self.assertEqual(frame.dense, 1 if compact else len(slots))
                        k = len(slots) - frame.dense
                        self.assertEqual(frame.packed.shape, (len(moves), k))
                        self.assertEqual(frame.packed.dtype, np.uint8)
                        size = 2*32*event.itemsize*frame.dense+k
                        self.assertEqual(frame.state_bytes, size)
                        self.assertEqual(frame.peak_bytes, size+(3 if k else 0))
                        self.assertEqual(frame.output_bytes, frame.bits.nbytes//16)
                        self.assertEqual(frame.write_bytes, 32*event.itemsize)
                        self.assertGreater(frame.decode_bytes, 8*33**2)
                        self.assertGreaterEqual(frame.decode_shared_bytes, 8*4*33**2)

    def test_twelve_step_truth_cube_is_read_from_the_saved_byte(self) -> None:
        moves = np.column_stack((MOVES, MOVES[::-1], np.roll(MOVES, 3, axis=0)))
        enc = Encoder(self.small, EVENT)
        dense = enc.encode(moves, (0, 1, 2))
        compact = enc.encode(moves, (0, 2, 1), True)
        np.testing.assert_array_equal(compact.bits[:, 0], BITS)
        np.testing.assert_array_equal(compact.packed[:, 0], np.arange(15, -1, -1))
        np.testing.assert_array_equal(compact.packed[:, 1], np.roll(np.arange(16), 3))
        np.testing.assert_array_equal(compact.bits, dense.bits)
        # Force both stored bytes to the same unrelated value. All subsequent
        # extra-slot reads must change, while the dense A state remains intact.
        injected = np.full(16, 10, dtype=np.uint8)
        with patch("mqr.studies.orbit_state._pack", return_value=injected) as pack:
            changed = enc.encode(moves, (0, 1, 2), True)
            self.assertEqual(pack.call_count, 2)
            np.testing.assert_array_equal(changed.bits[:, 1:], np.tile([1, -1, 1, -1], (16, 2, 1)))
            np.testing.assert_array_equal(changed.bits[:, 0], BITS)
            np.testing.assert_array_equal(changed.base, dense.base)
            np.testing.assert_array_equal(enc.encode(moves, (0, 1, 2)).bits, dense.bits)
            self.assertEqual(pack.call_count, 2)

    def test_no_future_writes_or_dependence_on_other_rows(self) -> None:
        enc = Encoder(self.book, self.event)
        short = draw(10701).moves
        long = draw(10701, 30).moves
        swapped = long.copy()
        swapped[:, [8, 10]] = swapped[:, [10, 8]]
        order = np.random.default_rng(14).permutation(16)
        for compact in (False, True):
            frame = enc.encode(short, (0, 1, 2), compact)
            delayed = enc.encode(long, (0, 1, 2), compact)
            np.testing.assert_array_equal(delayed.base, frame.base)
            np.testing.assert_array_equal(delayed.bits, frame.bits)
            np.testing.assert_array_equal(delayed.packed, frame.packed)
            changed = enc.encode(swapped, (0, 1, 2), compact)
            np.testing.assert_array_equal(changed.base, frame.base)
            np.testing.assert_array_equal(changed.bits[:, :2], frame.bits[:, :2])
            mixed = enc.encode(swapped[order], (0, 1, 2), compact)
            np.testing.assert_array_equal(mixed.bits, changed.bits[order])
            for row in (1, 7, 15):
                single = enc.encode(long[row:row+1], (0, 2), compact)
                np.testing.assert_array_equal(single.bits[0, 2], frame.bits[row, 2])
                self.assertFalse(single.bits[0, 1].any())

    def test_unselected_slots_have_no_readouts_and_compact_cost_is_explicit(self) -> None:
        enc = Encoder(self.book, self.event)
        moves = draw(10010, 14).moves
        with (patch.object(self.book, "bits", wraps=self.book.bits) as readout,
              patch.object(enc, "_close", wraps=enc._close) as close):
            one = enc.encode(moves, (0,), True)
            self.assertEqual((readout.call_count, close.call_count), (1, 0))
            self.assertEqual((one.state_bytes, one.peak_bytes), (512, 512))
            self.assertFalse(one.bits[:, 1:].any())
            extra = enc.encode(moves, (0, 2), True)
            self.assertEqual((readout.call_count, close.call_count), (3, 1))
            self.assertEqual((extra.state_bytes, extra.peak_bytes), (513, 516))
            self.assertEqual(close.call_args.args[0].dtype, np.uint8)
            self.assertEqual(close.call_args.args[0].shape, (16, 3))
            all_slots = enc.encode(moves, (0, 1, 2), True)
            self.assertEqual((readout.call_count, close.call_count), (6, 3))
            self.assertEqual((all_slots.state_bytes, all_slots.peak_bytes), (514, 517))
            dense = enc.encode(moves, (0, 1, 2))
            self.assertEqual((readout.call_count, close.call_count), (9, 3))
            self.assertEqual((dense.state_bytes, dense.peak_bytes), (1536, 1536))
            self.assertGreater(all_slots.decode_bytes, dense.decode_bytes)
            self.assertEqual(all_slots.decode_shared_bytes, dense.decode_shared_bytes)

    def test_signs_at_zero_and_defensive_input_checks(self) -> None:
        moves = draw(11551, 2).moves
        zeros = np.zeros_like(self.event)
        enc = Encoder(self.book, zeros)
        zeros[:] = np.nan
        empty = enc.encode(moves, (0, 1, 2), True)
        self.assertFalse(empty.base.any())
        np.testing.assert_array_equal(empty.bits, enc.encode(moves, (0, 1, 2)).bits)
        for event in (self.event.astype(int), self.event[:, :-1], self.event[:, :, :16],
                      self.event*np.nan):
            with self.assertRaises(ValueError):
                Encoder(self.book, event)
        for history in (moves[:0], moves[:, :10], moves[:, :13], moves.astype(float), moves[0],
                        np.full_like(moves, 100), np.full_like(moves, -1)):
            with self.assertRaises(ValueError):
                enc.encode(history, (0,))
        for group in ((), [0], (1, 2), (0, 0), (0, True), (0, 3), (0, -1), (0, 1.)):
            with self.assertRaises(ValueError):
                enc.encode(moves, group)
        with self.assertRaises(ValueError):
            enc.encode(moves, (0,), compact=1)


if __name__ == "__main__":
    unittest.main()
