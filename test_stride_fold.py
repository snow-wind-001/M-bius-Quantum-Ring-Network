"""Offline streamed E11 compilation, refusal, and owner-isolated state checks."""
from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np

from experiments.stride_arena import draw
from experiments.stride_fold import FaultEncoder
from mqr.studies.orbit_student import Orbit
from mqr.studies.stride_coach import Coach
from mqr.studies.stride_fold import ALL, GuardedEncoder, compare, install
from mqr.studies.stride_language import bodies
from mqr.studies.stride_state import Encoder
from mqr.studies.stride_student import products
from mqr.studies.weave_named import Named
from test_orbit_coach import render
from test_orbit_state import full_width
from test_orbit_student import Q


class StrideFoldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        book = full_width()
        book.base.search.selected = 4
        cls.parent = Orbit(Named(book, 9311), 'compact')
        cls.parent.stored = {0, 1, 2}
        cls.event = np.random.default_rng(11991).normal(size=(2, 100, 32))
        cls.p = [draw(11991, 2).moves]
        cls.q = [draw(11992, 10).moves]
        cls.moves = draw(11993, 24).moves

    def test_stream_one_tick_at_a_time_discard_input_no_history_retained(self) -> None:
        model = GuardedEncoder(self.parent, self.event)
        with self.assertRaises(RuntimeError):
            model.stream(32)
        result = model.verify(self.p, self.q)
        self.assertTrue(result['folded'])
        self.assertEqual((result['rows'], result['changed']), (64, 0))
        base = Encoder(self.parent, self.event).encode(self.moves)
        stream = model.stream(32)
        for i, tick in enumerate(self.moves.T):
            current = tick.copy()
            stream.push(current)
            current.fill(0)
            self.assertEqual(stream.resident_bytes, 519 if i < 19 else 516)
            arrays = [v for v in vars(stream).values() if isinstance(v, np.ndarray)]
            self.assertEqual(sum(x.nbytes for x in arrays), 32*stream.resident_bytes)
            self.assertFalse(any(np.shares_memory(x, current) for x in arrays))
            if i < 19:
                self.assertEqual(stream._past.shape, (32, 3))
                if i % 4 == 3:
                    self.assertFalse(stream._past.any())
            else:
                self.assertIsNone(stream._past)
        decoded = stream.finish()
        self.assertEqual(compare(base, decoded)['changed'], 0)
        self.assertEqual(decoded.extra.nbytes, 64)
        self.assertEqual(decoded.extra.shape, (32, 2))
        self.assertEqual(decoded.extra.dtype, np.uint8)
        self.assertTrue((decoded.extra < 16).all())
        self.assertEqual((base.dense, decoded.dense), (3, 1))
        self.assertEqual((base.state_bytes, decoded.state_bytes), (1538, 516))
        self.assertEqual((base.peak_bytes, decoded.peak_bytes), (1541, 519))
        self.assertEqual((base.decode_bytes, base.output_bytes),
                         (decoded.decode_bytes, decoded.output_bytes))
        with self.assertRaises(RuntimeError):
            stream.push(tick)
        with self.assertRaises(RuntimeError):
            stream.finish()

    def test_optional_slots_and_dtype_compatible_with_original_encoder(self) -> None:
        for dtype in (np.float64, np.float32):
            event = self.event.astype(dtype)
            model = GuardedEncoder(self.parent, event)
            original = Encoder(self.parent, event)
            self.assertTrue(model.verify(self.p, self.q)['folded'])
            for slots in ((0,1,2), (4,2,1,0), (0,1,2,3), ALL):
                for x in (self.moves, self.moves[::-1, :20], self.moves[2:3]):
                    full = original.encode(x, slots)
                    frame = model.encode(x, slots)
                    self.assertEqual(frame.extra.shape, (len(x), len(slots)-3))
                    self.assertEqual(frame.state_bytes, 64*event.itemsize+len(slots)-1)
                    self.assertEqual(compare(full, frame)['changed'], 0)
                    np.testing.assert_array_equal(products(full.bits), products(frame.bits))
                    np.testing.assert_array_equal(full.old.packed, frame.old.packed)
                    for q in Q[:4]:
                        np.testing.assert_array_equal(self.parent.respond(full.old, q, ''),
                                                      self.parent.respond(frame.old, q, ''))
            model.disable()
            self.assertEqual(model.encode(self.moves).dense, 3)

    def test_bad_layout_or_signature_never_admitted(self) -> None:
        model = GuardedEncoder(self.parent, self.event)
        model.verify(self.p, self.q)
        for a,b in (([], self.q), (self.p, []), (self.p, [self.p[0][::-1, :20]])):
            with self.assertRaises(ValueError):
                model.verify(a, b)
            self.assertFalse(model.folded)
        bad = FaultEncoder(self.parent, self.event)
        outcome = bad.verify(self.p, self.q)
        self.assertFalse(outcome['folded'])
        self.assertEqual(outcome['changed'], 2)
        for section in ('witness', 'check'):
            self.assertEqual(outcome[section]['extra_signs'], 1)
            self.assertEqual(outcome[section]['products'], 16)
        self.assertEqual(bad.encode(self.moves).dense, 3)
        np.testing.assert_array_equal(bad.encode(self.moves).bits, model.encode(self.moves).bits)

    def test_invalid_ticks_and_partial_stream_do_not_commit(self) -> None:
        model = GuardedEncoder(self.parent, self.event)
        model.verify(self.p, self.q)
        for bad in ((0,1), (0,1,2,2), (0,1,2,5), (0,1,2,False)):
            with self.assertRaises(ValueError):
                model.stream(32, bad)
        stream = model.stream(32)
        for wrong in (np.zeros(32), np.full(32, 100), np.zeros(31, int)):
            with self.assertRaises(ValueError):
                stream.push(wrong)
        for v in self.moves[:, :19].T:
            stream.push(v)
        with self.assertRaises(RuntimeError):
            stream.finish()
        stream.push(self.moves[:, 19])
        np.testing.assert_array_equal(stream.finish().bits, model.encode(self.moves).bits)

    def test_coach_switch_requires_settled_window_and_preserves_ledger(self) -> None:
        c = Coach(self.parent, 'a'*64, self.event, 'factor')
        original = c.status()
        w = c.student.w.copy()
        c.observe(self.moves.tolist(), teach=True)
        with self.assertRaises(RuntimeError):
            install(c, self.p, self.q)
        out = c.ask(bodies('T', 0, 1), Q[4], render)
        with self.assertRaises(RuntimeError):
            install(c, self.p, self.q)
        c.feedback(out['commitment'], [True, False])
        saved = c.status()
        self.assertEqual(saved['paid'], original['paid']+2)
        self.assertTrue(install(c, self.p, self.q)['folded'])
        self.assertEqual(c.status(), dict(saved, compact=True))
        np.testing.assert_array_equal(c.student.w, w)
        status = c.observe(self.moves.tolist(), teach=True)
        self.assertEqual((status['rings'], status['retained']), (1, 516))
        out = c.ask(bodies('T', 0, 1), Q[4], render)
        self.assertEqual(c.feedback(out['commitment'], [True, False])['window'], 2)
        with self.assertRaises(ValueError):
            install(c, self.p, self.p)
        self.assertFalse(c.status()['compact'])

    def test_archive_controls_if_present(self) -> None:
        path = Path(__file__).resolve().parent/'analysis/results/stride_fold.json'
        if not path.exists():
            self.skipTest('Optional real cohort report absent')
        run = json.loads(path.read_text())
        self.assertEqual([d['source'] for d in run['data']], list(range(9301, 9333)))
        self.assertEqual(len({d['layouts'] for d in run['data']}), 32)
        self.assertEqual(run['summary']['products'], 32*40*32*160)
        for d in run['data']:
            self.assertTrue(d['gate']['folded'] and d['fallback'])
            self.assertFalse(d['fault']['folded'])
            self.assertEqual((d['gate']['rows'], d['service']['rows']), (1024, 256))
            self.assertEqual((d['gate']['changed'], d['service']['changed']), (0, 0))
            self.assertEqual(d['fault']['changed'], 2)


if __name__ == '__main__':
    unittest.main()
