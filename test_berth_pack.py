"""Offline tests for the E37 six-write retirement contract."""
from __future__ import annotations

import unittest
import weakref
from unittest.mock import patch

import numpy as np

from mqr.studies.berth_pack import (
    Audited, BLOCK, BOUNDARY, Counted, Packed, PATTERNS, certified, restore,
)
from mqr.studies.cove_pack import BYTES, thaw
from mqr.studies.cove_student import BASIS, COLUMNS, RATIOS, UNIFORM, WIDTH, votes


def teach(actor: Packed | Audited, i: int, n: int = 2) -> np.ndarray:
    q = actor.begin(('slot', (i, '测试')), i % 3, i % 6)
    x = np.zeros(12)
    x[q.axis] = 1
    for _ in range(n):
        q.request(x)
        q.settle(True)
    actor.seal()
    return q.w


class TestBerthPack(unittest.TestCase):
    def test_all_single_lag_votes_covered(self):
        self.assertEqual([len(p) for p in PATTERNS], [47, 3, 47])
        for board, pattern in zip((-1,0,1), PATTERNS):
            superset = {row.tobytes() for row in pattern}
            x = np.zeros((3*len(RATIOS), 12))
            x[:, 0] = board * np.repeat(RATIOS, 3) / 2
            x[:, 6:] = np.tile([-3,0,3,3,0,-3], (len(x),1))
            x[:, 0] *= np.tile([1., .998, 1.002], len(RATIOS))
            h = votes(x, 0)
            for row in h.transpose(0,3,1,2).reshape(-1,52):
                self.assertIn(row.tobytes(), superset)

    def test_half_is_distinct_from_the_rounded_decision_boundary(self):
        w = np.zeros(WIDTH)
        w[0], w[12] = .5, .5
        self.assertTrue(certified(w, 0))
        self.assertFalse(certified(w, 0, visits=0))
        w[0], w[12] = BOUNDARY, 1-BOUNDARY
        self.assertFalse(certified(w, 0))
        self.assertFalse(certified(w, 2.e-11))

    def test_transfer_rounding_gate_is_independent(self):
        # An evidence change smaller than 1e-11 may still change the next prior.
        s = Packed()
        s.cache.shadow = [bytes(BYTES)]*6
        s.cache.axes = [0]*6
        packet = np.zeros(COLUMNS)
        packet[0] = 1.
        packet[WIDTH] = -.5000000005 - 1.e-12
        s.cache.hot = np.outer(BASIS.sum(0), packet)
        candidate = packet.copy()
        candidate[WIDTH] += 2.e-12
        with patch('mqr.studies.berth_pack.thaw', return_value=(0, candidate)):
            self.assertEqual(s.cache.check(), 'transfer')
        with patch('mqr.studies.berth_pack.thaw', return_value=(0, packet)):
            self.assertEqual(s.cache.check(), 'retired')

    def test_no_false_accepts_when_a_pattern_can_flip(self):
        # Construct a legal voting pattern and put the old mass at the boundary.
        rng = np.random.default_rng(3788)
        for case in range(30):
            x = rng.integers(-3, 4, (1,12)).astype(float)
            h = votes(x,case%6).ravel()
            self.assertTrue(h.any() and (~h).any())
            w = rng.uniform(.01, 1, WIDTH)
            w[h] *= (BOUNDARY-2.e-12)/w[h].sum()
            w[~h] *= (1-BOUNDARY+2.e-12)/w[~h].sum()
            self.assertFalse(certified(w, 8.e-12))

    def test_paid_only_and_bit_limit(self):
        l = Counted(1, 3, UNIFORM, False)
        x = np.arange(12, dtype=float)
        l.request(x)
        l.settle(None)
        self.assertEqual(l.n, 0)
        self.assertIsNone(l.candidate())
        for i in range(32):
            l.request(x)
            l.settle(False)
        self.assertEqual(l.count.max(), 32)
        b = l.candidate()
        self.assertEqual(len(b), BYTES)
        self.assertEqual(BYTES, 3+104+234)
        np.testing.assert_allclose(thaw(b)[1], l.packet(), rtol=0, atol=1.e-11)
        l.request(x)
        l.settle(True)
        self.assertIsNone(l.candidate())

    def test_release_and_restore(self):
        for s in (Packed(), Audited(), Packed('fresh'), Packed('pool')):
            first = teach(s, 0)
            for i in range(1,5):
                teach(s, i)
            self.assertEqual(s.cache.nbytes, BLOCK+5*(BYTES+1))
            s = restore(s.checkpoint())
            ref = weakref.ref(s.cache.hot)
            teach(s, 5)
            self.assertIsNone(ref())
            self.assertIsNone(s.cache.hot)
            self.assertEqual(s.cache.last, 'retired')
            self.assertIsInstance(s.cache.pages[0], bytes)
            self.assertEqual(s.cache.nbytes, 6*BYTES)
            for i in range(6,24):
                s = restore(s.checkpoint())
                teach(s, i)
                self.assertLess(np.linalg.norm(first-s.recall(('slot',(0,'测试'))), 1), 1.e-11)
            self.assertEqual(s.cache.nbytes, 24*BYTES)
            self.assertEqual(len(s.cache.pages), 4)

    def test_all_or_nothing(self):
        for reason in ('overflow','format','address','posterior','boundary','disabled'):
            s = Packed(compress=reason!='disabled', visits=0 if reason=='boundary' else 8192)
            first = teach(s, 0, 33 if reason=='overflow' else 2)
            for i in range(1,5):
                teach(s, i)
            if reason == 'format':
                s.cache.shadow[0] = b''
            elif reason == 'address':
                s.cache.shadow[0] = b'\x04' + s.cache.shadow[0][1:]
            elif reason == 'posterior':
                s.cache.shadow[0] = bytes([0,4]) + s.cache.shadow[0][2:]
            teach(s, 5)
            self.assertEqual(s.cache.last, reason)
            self.assertEqual(s.cache.nbytes, BLOCK)
            self.assertIsInstance(s.cache.pages[0], np.ndarray)
            s = restore(s.checkpoint())
            for i in range(6,12):
                teach(s, i)
            self.assertLess(np.linalg.norm(first-s.recall(('slot',(0,'测试'))), 1), 1.e-11)
            self.assertEqual(len(s.cache.pages), 2)

    def test_no_pending_and_intact_snapshot(self):
        s = Packed()
        l = s.begin((1,), 0, 0)
        l.request(np.zeros(12))
        with self.assertRaises(ValueError):
            s.seal()
        with self.assertRaises(ValueError):
            s.checkpoint()
        l.settle(None)
        s.seal()
        self.assertFalse(s.index)
        self.assertEqual(s.nbytes, 0)
        teach(s, 1)
        data = s.checkpoint()
        with self.assertRaises(ValueError):
            restore(data[:-1])
        with self.assertRaises(ValueError):
            restore(data[:-1] + bytes([data[-1]^1]))
        self.assertEqual(restore(data).checkpoint(), data)
        np.testing.assert_allclose(BASIS @ BASIS.T, np.eye(6), atol=1.e-14)


if __name__ == '__main__':
    unittest.main()
