"""Offline acceptance, exactness, recovery, stale-ticket and write-failure tests for E38."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import weakref

import numpy as np

from experiments.estuary38_store import transact
from mqr.studies.berth_student import D, Field
from mqr.studies import estuary38_store as storage
from mqr.studies.estuary38_store import (
    BLOCK_BYTES, Dormant, StoredField, commit, dumps, loads, read,
)

# Public E37 student 37101, keep, first paid decision.
WORDS = ('倒回八步来看', '只平均对角线方向紧挨着的点')
MOVES = [61,60,3,95,86,38,81,21,0,50,68,98,67,92,31,96]
POINTS = [20,91,62,7,29,37,42,77,76,34,6,13,80,69,57,66]
RANKS = [1,14,12,6,0,4,2,11,10,9,8,13,15,5,3,7]


def same(a: np.ndarray, b: np.ndarray) -> bool:
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes()==b.tobytes()


class TestEstuaryStore(unittest.TestCase):
    def test_continue_after_writes_and_active_cards(self):
        rng = np.random.default_rng(3827)
        normal,charged = Field('keep'), StoredField()
        for k in range(14):
            key = ('t',str(k))
            for s in (normal,charged):
                s.begin(key)
            for _ in range(2):
                x = rng.normal(size=(16,D))
                ranks = rng.permutation(16).tolist()
                self.assertEqual(normal.learn(x,ranks),charged.learn(x,ranks))
                charged,_ = loads(dumps(charged))
                for name in ('w','h','base','center','c','z'):
                    self.assertTrue(same(getattr(normal,name),getattr(charged,name)))
            self.assertEqual(normal.seal(),charged.seal())
            charged,_ = loads(dumps(charged))
            self.assertTrue(same(normal.archive.constraints(),charged.archive.constraints()))
            for old in normal.archive.keys:
                self.assertTrue(same(normal.recall(old),charged.recall(old)))
        self.assertTrue(all(isinstance(p,Dormant) for p in charged.archive.blocks[:2]))

    def test_unaltered_asymmetric_curvature_and_signed_zeros(self):
        s = StoredField()
        s.w[-1] = -0.
        s.h[1,0],s.h[0,1] = .0001,np.nextafter(.0001,1.)
        rebuilt,_ = loads(dumps(s))
        self.assertTrue(same(rebuilt.h,s.h))
        self.assertTrue(same(rebuilt.w,s.w))
        self.assertNotEqual(rebuilt.h[1,0],rebuilt.h[0,1])

    def test_minimum_saving_and_corruption(self):
        encode = storage._candidate
        for reason in ('retired','invalid','mismatch','insufficient'):
            s = StoredField(minimum=BLOCK_BYTES if reason=='insufficient' else 0)
            ref = Field('keep')
            original = []
            def candidate(values):
                original.append(weakref.ref(s.archive.blocks[-1]))
                if reason=='invalid':
                    return Dormant(bytes(38)),[38]*3
                if reason=='mismatch':
                    values = [x.copy() for x in values]
                    values[0][0,0] = np.nextafter(values[0][0,0],np.inf)
                return encode(values)
            with patch.object(storage,'_candidate',candidate):
                for i in range(6):
                    for m in (ref,s):
                        m.begin(('s',str(i)))
                        m.seal()
            self.assertEqual(s.archive.last['reason'],reason)
            self.assertEqual(original[0]() is None,reason=='retired')
            s,_ = loads(dumps(s))
            for m in (ref,s):
                m.begin(('s','after'))
                m.learn(np.random.default_rng(3801).normal(size=(16,D)),list(range(16)))
                m.seal()
            self.assertTrue(same(ref.w,s.w))
            self.assertTrue(same(ref.archive.constraints(),s.archive.constraints()))

    def test_no_constraints_discarded_at_capacity(self):
        s = StoredField()
        for i in range(35):
            s.archive.add(('k',str(i)),s.w,np.eye(D)[3*i:3*i+3])
        old = dumps(s)
        with self.assertRaisesRegex(ValueError,'Capacity'):
            s.begin(('next','x'))
        self.assertEqual(old,dumps(s))
        self.assertEqual(s.archive.constraints().shape,(105,106))

    def test_incomplete_and_corrupt_snapshots(self):
        data = dumps(StoredField())
        for bad in (data[:-1],data+b'X',data[3:],data[:-1]+bytes([data[-1]^1])):
            with self.assertRaises(ValueError):
                loads(bad)


class TestLocalClassroom(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(prefix='estuary38_store_test_')
        self.path = Path(self.folder.name)/'state'
        transact(self.path,'init')
        transact(self.path,'start',at=0,time=WORDS[0],space=WORDS[1])

    def tearDown(self):
        self.folder.cleanup()

    def test_pending_grade_and_restart_are_exactly_once(self):
        offered = transact(self.path,'ask',at=1,history=MOVES,points=POINTS)
        self.assertTrue(offered['request'])
        self.assertEqual(offered['action'],91)
        previous = read(self.path)
        pending = transact(self.path,'status')['pending']
        self.assertEqual(pending['ticket'],offered['ticket'])
        for call in (dict(op='seal',at=2),
                     dict(op='grade',at=2,ticket='wrong',ranks=RANKS),
                     dict(op='grade',at=2,ticket=offered['ticket'],ranks=[0,2]*8),
                     dict(op='grade',at=1,ticket=offered['ticket'],ranks=RANKS)):
            with self.assertRaises((ValueError,RuntimeError,AssertionError)):
                transact(self.path,**call)
            self.assertEqual(read(self.path),previous)
        result = transact(self.path,'grade',at=2,ticket=pending['ticket'],ranks=RANKS)
        self.assertAlmostEqual(result['size'],.6177655559207511,places=10)
        for rev in [2,3]:
            with self.assertRaises(ValueError):
                transact(self.path,'grade',at=rev,ticket=pending['ticket'],ranks=RANKS)
        self.assertEqual(transact(self.path,'status')['updates'],1)
        self.assertEqual(transact(self.path,'seal',at=3)['protected'],1)
        s,note = loads(read(self.path))
        self.assertIsNone(s.current)
        self.assertIsNone(note['pending'])
        self.assertFalse(hasattr(s,'cards'))
        before = read(self.path)
        result = transact(self.path,'recall',time=WORDS[0],space=WORDS[1],
                          history=MOVES,points=POINTS)
        self.assertAlmostEqual(result['margin'],2.0935769099661763,places=10)
        self.assertEqual(read(self.path),before)

    def test_decline_and_unoffered(self):
        offered = transact(self.path,'ask',at=1,history=MOVES,points=POINTS)
        step = transact(self.path,'decline',at=2,ticket=offered['ticket'])
        self.assertFalse(step['updated'])
        observation = transact(self.path,'ask',at=3,history=MOVES,points=POINTS,observe_only=True)
        self.assertFalse(observation['request'])
        self.assertEqual(transact(self.path,'status')['updates'],0)
        with self.assertRaises(ValueError):
            transact(self.path,'grade',at=4,ticket=offered['ticket'],ranks=RANKS)
        self.assertEqual(transact(self.path,'seal',at=4)['protected'],0)

    def test_invalid_menu_has_no_side_effect(self):
        before = read(self.path)
        for history,points in [(MOVES,POINTS[:-1]+[POINTS[0]]),
                               (MOVES[:-1],POINTS),(MOVES,MOVES),([5]*16,POINTS)]:
            with self.assertRaises(ValueError):
                transact(self.path,'ask',at=1,history=history,points=points)
            self.assertEqual(read(self.path),before)

    def test_no_overwrite_on_stale_revision_or_failed_rename(self):
        previous = read(self.path)
        new = dumps(StoredField('fresh'))
        with self.assertRaises(ValueError):
            commit(self.path,new)
        with self.assertRaises(ValueError):
            commit(self.path,new,b'x'*32)
        with patch.object(storage.os,'replace',side_effect=OSError('simulated failure')):
            with self.assertRaises(OSError):
                commit(self.path,new,previous[:32])
        self.assertEqual(read(self.path),previous)
        self.assertEqual(list(self.path.parent.iterdir()),[self.path])

    def test_mismatched_contract(self):
        old = read(self.path)
        with patch('experiments.estuary38_store.contract',return_value='other-code'):
            with self.assertRaises(ValueError):
                transact(self.path,'seal',at=1)
        self.assertEqual(old,read(self.path))


if __name__ == '__main__':
    unittest.main()
