"""Offline E14 closure and external teaching tests. No Qwen weights or datasets needed."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from mqr.studies.buoy_archive import Session, dump, save, load, compact
from mqr.studies.buoy_loop import phase, shift
from mqr.studies.buoy_query import tokenize
from mqr.studies.buoy_role import RoleReader


def encode(text):
    return np.random.default_rng(121).normal(size=(len(tokenize(text)),5,1024))


def session():
    return Session(RoleReader('warm'),['Oak Fern Ash', 'Oak Fern Elm', 'Rose Iris Pine'],[1,-1,2],0)


TEXT = 'Use Oak and Fern. Keep Ash. Ignore Elm.'
PARENT = 'd'*64
BITS = np.ones((32,5,4),int)


class ArchiveTest(unittest.TestCase):
    def test_recovery_midway(self):
        s = session()
        ans = s.ask(TEXT,BITS,True,encode,181)
        self.assertEqual(len(ans['requested']),1)
        with self.assertRaises(RuntimeError):
            s.snapshot(PARENT)
        with self.assertRaises(ValueError):
            s.ask(TEXT,BITS,False,encode,181)
        with self.assertRaises(ValueError):
            s.settle('wrong',True)
        with self.assertRaises(ValueError):
            s.settle(ans['commitment'],1)
        s.settle(ans['commitment'],False)
        with self.assertRaises(ValueError):
            s.settle(ans['commitment'],False)
        saved = s.snapshot(PARENT)
        other = session()
        other.reader,other.clock = load(saved,PARENT)
        for obj in [s,other]:
            nxt = obj.ask(TEXT,BITS,True,encode,181)
            obj.settle(nxt['commitment'],True)
        self.assertEqual(other.snapshot(PARENT),s.snapshot(PARENT))

    def test_corruption_parent_and_overwrite(self):
        raw = session().snapshot(PARENT)
        with self.assertRaises(ValueError):
            load(raw,PARENT+'x')
        with self.assertRaises(ValueError):
            load(raw[:-2],PARENT)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'test.e14'
            save(path,raw,PARENT)
            with self.assertRaises(ValueError):
                save(path,raw,PARENT)
            self.assertEqual(raw,path.read_bytes())

    def test_remove_only_verified_slots(self):
        s = session()
        for _ in range(7):
            t = s.ask(TEXT,BITS,True,encode,15304)
            if not t['requested']:
                break
            s.settle(t['commitment'],t['answer'][0]=='B')
        self.assertEqual(len(s.reader.prototypes),1)
        old = s.ask(TEXT,BITS,False,encode,15304)
        witness,_,_ = s.describe(TEXT,encode)
        with self.assertRaises(ValueError):
            compact(s.reader,[])
        before = s.snapshot(PARENT)
        small = compact(s.reader,[(witness,witness)])
        self.assertEqual(before,s.snapshot(PARENT))
        blob = dump(small,PARENT,s.clock)
        self.assertLess(len(blob),len(before))
        s.reader,s.clock = load(blob,PARENT)
        new = s.ask(TEXT,BITS,False,None,15304)
        self.assertTrue(new['closed'])
        self.assertEqual(new['answer'],old['answer'])
        self.assertEqual(new['requested'],[])
        nxt = s.ask(TEXT.replace('Keep','Take'),BITS,True,encode,15304)
        self.assertFalse(nxt['closed'])
        s.settle(nxt['commitment'],True)
        self.assertEqual(s.ask(TEXT,BITS,False,None,15304),new)

    def test_read_does_not_create_slot(self):
        s = session()
        r = s.ask(TEXT,BITS[:1],False,encode,13)
        self.assertEqual(len(r['answer']),1)
        self.assertEqual(len(s.reader.slots),0)
        with self.assertRaises(ValueError):
            s.ask(TEXT.replace('Oak','Unknown'),BITS,True,encode,13)
        self.assertEqual(len(s.reader.slots),0)


class Causality(unittest.TestCase):
    def test_isometry_and_four_turn_period(self):
        x = torch.arange(48,dtype=torch.float64).reshape(2,4,6)
        self.assertTrue(torch.equal(x,phase(phase(phase(phase(x))))))
        torch.testing.assert_close(phase(x).norm(dim=-1),x.norm(dim=-1),rtol=1e-13,atol=1e-13)

    def test_shift_is_past_only_with_resets(self):
        z = torch.arange(40,dtype=torch.float64).reshape(2,5,4)
        row,col = torch.tensor([0,0,0,1,1]),torch.tensor([1,2,3,0,4])
        out = shift(z,row,col,1)
        self.assertEqual(out[1,0].count_nonzero(),0)
        self.assertTrue(torch.equal(out[0,2],phase(z[0,1])))
        self.assertTrue(torch.equal(out[1,4],phase(z[1,0])))
        self.assertEqual(shift(z,row,col,2)[1].count_nonzero(),0)
        with self.assertRaises(ValueError):
            shift(z,row,col,0)


if __name__=='__main__':
    unittest.main()

