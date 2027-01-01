"""Deterministic selector, numerical and checkpoint tests; no network or model calls."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiments.buoyant_scale import FILE, ROOT
from mqr.studies.buoyant_scale import Catalog, Fact, PackedSelector, Pool, cg, rebuild
from mqr.studies.buoyant_scale_snapshot import dump, restore, fork, save
from mqr.studies.buoyant_scale_speed import LeanSelector, schur
from mqr.studies.shoal_agent import Memory


class StorageTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1731)
        x = rng.normal(size=(15,1024))
        self.keys = x/np.linalg.norm(x,axis=1,keepdims=True)
        self.cue = self.keys[:3]
        self.menus = [(i,99-i) for i in range(6)]

    def test_schur_order_and_edit(self):
        pool = Pool()
        old = Memory()
        new = Fact(pool,"replay")
        for i in list(range(12))+[8,2,4]:
            x = self.keys[i]
            pool.add(x)
            label = (i+1+len(old.labels))%8
            for m in (old,new):
                m.commit(m.prepare(x,label))
            np.testing.assert_array_equal(new.dual,old.dual)
            np.testing.assert_array_equal(new.scores(self.keys),old.scores(self.keys))
            np.testing.assert_array_equal(rebuild(new.keys,.5),old.inverse)
            np.testing.assert_array_equal(schur(new.keys,.5),old.inverse)

    def test_matrix_free_collinear(self):
        k = self.keys.copy()
        k[5] = k[0]+k[1]*1.e-11
        y = np.eye(8)[np.arange(len(k))%6]
        dual = cg(k,y)
        g = k@k.T+.5*np.eye(len(k))
        np.testing.assert_allclose(g@dual,y,atol=1.e-10,rtol=0.)

    def test_shared_catalog_is_not_authority(self):
        s = PackedSelector(catalog=Catalog(self.keys))
        public = self.keys[3:6]
        before = dump(s)
        s.infer(np.stack((public,self.cue)))
        self.assertEqual(dump(s),before)
        s.begin(self.cue,16)
        self.assertEqual(s.pool.size(),0)
        self.assertTrue(all(m.find(x) is None for m,x in zip(s.channels,self.cue)))
        s.finish()
        self.assertEqual(s.reserve_bytes(),15)
        self.assertNotIn(s.identity(public),s.held)
        unseen = self.cue[:,::-1]
        self.assertNotIn(s.identity(unseen),s.held)
        s.begin(unseen,16)
        self.assertEqual(s.pool.size(),3*8192)
        s.finish()
        again = restore(dump(s),s.pool.catalog)
        self.assertEqual(dump(again),dump(s))

    def test_same_prefix_and_sign(self):
        s = PackedSelector()
        a = self.keys[0].copy()
        a[10] = 0.
        a /= np.linalg.norm(a)
        b = a.copy()
        b[10] = -0.
        c = a.copy()
        c[22:] *= -1.
        for x in (a,b,c):
            s.pool.add(x)
        s.channels[0].commit(s.channels[0].prepare(a,7))
        self.assertEqual(s.channels[0].find(b),0)
        self.assertIsNone(s.channels[0].find(c))
        self.assertNotEqual(s.identity([a,a,a]),s.identity([b,a,a]))

    def test_interrupt_pending(self):
        for solver in ("replay","cg","dictionary"):
            for backend in ("queue","edit"):
                s = PackedSelector(backend=backend,solver=solver)
                s.begin(self.cue,16)
                s.open_game()
                for j in range(32):
                    s.push(j)
                s.act(self.menus)
                other = restore(dump(s))
                for learner in (s,other):
                    learner.push(34)
                    learner.push(43)
                    learner.receipt(True)
                self.assertEqual(dump(other),dump(s))
                self.assertEqual(other.act(self.menus),s.act(self.menus))
                self.assertEqual(dump(other),dump(s))

    def test_fork_and_recovery(self):
        s = PackedSelector()
        s.begin(self.cue)
        s.q = (3,9,27)
        s._promote()
        clone = fork(s)
        self.assertIs(s.pool.local[0],clone.pool.local[0])
        self.assertFalse(np.shares_memory(s.channels[0].dual,clone.channels[0].dual))
        old = dump(s)
        clone.begin(self.cue)
        clone.q = (5,9,27)
        clone._promote()
        self.assertEqual(tuple(clone.infer(self.cue[None])[0]),(5,9,27))
        self.assertEqual(tuple(s.infer(self.cue[None])[0]),(3,9,27))
        self.assertEqual(old,dump(s))
        resumed = LeanSelector.resume(dump(clone))
        self.assertEqual(tuple(resumed.infer(self.cue[None])[0]),(5,9,27))
        mixed = np.stack((self.keys[5:8],self.cue))
        np.testing.assert_array_equal(resumed.infer(mixed),clone.infer(mixed))

    def test_frozen_release(self):
        s = LeanSelector()
        s.begin(self.cue)
        s.finish()
        self.assertEqual(s.reserve_bytes(),15)
        s = LeanSelector.resume(dump(s))
        s.begin(self.cue)
        s.q = (2,8,24)
        s._promote()
        self.assertEqual(s.reserve_bytes(),0)
        self.assertEqual(tuple(s.infer(self.cue[None])[0]),(2,8,24))

    def test_bad_archive_and_catalog(self):
        cat = Catalog(self.keys)
        value = dump(PackedSelector(catalog=cat))
        for invalid in (value[:-2],b"bad",value[:100]+b"??"+value[102:]):
            with self.assertRaises(ValueError):
                restore(invalid,cat)
        with self.assertRaises(ValueError):
            restore(value,Catalog(self.keys[::-1]))
        with self.assertRaises(ValueError):
            restore(value)

    def test_failed_replace_preserves_previous(self):
        s = PackedSelector()
        with TemporaryDirectory() as d:
            p = Path(d)/"student"
            save(s,p)
            initial = p.read_bytes()
            s.begin(self.cue)
            with patch("os.replace",side_effect=OSError("stop")):
                with self.assertRaises(OSError):
                    save(s,p)
            self.assertEqual(p.read_bytes(),initial)
            self.assertEqual(list(Path(d).iterdir()),[p])

    def test_saved_record_integrity(self):
        if not FILE.exists():
            self.skipTest("Run the E27 study first")
        for source in FILE.parent.glob("buoyant_scale*.json"):
            data = json.loads(source.read_text())
            for f,h in data["inputs"].items():
                self.assertEqual(sha256((ROOT/f).read_bytes()).hexdigest(),h,f)
        data = json.loads(FILE.read_text())
        for group in data["rows"].values():
            for name in ("shared","replay"):
                for col in ("ledger","digest","old","blind","weights"):
                    self.assertEqual(group[name][col],group["original"][col])
            self.assertEqual(group["shared"]["stats"]["pool"],0)
            self.assertEqual(group["dictionary"]["stats"]["hints"],0)


if __name__=="__main__":
    unittest.main()

