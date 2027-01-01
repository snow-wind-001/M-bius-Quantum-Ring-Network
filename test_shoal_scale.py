"""Offline tests for shadow isolation, joint authorization, causality and accounting."""
from hashlib import sha256
import json
import unittest
from unittest.mock import patch

import numpy as np

from experiments.shoal_scale import OUT, ROOT, SEEDS, stream
from experiments.shoal_scale_verify import independent
from mqr.studies.shoal_scale import (COUNT, Evidence, Selector, alternatives, answer,
                                     family, fingerprint, initial, locations, program)
from mqr.studies.shoal_scale_lease import Lease


class ShoalTests(unittest.TestCase):
    def setUp(self):
        gen = np.random.default_rng(152)
        keys = gen.normal(size=(3,3,1024))
        self.keys = keys/np.linalg.norm(keys,axis=2,keepdims=True)
        self.menus = [(a,99-a) for a in range(6)]

    def test_permutations_and_widths(self):
        rng = np.random.default_rng(411)
        for width in (8,16,32):
            model = Selector("dynamic")
            queue = Selector("fifo")
            for m in (model,queue):
                m.state.resize(width)
            for t in range(5):
                model.state.start()
                queue.state.start()
                for p in rng.integers(100,size=32):
                    for m in (model,queue):
                        m.state.observe(int(p))
                v = [model.state.votes(pair) for pair in self.menus]
                self.assertEqual(v,[queue.state.votes(pair) for pair in self.menus])
                y = alternatives(v,width)
                self.assertEqual(y.shape,(6,COUNT[width]))
                for code in range(COUNT[width]):
                    self.assertEqual(program(family(code),locations(code)),code)
                    self.assertEqual(answer(v[0],code),int(y[0,code]))

    def test_silent_missing_sensors(self):
        race = Evidence.create()
        for _ in range(8):
            self.assertIsNone(race.update(8,np.array([True]+[False]*7),1))
        mass = initial()
        # Bayes factors of all unobserved programs stay exactly one.
        np.testing.assert_allclose(race.mass[8:] * np.exp(race.log_e),mass[8:],rtol=1.e-12)
        race.update(32,np.ones(528,dtype=bool),1)
        np.testing.assert_equal(race.wins,1)
        with self.assertRaises(ValueError):
            race.update(8,np.zeros(8,dtype=bool),0)

    def test_stronger_score_but_no_forward_gain(self):
        race = Evidence.create()
        race.mass.fill(0.)
        race.mass[:2] = [1.e-5,1.e-5]
        race.mass[23] = 1.-2.e-5
        for _ in range(12):
            self.assertIsNone(race.update(32,np.ones(528,dtype=bool),1))
        self.assertGreater(race.log_e,np.log(256))
        yes = np.zeros(528,dtype=bool)
        yes[23] = True
        self.assertIsNone(race.update(32,yes,1))
        self.assertEqual(race.update(32,yes,1),23)
        self.assertEqual(race.margin,2)

    def test_single_verdict_and_complete_game(self):
        s = Selector("dynamic")
        s.begin(self.keys[0])
        with self.assertRaises(ValueError):
            s.act(self.menus)
        for k in range(32):
            s.observe(k)
        s.act(self.menus)
        with self.assertRaises(ValueError):
            s.receipt(True)
        s.observe(45)
        s.observe(46)
        with self.assertRaises(ValueError):
            s.receipt(None)
        s.receipt(True)
        self.assertEqual(s.meter["paid"],1)
        with self.assertRaises(ValueError):
            s.begin(self.keys[1])
        with self.assertRaises(ValueError):
            s.receipt(True)

    def test_shadow_must_not_vote(self):
        s = Selector("dynamic")
        s.begin(self.keys[0])
        for k in range(32):
            s.observe(k)
        ev = s.trials[s.tag].ev
        v = s.state.votes(self.menus[0])
        deep = next(c for c in range(16,528) if answer(v,c)!=answer(v,0))
        ev.mass.fill(0.)
        ev.mass[[0,deep]] = [.01,.99]
        self.assertEqual(s.act(self.menus).action,answer(v,0))
        self.assertEqual(s.meter["shadow_votes"],6*(528-8))
        self.assertEqual(s.meter["shadow_slots"],32*24)

    def test_protected_joint_rollback(self):
        s = Selector("dynamic")
        s.begin(self.keys[0])
        tr = s.trials[s.tag]
        with patch.object(s.channels[2],"propose",return_value=None):
            self.assertFalse(s._authorize(tr,51))
        self.assertEqual(s.stored_bytes(),120)
        self.assertEqual(sum(c.certified for c in s.channels),0)

    def test_book_keeps_family_only(self):
        s = Selector("dynamic")
        s.begin(self.keys[0])
        for k,code in zip(self.keys,(26,5,11)):
            s.x = k
            tr = s.trials[s.tag]
            self.assertTrue(s._authorize(tr,code))
            s.book[fingerprint(k)] = family(code)
            self.assertEqual(s.read(fingerprint(self.keys[0]),self.keys[0]),26)
        self.assertEqual(s.stored_bytes(),120+17*3+1088*5)

    def test_compaction_preserves_all_remaining_bits(self):
        for mode in ("dynamic","fifo"):
            s = Selector(mode)
            s.begin(self.keys[0])
            for k in range(32):
                s.observe(k)
            v = s.state.votes((10,99))
            for width in (16,8):
                s._release(width)
                self.assertEqual(s.state.votes((10,99)),v&((1<<(2*width))-1))
            with self.assertRaises(AssertionError):
                s._release(32)

    def test_pending_transactions_survive_switch(self):
        s = Selector("late")
        for idx in (0,1,0):
            s.begin(self.keys[idx])
            if idx==0:
                self.assertEqual(s.state.width,8 if s.meter["games"]==1 else 32)
            for n in range(32):
                s.observe(n)
            for n in range(16):
                offer = s.act(self.menus)
                s.observe(n)
                s.observe(n+1)
                s.receipt(bool(n%2) if offer.ask is not None else None)
        self.assertEqual(s.meter["new"],2)
        self.assertEqual(s.meter["max_open"],2)

    def test_lease_activates_but_does_not_enroll(self):
        s = Lease()
        s.begin(self.keys[0])
        self.assertEqual(s.active,32)
        self.assertEqual(s.owned,8)
        self.assertEqual(len(s.book),0)

    def test_teacher_schedule(self):
        for seed in (SEEDS.start,SEEDS.stop-1):
            items,order,blind = stream(seed)
            self.assertEqual((len(items),len(order),len(blind)),(54,270,16))
            self.assertEqual(len({t.text for t in items+blind}),70)
            self.assertEqual(sum(b for i,b in order),108)
            self.assertTrue(all(sum(i==j and not b for i,b in order)==3 for j in range(54)))
            self.assertTrue(all(items[i].kind!="N" for i,b in order if b))

    def test_false_guard_rejects_correct_later_label(self):
        from mqr.studies.lagoon_agent import encode
        cues = stream(25517)[0]
        first,later = encode(cues[8].text),encode(cues[13].text)
        self.assertEqual(cues[8].kind,"N")
        self.assertEqual(cues[13].code(),335)
        np.testing.assert_array_equal(first[0],later[0])
        s = Selector("dynamic")
        s.begin(first)
        trial = s.trials[s.tag]
        self.assertTrue(s._authorize(trial,7))
        s.x = later
        self.assertFalse(s._authorize(trial,335))
        control = Selector("dynamic")
        control.begin(later)
        self.assertTrue(control._authorize(control.trials[control.tag],335))

    def test_lease_and_common_records(self):
        extra = ["shoal_scale_common.json","shoal_scale_lease.json","shoal_scale_verify.json"]
        if not all(OUT.with_name(p).is_file() for p in extra):
            self.skipTest("Run the optional observations first")
        public,lease,proof = [json.loads(OUT.with_name(p).read_text()) for p in extra]
        primary = json.loads(OUT.read_text())["rows"]
        self.assertEqual(proof["source"],sha256(OUT.read_bytes()).hexdigest())
        for study in (public,lease):
            for p,h in study["inputs"].items():
                self.assertEqual(sha256((ROOT/p).read_bytes()).hexdigest(),h)
        self.assertEqual(proof["legal"]["programs"],528)
        for seed,row in lease["rows"].items():
            self.assertEqual(row["history"],primary[seed]["live"]["history"])
            self.assertLessEqual(row["stats"]["states"],32)
        for seed,row in public["rows"].items():
            self.assertNotIn(seed,primary)
            self.assertEqual(len(row["ledger"]),54)
            self.assertTrue(all(len(r["events"])==48 for r in row["ledger"]))
            for mode in ("cold","dynamic"):
                self.assertEqual(sum(r[mode][1] for r in row["ledger"]),row["summary"][mode]["used"])

    def test_frozen_records(self):
        if not OUT.exists():
            self.skipTest("Generate the study ledger first")
        data = json.loads(OUT.read_text())
        for p,h in data["inputs"].items():
            self.assertEqual(sha256((ROOT/p).read_bytes()).hexdigest(),h)
        self.assertEqual(set(data["rows"]),set(map(str,SEEDS)))
        for block in data["rows"].values():
            self.assertEqual(block["dynamic"]["history"],block["hold"]["history"])
            self.assertEqual(block["dynamic"]["history"],block["fifo"]["history"])
            for mode in ("dynamic","cold"):
                sample = block[mode]["rec"][-2]
                self.assertEqual(independent(sample,True),sample["warm"])
                self.assertEqual(independent(sample,False),sample["cold"])
            self.assertEqual(block["small"]["summary"]["M_right"],0.)


if __name__=="__main__":
    unittest.main()

