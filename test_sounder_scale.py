"""Offline integrity and boundary tests for versioned history programs."""
from hashlib import sha256
import json
import unittest

import numpy as np

from experiments.sounder_scale import OUT, curriculum
from experiments.sounder_scale_return import third_context
from experiments.sounder_scale_verify import check_holdout, conflict
from mqr.studies.shoal_scale import answer
from mqr.studies.sounder_scale import Controller, Memory
from mqr.studies.sounder_scale_return import Survey, challenge


class RevisionTests(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(741)
        v = g.normal(size=(3,1024))
        self.x = v/np.linalg.norm(v,axis=1,keepdims=True)
        self.pairs = [(j,87-j) for j in range(6)]

    def test_real_alias(self):
        proof = conflict()
        self.assertEqual(proof["review"]["new"],335)
        self.assertIsNone(proof["global"]["new"])

    def test_context_uses_full_program(self):
        m = Memory("review")
        a = m.write(16,self.x)
        b = m.write(527,self.x)
        self.assertLess(b,1<<14)
        self.assertEqual(m.read(a,self.x),16)
        self.assertEqual(m.read(b,self.x),527)
        self.assertEqual(m.patches,1)
        self.assertEqual(m.size(),120+1088*3)

    def test_infeasible_global_is_atomic(self):
        m = Memory("global")
        code = m.write(8,self.x)
        self.assertIsNone(m.write(527,self.x))
        self.assertEqual(m.read(code,self.x),8)
        self.assertEqual(m.size(),120+1088)

    def test_correctness_purchased_after_white(self):
        s = Controller()
        s.begin(self.x)
        for j in range(32):
            s.observe(j)
        s.act(self.pairs)
        with self.assertRaises(ValueError):
            s.receipt(True)
        s.observe(77)
        s.observe(66)
        with self.assertRaises(ValueError):
            s.receipt(None)
        s.receipt(False)
        self.assertEqual(s.cost["learn"],1)
        with self.assertRaises(ValueError):
            s.receipt(False)

    def test_fresh_verification_disables_deep_bank(self):
        s = Controller()
        s.begin(self.x)
        s.r.route = s.memory.write(16,self.x)
        s.current = 16
        s.r.race.mass.fill(0.)
        s.r.race.mass[3] = 1.
        for j in range(32):
            s.observe(j)
        for j in range(16):
            offer = s.act(self.pairs)
            ok = bool(offer.guess==answer(s.main.votes(self.pairs[offer.ask]),3)) if offer.ask is not None else None
            s.observe(51)
            s.observe(63)
            s.receipt(ok)
        self.assertEqual(s.r.mode,"check")
        self.assertEqual(s.r.candidate,3)
        slots = s.cost["slots"]
        s.begin(self.x)
        self.assertEqual((s.main.width,s.shadow.width),(8,32))
        self.assertEqual(s.main.filled,0)
        self.assertIsNone(s.r.race)
        for j in range(32):
            s.observe(j)
        self.assertEqual(s.cost["slots"]-slots,1280)
        self.assertEqual(s.cost["shadow_slots"],1024)
        s._commit()
        self.assertEqual(s.current,3)
        self.assertIsNone(s.shadow)
        self.assertEqual(s.main.width,8)
        self.assertEqual(s.memory.read(s.r.prior,self.x),16)

    def test_rejected_change_retains_incumbent(self):
        s = Controller()
        s.begin(self.x)
        s.r.route = s.memory.write(300,self.x)
        s.r.mode = "check"
        s.r.candidate = 0
        s.step = 16
        s.begin(self.x)
        for j in range(32):
            s.observe(j)
        for j in range(12):
            s.act(self.pairs)
            s.observe(32+j)
            s.observe(41+j)
            s.receipt(False)
        self.assertEqual(s.current,300)
        self.assertEqual(s.result,"rejected")
        self.assertIsNone(s.shadow)
        self.assertEqual(s.main.width,32)
        self.assertEqual(s.cost["check"],12)

    def test_two_slot_no_future_credit(self):
        s = Controller()
        s.begin(self.x)
        for code in (8,17,7):
            s.r.candidate = code
            s._commit()
            s.step = 16
            s.begin(self.x)
        self.assertEqual(s.current,7)
        self.assertEqual(s.archive,17)
        self.assertEqual(s.cost["evictions"],1)
        s.r.mode = "learn"
        s.step = 16
        s.begin(self.x)
        self.assertGreater(s.r.race.mass[17],.7)
        self.assertEqual(s.r.race.paid,0)

    def test_post_selection_proof(self):
        self.assertTrue(check_holdout(dict(proof=[3,3,3,1,1],paid=5,before=1,event="accept")))
        self.assertFalse(check_holdout(dict(proof=[1]*12,paid=12,before=1,event="rejected")))
        with self.assertRaises(AssertionError):
            check_holdout(dict(proof=[3]*4,paid=4,before=1,event="accept"))

    def test_unknown_lag_has_no_backdoor(self):
        for width in (8,16):
            v = 0x55555555&((1<<(2*width))-1)
            for code in (-1,0,13,16,400):
                p = challenge((8,73),v,width,code)
                z = challenge((8,73),v|(0xffff<<(2*width)),width,code)
                self.assertAlmostEqual(p,z,places=14)
                self.assertTrue(0<=p<=1)

    def test_alarm_requires_a_future_game(self):
        s = Survey("recall")
        s.begin(self.x)
        s.r.route = s.memory.write(4,self.x)
        s.r.prior = s.memory.write(18,self.x)
        s.r.mode = "watch"
        s.step = 16
        s.begin(self.x)
        for j in range(32):
            s.observe(j)
        for j in range(16):
            offer = s.act(self.pairs)
            s.observe(12)
            s.observe(33)
            s.receipt(False if offer.ask is not None else None)
        self.assertEqual(s.cost["watch"],3)
        self.assertEqual(s.main.width,8)
        self.assertEqual(s.current,4)
        self.assertEqual(s.r.mode,"check")
        s.begin(self.x)
        self.assertEqual((s.main.width,s.shadow.width),(32,8))
        self.assertEqual(s.main.filled,0)

    def test_hidden_reversals(self):
        x,order = curriculum(26501)
        y,other = third_context(26501)
        np.testing.assert_array_equal(x,y)
        self.assertEqual(len(order),315)
        self.assertEqual(len([r for r in order if r[2]!=r[3]]),7)
        for key in (1,3):
            self.assertEqual(len({g for i,w,g,t in order if i==key}),2)
            self.assertEqual(len({g for i,w,g,t in other if i==key}),3)

    def test_ledgers(self):
        proof = OUT.with_name("sounder_scale_verify.json")
        if not proof.exists():
            self.skipTest("Run both cohorts and verification first")
        hashes = json.loads(proof.read_text())
        for group,suffix in (("primary",""),("additional","_return")):
            path = OUT.with_name("sounder_scale"+suffix+".json")
            self.assertEqual(sha256(path.read_bytes()).hexdigest(),hashes[group]["source"])
            rows = json.loads(path.read_text())["rows"]
            for r in rows.values():
                for record in r.values():
                    metrics = record["stats"]
                    self.assertEqual(metrics["cost"],metrics["learn"]+metrics["watch"]+metrics["check"])


if __name__=="__main__":
    unittest.main()

