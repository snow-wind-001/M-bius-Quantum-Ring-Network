"""Offline checks of dual coordinates, no-feedback constraints and paired logs."""
from hashlib import sha256
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from mqr.studies.lagoon_agent import Readout
from mqr.studies.lagoon_guard import protect
from mqr.studies.lagoon_compact import Compact, CompactStudent, quantize, quantized, normalize


class DualTest(unittest.TestCase):
    def setUp(self):
        gen = np.random.default_rng(186)
        self.X = gen.normal(size=(72,1024))
        self.X /= np.linalg.norm(self.X,axis=1,keepdims=True)
        self.probs = gen.dirichlet(np.ones(8),5)

    def test_quantized_round_trip(self):
        x = self.X
        q = quantize(x)
        self.assertEqual(q.dtype,np.int8)
        np.testing.assert_array_equal(quantize(normalize(q)),q)
        np.testing.assert_allclose(np.linalg.norm(quantized(x),axis=1),1.,atol=1.e-14)
        for invalid in (x*0, x*np.nan, x[:,:5]):
            with self.assertRaises(ValueError):
                quantize(invalid)

    def test_logit_equivalence_over_64_rows(self):
        c,r = Compact(),Readout("semantic")
        for i,x in enumerate(self.X[:67]):
            k = quantized(x)
            old = c.scores(self.X[:i])
            if i%7 == 4:
                protect(r,k)
                weights = c.weights.copy()
                c.commit(c.propose(x,None),None,None)
                np.testing.assert_array_equal(c.weights,weights)
            else:
                for m,row in [(r,k),(c,x)]:
                    m.commit(m.propose(row,i%8),self.probs,i%8)
            np.testing.assert_allclose(c.scores(self.X[:i]),old,atol=1.e-12)
            np.testing.assert_allclose(c.scores(self.X),r.scores(quantized(self.X)),atol=1.e-12)
            np.testing.assert_allclose(c.weights,r.weights,atol=1.e-14)
            self.assertEqual(c.size(),40+(i+1)*1088)

    def test_conflict_and_noop(self):
        c = Compact()
        x = self.X[0]
        c.commit(c.propose(x,1),self.probs,1)
        self.assertIsNone(c.propose(x,2))
        c.commit(c.propose(x,1),self.probs,1)
        self.assertEqual(len(c.keys),1)
        self.assertEqual(c.certified,2)

    def test_numerical_failure_is_atomic(self):
        c = Compact()
        c.commit(c.propose(self.X[0],1),self.probs,1)
        keys,z = c.keys.copy(),c.z.copy()
        with patch("numpy.linalg.solve",return_value=np.ones(1)*3):
            self.assertIsNone(c.propose(self.X[1],2))
        np.testing.assert_array_equal(c.keys,keys)
        np.testing.assert_array_equal(c.z,z)

    def test_joint_guard_failure_is_atomic(self):
        s = CompactStudent()
        s.begin(self.X[:3])
        with patch.object(s.channels[1],"propose",return_value=None):
            s.finish()
        self.assertEqual(s.meter["guard_failure"],1)
        self.assertEqual(s.size(),120)

    def test_zero_guard_must_not_block_future_courses(self):
        s = CompactStudent()
        s.begin(self.X[:3])
        s.finish()
        old = s.stored(self.X[:3][None,:])
        for i in range(3,66,3):
            s.begin(self.X[i:i+3])
            s.q = (1,10,27)
            s._promote()
            self.assertTrue(s.accepted)
            np.testing.assert_array_equal(s.stored(self.X[:3][None,:]),old)

    def test_no_feedback_guard(self):
        s = CompactStudent()
        s.begin(self.X[:3])
        s.finish()
        self.assertEqual(s.meter["constraints"],3)
        self.assertEqual(s.size(),120+3*1088)
        self.assertEqual(s.meter["paid"],0)
        self.assertEqual(sum(m.certified for m in s.channels),0)
        for m,x in zip(s.channels,self.X):
            np.testing.assert_array_equal(m.scores(x[None,:]),0)

    def test_first_tie_replay(self):
        folder = Path(__file__).resolve().parent/"analysis/results"
        result = folder/"lagoon_compact_verify.json"
        if not result.is_file():
            self.skipTest("Run the optional tie audit")
        audit = json.loads(result.read_text())
        rows = json.loads((folder/"lagoon_compact.json").read_text())["rows"]
        self.assertEqual(set(rows),set(audit))
        for name,item in audit.items():
            self.assertEqual(item["hashes"],[rows[name][m]["offers"] for m in ("rounded","compact")])
            for mismatch in item["first"]:
                for arm in ("rounded","compact"):
                    self.assertLess(mismatch[arm][1],1.e-12)

    def test_recorded_trajectories(self):
        root = Path(__file__).resolve().parent
        f = root/"analysis/results/lagoon_compact.json"
        if not f.exists():
            self.skipTest("Run experiment to check results")
        data = json.loads(f.read_text())
        for source in ("experiments/lagoon_compact.py","mqr/studies/lagoon_compact.py"):
            self.assertEqual(data["inputs"][source],sha256((root/source).read_bytes()).hexdigest())
        self.assertEqual(data["inputs"]["lagoon_compact_plan.md"],
                         sha256((root/"analysis/lagoon_compact_plan.md").read_bytes()).hexdigest())
        self.assertEqual(len(data["rows"]),16)
        for name,block in data["rows"].items():
            self.assertIn(int(name),range(24901,24917))
            for arm,item in block.items():
                self.assertEqual(len(item["ledger"]),48)
                self.assertEqual(len(item["blind"]),6)
                stats = item["summary"]
                self.assertEqual(stats["total"],sum(x["paid"] for x in item["ledger"]))
                self.assertEqual(item["cost"]["action"],2304)
                self.assertEqual(stats["max_drop"],max(x["loss"] for x in item["ledger"]))
                if arm=="compact":
                    self.assertEqual(stats["storage"],120+1088*stats["rows"])
                    self.assertEqual(item["offers"]==block["rounded"]["offers"],
                                     stats["changed_offers_vs_rounded"]==0)
                    self.assertLessEqual(stats["basis_leak"],1.e-8)


if __name__=="__main__":
    unittest.main()

