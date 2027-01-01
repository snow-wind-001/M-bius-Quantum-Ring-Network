"""Test the blind selector interface, protected old margins and replay alignment."""
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np

from mqr.studies.harbor_language_select import MODES, Selector


class TestSelector(unittest.TestCase):
    def setUp(self):
        self.g = Selector(3)
        self.a = np.ones((2,32),int)
        self.a[1] *= -1
        self.f = np.array([[1.,0.,0.],[-1.,0.,0.]])
        self.rows = np.array([0,1])

    def teach(self,f,y):
        a = self.g.offer(f,self.a,self.rows)
        return self.g.settle((a[self.rows]==y).tolist())

    def test_evidence_gate(self):
        for _ in range(9):
            self.teach(self.f,[1,-1])
        self.assertEqual(self.g.active,'initial')
        for _ in range(8):
            x = self.teach(self.f,1)
        self.assertEqual(x['after'],'freeze')
        self.assertEqual(self.g.paid,34)
        for _ in range(5):
            x = self.teach(self.f,-1)
            self.assertEqual(x['disagreements'][MODES.index(x['after'])],0)
        self.assertGreater(x['disagreements'][1],0)
        self.assertEqual(len(self.g.new),5)

    def test_expand_or_freeze(self):
        for _ in range(8):
            self.teach(self.f,1)
        fresh = self.f[:,[1,0,2]]
        for _ in range(12):
            self.teach(fresh,-1)
        self.assertEqual(len(self.g.new),8)
        np.testing.assert_equal(self.g.predict(np.stack((self.f,fresh))),[0,1])

    def test_feedback_boundary(self):
        self.g.offer(self.f,self.a,self.rows)
        with self.assertRaises(RuntimeError):
            self.g.offer(self.f,self.a,self.rows)
        with self.assertRaises(ValueError):
            self.g.settle([True]*32)
        self.assertEqual(self.g.paid,0)
        self.g.settle([True,True])
        with self.assertRaises(RuntimeError):
            self.g.settle([True,True])

    def test_replay(self):
        root = Path(__file__).resolve().parent
        path = root/'analysis/results/harbor_language_replay.json'
        if not path.exists():
            self.skipTest('Optional replay')
        live = root/'analysis/results/harbor_language_select.json'
        data = json.loads(path.read_text())
        self.assertEqual(hashlib.sha256(live.read_bytes()).hexdigest(),data['source'])
        for row,original in zip(data['trials'],json.loads(live.read_text())['trials'],strict=True):
            self.assertEqual(row['seed'],original['seed'])
            for t in 'BN':
                self.assertEqual(row[t]['all']['online'],original[t]['online'])
                for f in ('A',t):
                    self.assertEqual(row[t]['all']['metrics'][f],original[t]['metrics'][f])

    def test_blind_prefix(self):
        path = Path(__file__).resolve().parent/'analysis/results/harbor_language_select.json'
        if not path.exists():
            self.skipTest('Optional selector experiment')
        data = json.loads(path.read_text())
        for person in data['trials']:
            self.assertEqual(person['B']['trajectory'][:16],person['N']['trajectory'][:16])
            for t in 'BN':
                trace = person[t]['trajectory']
                self.assertEqual(len(trace),32)
                for i,item in enumerate(trace):
                    if i:
                        self.assertEqual(item['before'],trace[i-1]['after'])
                    if item['after']!='initial':
                        valid = [j for j,n in enumerate(item['disagreements']) if not n]
                        best = min(valid,key=lambda j:item['loss'][j])
                        self.assertEqual(MODES[best],item['after'])


if __name__ == '__main__':
    unittest.main()
