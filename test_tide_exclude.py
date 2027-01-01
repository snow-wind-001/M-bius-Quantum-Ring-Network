"""Offline contract tests. No model or game labels required."""
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np

from mqr.studies.tide_exclude import Router


class TestExclude(unittest.TestCase):
    def setUp(self):
        self.s = Router(3)
        self.a = np.ones((3,32), dtype=int)
        self.a[1,1] = -1
        self.a[2,3] = -1
        self.f = np.eye(3)
        self.rows = np.array([1,3])

    def test_no_option_supervision(self):
        a = self.s.offer(self.f, self.a, self.rows)
        self.assertTrue((a == 1).all())
        self.assertEqual(self.s.paid, 0)
        self.assertEqual(self.s.feedback([True,False]), 1)
        self.assertEqual(self.s.paid, 2)
        self.assertEqual(self.s.choose(self.f), 2)

    def test_reject_leakage(self):
        with self.assertRaises(RuntimeError):
            self.s.feedback([True,True])
        with self.assertRaises(ValueError):
            self.s.offer(self.f,self.a,np.array([3,3]))
        self.s.offer(self.f,self.a,self.rows)
        with self.assertRaises(RuntimeError):
            self.s.offer(self.f,self.a,self.rows)
        with self.assertRaises(ValueError):
            self.s.feedback([True]*32)
        self.s.feedback([True,True])
        with self.assertRaises(RuntimeError):
            self.s.feedback([True,True])

    def test_no_signal(self):
        self.s.offer(self.f,self.a,np.array([0,2]))
        self.assertEqual(self.s.feedback([True,False]),0)
        np.testing.assert_array_equal(self.s.w,np.zeros(3))

    def test_permutation(self):
        for order in [np.arange(3),np.array([1,2,0])]:
            r = Router(3)
            a = r.offer(self.f[order],self.a[order],self.rows)
            r.feedback((a[self.rows] == self.a[2,self.rows]).tolist())
            if order[0] == 0:
                w = r.w.copy()
            np.testing.assert_allclose(r.w,w,rtol=0,atol=1e-14)

    def test_archive(self):
        root = Path(__file__).resolve().parent
        path = root/'analysis/results/tide_exclude.json'
        if not path.exists():
            self.skipTest('Optional GPU study not available')
        report = json.loads(path.read_text())
        plan = (root/'analysis/tide_exclude.md').read_text().split('\n## 实测')[0].rstrip().encode()
        self.assertEqual(report['plan'],hashlib.sha256(plan).hexdigest())
        self.assertEqual([r['seed'] for r in report['trials']],list(range(13301,13309)))
        for r in report['trials']:
            self.assertEqual(len({tuple(sorted(row)) for row in r['words']}),64)
            self.assertEqual(2*len(r['audit']),r['paid'])
            for entry in r['audit']:
                self.assertEqual(len({x['compatible'] for x in entry['trace'].values()}),1)
            for fam in 'XYZ':
                methods = r['series'][fam]
                self.assertEqual(methods['rarity']['scores'],methods['oracle']['scores'])
                self.assertEqual(methods['qwen']['scores'][0],methods['bag']['scores'][0])


if __name__ == '__main__':
    unittest.main()
