"""Check the counterfactual protocol, payment boundary and paired E13 archive offline."""
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np

from mqr.studies.harbor_language import CELLS, FAMILIES, Guard, design, locate, question, syntax
from mqr.studies.relay_language import lexemes
from mqr.studies.tide_language import TRIPLES


class TestHarborLanguage(unittest.TestCase):
    def test_controlled_grammar(self):
        for family in FAMILIES:
            bags, votes = [], []
            for i,(bind,order,keep) in enumerate(CELLS):
                text,target = question(((0,2,5),(0,2,7)),family,i)
                spans,clauses,first = locate(text)
                bags.append(tuple(sorted(lexemes(text))))
                self.assertEqual(target,bind ^ keep)
                self.assertEqual(first,bind ^ order)
                self.assertEqual(syntax(clauses,True),target)
                self.assertEqual(syntax(clauses,False),target ^ int(family in 'NU'))
                self.assertTrue(all(a < b < c for a,b,c in spans))
                votes.append(target)
            self.assertEqual(len(set(bags)),1)
            np.testing.assert_equal(np.array(votes[:4]),1-np.array(votes[4:]))

    def test_disjoint(self):
        cases = design(13309,list(TRIPLES))
        self.assertEqual(len({tuple(sorted(set(sum(c[0],())))) for c in cases}),56)
        self.assertTrue(all(len(c[2]) == 32 for c in cases[-8:]))
        for i in range(0,48,16):
            self.assertEqual(sorted(c[2][0][1] for c in cases[i:i+16]),sorted(list(range(8))*2))

    def test_purchased_anchors(self):
        s = Guard(3)
        f = np.array([[1.,2,0],[-1.,-2,0]])
        a = np.ones((2,32),int)
        a[0,4] = -1
        s.offer(f,a,np.array([0,1]))
        s.settle([True,True],True)
        self.assertEqual(len(s.anchors),0)
        s.offer(f,a,np.array([0,4]))
        s.settle([True,True],True)
        self.assertEqual(len(s.anchors),1)
        self.assertEqual(s.paid,4)
        p = Guard(3,s.w,s.anchors)
        p.offer(f+np.array([[0,0,1],[0,0,-1]]),a,np.array([0,4]))
        self.assertGreater(p.settle([True,False])['step'],1.e-9)
        np.testing.assert_allclose(f @ p.w,f @ s.w,rtol=0,atol=1e-12)
        with self.assertRaises(RuntimeError):
            p.settle([True,False])

    def test_archived_training(self):
        root = Path(__file__).resolve().parent
        path = root/'analysis/results/harbor_language.json'
        if not path.exists():
            self.skipTest('Optional E13 archive')
        result = json.loads(path.read_text())
        digest = lambda p:hashlib.sha256((root/p).read_bytes()).hexdigest()
        self.assertEqual(result['encoder_sources'][:3],[digest(p) for p in (
            'experiments/harbor_language_encode.py','mqr/studies/harbor_language.py',
            'analysis/harbor_language_plan.md')])
        self.assertEqual([r['seed'] for r in result['trials']],list(range(13309,13325)))
        for r in result['trials']:
            for task in 'BN':
                trial = r[task]
                self.assertLess(trial['project']['max_drift'],1.e-9)
                for entries in zip(*(m['log'] for m in trial.values())):
                    truth = []
                    for e in entries:
                        a = np.unpackbits(np.frombuffer(bytes.fromhex(e['action']),dtype=np.uint8)).astype(int)
                        paid = (2*a-1)[e['rows']]
                        np.testing.assert_equal(e['counterfactuals'][e['choice']],paid)
                        truth.append(tuple(np.where(e['verdict'],paid,-paid)))
                    self.assertEqual(len(set(truth)),1)


if __name__ == '__main__':
    unittest.main()
