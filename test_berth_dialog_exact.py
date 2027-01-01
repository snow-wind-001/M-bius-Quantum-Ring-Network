"""Integer-boundary and exact reference checks. No model or external files required."""
from itertools import product
import unittest

import numpy as np

from analysis.berth_dialog_exact import equal_buy, quantile_band, retention
from analysis.berth_dialog_score import study


class IntegerTests(unittest.TestCase):

    def test_quantile_enumeration(self):
        values = [-2,0,0,3]
        support = sorted(sum(x) for x in product(values,repeat=4))
        q = quantile_band(values,6)
        self.assertEqual(q['numerators'],[1,support[6],support[249]])
        self.assertEqual(q['denominator'],24)
        self.assertEqual(q['resamples'],256)
        with self.assertRaises(ValueError):
            quantile_band([],6)

    def test_closed_boundary(self):
        rows = lambda n: dict(rows=[dict(drop=float(n)/6),dict(drop=0.),dict(drop=0.)])
        v = [rows(0)]+[rows(1)]*9
        draws = np.array([np.arange(10)])
        out = retention(v,draws)
        self.assertTrue(out['sampled_pass'])
        self.assertFalse(out['exact_pass'])
        self.assertEqual(out['on_boundary'],1)
        with self.assertRaises(ValueError):
            retention([rows(.5)]+v[1:],draws)

    def test_same_receipts(self):
        gen = np.random.default_rng(4501)
        x = gen.normal(size=(50,6))
        y = gen.choice([-1,1],50)
        s = [(np.arange(i,i+4),np.arange(i+4,i+10)) for i in range(0,50,10)]
        m = study(x,y,s,'main')
        self.assertEqual(equal_buy(x,y,s,m['purchases']),[u['end'] for u in m['rows']])


if __name__=='__main__':
    unittest.main()
