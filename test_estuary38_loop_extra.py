"""E38 consistency bounds independent of Qwen and the original utterances."""
from itertools import product
import unittest

import numpy as np

from analysis.estuary38_loop_extra import compare, cross_counts


class TestRectangles(unittest.TestCase):

    def test_diagnostic_tolerance_does_not_apply_to_counts(self):
        reference = dict(avg_pulse=0.,correct=10,last_two=[75.,65.,85.])
        self.assertEqual(compare({**reference,'avg_pulse':1.e-6},reference),1.e-6)
        with self.assertRaises(ValueError):
            compare({**reference,'avg_pulse':1.e-2},reference)
        with self.assertRaises(ValueError):
            compare({**reference,'correct':9},reference)
        with self.assertRaises(ValueError):
            compare({**reference,'last_two':[75.+1.e-7,65.,85.]},reference)

    def test_all_boolean_outputs(self):
        x = np.array([[[[0,2],[0,3],[1,2],[1,3]]]])
        y = np.array([[[1,-1,-1,1]]])
        for vals in product((-1,1),repeat=4):
            pred = np.array([[vals]])
            r = cross_counts(x,pred,y)
            self.assertEqual((pred==y).sum(),2*r['both_correct']+2-r['flipped'])
            self.assertEqual(r['perfect'],int((pred==y).all()))

    def test_additive_ceiling(self):
        values = np.array([-2.,-1.,0.,1.,2.])
        target = np.array([[1,-1],[-1,1]])
        counts = []
        for a,b,c,d in product(values,repeat=4):
            score = np.array([a,b])[:,None]+np.array([c,d])[None,:]
            counts.append(int((np.where(score>0.,1,-1)==target).sum()))
        self.assertEqual(max(counts),3)


if __name__=='__main__':
    unittest.main()
