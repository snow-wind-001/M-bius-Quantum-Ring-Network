"""Check the E40 finite bound and nonvanishing access to external feedback."""
import math
import unittest

import numpy as np

from mqr.studies.inlet40_change import D, PRICE, RIDGE
from mqr.studies.inlet40_refresh import Patrol


class PatrolTest(unittest.TestCase):
    def test_max_count(self):
        def gap(n):
            return n*math.log1p(PRICE)-D*math.log1p(n/(D*RIDGE))
        self.assertLess(gap(61),0.)
        self.assertGreater(gap(62),0.)
        self.assertGreater(math.log1p(PRICE)-D/(62.+D*RIDGE),0.)

    def test_dense_blocked_but_patrol_can_learn(self):
        rng = np.random.default_rng(40411)
        student = Patrol('recent')
        student.inquiry = 5.*np.eye(D)
        for i in range(18):
            student.begin((i,),i%16)
            if i:
                np.testing.assert_allclose(student.b,student.r.T@student.r@student.w,
                                           rtol=1.e-12,atol=1.e-12)
            for k in range(16):
                x = rng.normal(size=(16,D))
                pair,a,buy,gain = student.choose(x)
                self.assertLess(gain,PRICE)
                self.assertEqual(pair,[0,1])
                self.assertEqual(buy,k==i%16)
                if buy:
                    step = student.update(x[1]-x[0],a)
                    self.assertGreater(step[0],1.e-10)
                    for z,m in student.rows:
                        self.assertGreaterEqual(z@student.w,m-1.e-9)
            student.seal()
        self.assertEqual(len(student.blocks),3)
        self.assertLessEqual(np.linalg.eigvalsh(student.r.T@student.r).max(),8.+1.e-10)
