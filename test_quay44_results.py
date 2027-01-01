"""Offline tests for the post hoc certificate and the paired cost summaries."""
import unittest

import numpy as np

from analysis.quay44_bound import box_test, SCALE
from analysis.quay44_cycle_score import masks, estimates
from analysis.quay44_stream import explain, weights
from analysis.quay44_fork_score import analyze


class TestCertificate(unittest.TestCase):
    def test_tie_rule_and_variable_width_are_included(self) -> None:
        # The two signed directions oppose one another. A nonzero width can win both.
        x = np.array([[2*SCALE,0,0],[-SCALE,0,0]],np.int64)
        h = np.array([-1,1],np.int64)
        # A finite search may stop on a tie boundary before reaching the witness.
        # It must never certify impossibility in that case.
        self.assertNotEqual(box_test(x,h,2)['status'],'below')
        x[0,0] = 3*SCALE
        self.assertEqual(box_test(x,h,2)['status'],'witness')
        self.assertEqual(box_test(x,np.ones(2,np.int64),2)['status'],'witness')

    def test_incompatible_strict_comparisons(self) -> None:
        # Six axis constraints in opposite pairs make high accuracy unattainable.
        rows = np.eye(3,dtype=np.int64)*SCALE
        x = np.vstack((rows,-rows))
        result = box_test(x,-np.ones(6,np.int64),6)
        self.assertEqual(result['status'],'below')
        self.assertLess(result['upper'],6)

    def test_search_limit_does_not_mean_failure(self) -> None:
        result = box_test(np.zeros((2,3),np.int64),-np.ones(2,np.int64),2,budget=1)
        self.assertEqual(result['status'],'open')

    def test_outer_bound_covers_grid_readouts(self) -> None:
        rng = np.random.default_rng(4495)
        for _ in range(8):
            x = rng.integers(-20,21,size=(36,3),dtype=np.int64)*(SCALE//16)
            flags = rng.choice([-1,1],size=36).astype(np.int64)
            w = rng.integers(-32,33,size=(3,80))
            t = rng.integers(0,17,size=80)*SCALE
            lower = int(((x@w+flags[:,None]*t)>0).sum(0).max())
            result = box_test(x,flags,36)
            self.assertGreaterEqual(result['upper'],lower)


class TestSchedules(unittest.TestCase):
    def test_returns_depend_on_actual_change(self) -> None:
        groups = masks([['base','change','base','base','conflict','base']])
        self.assertEqual(np.where(groups['recovery'][0])[0].tolist(),[6,7,8,15,16,17])
        self.assertEqual(np.where(groups['stable'][0])[0].tolist(),[9,10,11])

    def test_complete_bill_and_failure_are_separate(self) -> None:
        dummy = np.tile(np.array([648,1620,1620,0,0,0,0],dtype=np.int64),(2501,1))
        row = estimates(dummy,324)
        self.assertEqual(row['per_user'],[36.]*3)
        self.assertEqual(row['stable'],[5.]*3)
        self.assertEqual(row['passed'],0)

    def test_first_tie_never_counted_as_correction(self) -> None:
        t = np.zeros((18,9,3,4),dtype=np.int64)
        t[:,:,0,0] = -1
        s = explain({'bank':t},slice(3,6),weights()[0])['bank']
        self.assertEqual((s['initial_ties'],s['wrong'],s['fixed']),(54,0,0))

    def test_two_sources_are_not_two_independent_students(self) -> None:
        x = np.zeros((18,9),dtype=np.int64)
        v = dict(first=x,actual=x,name=np.stack([x,x+1],axis=2),same=x,calls=x+1,
                 hits=np.zeros((18,9,2,120),np.int64))
        v['hits'][:,:,0,:] = 360
        summary = analyze([v,v])['middle']
        self.assertEqual(summary['n'],108)
        self.assertEqual(summary['meaning'],[1.]*3)
        self.assertEqual(summary['accuracy'],[1.]*3)


if __name__=='__main__':
    unittest.main()
