"""Offline bounds for shared tie thresholds, signed teachers and E45 witnesses."""
from __future__ import annotations

import json
import unittest

import numpy as np

from analysis import soundings45_bound as cert


class TestSharedBand(unittest.TestCase):
    def test_stored_witnesses_do_not_depend_on_search(self) -> None:
        saved = json.loads(cert.OUT.read_bytes())
        for part,models in saved['panels'].items():
            for name,record in models.items():
                gaps,truth,tie,_ = cert.course(part,name)
                self.assertEqual(len(record['proof']),12)
                self.assertEqual(record['upper'],max(z['upper'] for z in record['proof']))
                for solution in record['candidates']:
                    idx = solution['cue']
                    x = gaps[:,idx] if solution['axis']==0 else gaps[idx]
                    weights = np.asarray(solution['weight'],np.int64)
                    z = weights@x
                    width = solution['ticks']*(cert.DEN*cert.GRID//32768)
                    choose = np.where(abs(z)<=width,tie,z>0)
                    required = np.where(truth==0,tie,solution['side']*truth>0)
                    hits = int((choose==required).sum())
                    self.assertEqual(hits,solution['exact'])
                    self.assertLessEqual(hits,record['upper'])
                    self.assertEqual(int(abs(weights).max()),cert.GRID)
                self.assertEqual(record['lower'],max(z['exact'] for z in record['candidates']))
                self.assertLess(record['upper'],cert.CUT)

    def test_tie_does_not_flip_with_perspective(self) -> None:
        delta = np.array([0,2,0,-1],np.int64)
        tie = np.array([True,True,False,True])
        positive = cert.condition(delta,tie,1)
        negative = cert.condition(delta,tie,-1)
        np.testing.assert_array_equal(positive==negative,delta==0)
        np.testing.assert_array_equal(negative,[True,False,False,True])

    def test_bucket_includes_exact_width_and_edges(self) -> None:
        rng = np.random.default_rng(4509)
        for h in (0,4,12):
            for low in (0,4):
                x = rng.integers(-70,71,size=12,dtype=np.int64)
                bound = cert.sweep(x,h,7,low,10)
                for t2 in range(low*14,11*14):
                    correct = int((2*x[:h]+t2 >= 0).sum()+(2*x[h:]-t2 > 0).sum())
                    self.assertLessEqual(correct,bound[t2//14-low])

    def test_opposing_signed_axes_cannot_all_succeed(self) -> None:
        rows = np.eye(3,dtype=np.int64)*cert.DEN
        data = np.column_stack((rows,-rows))
        self.assertLess(cert.certificate(data,0,6)['upper'],6)
        with self.assertRaises(ValueError):
            cert.certificate(data,0,3,budget=0)

    def test_bounds_cover_actual_grid_choices(self) -> None:
        rng = np.random.default_rng(4534)
        for h in (1,9,22):
            data = rng.integers(-16,17,(3,40),dtype=np.int64)*(cert.DEN//16)
            cap = cert.certificate(data,h,40)['upper']
            for _ in range(30):
                w = rng.integers(-8,9,size=3,dtype=np.int64)
                score = w@data
                t = int(rng.integers(0,18))*cert.DEN
                hits = int((score[:h]+t>=0).sum()+(score[h:]-t>0).sum())
                self.assertLessEqual(hits,cap)
            self.assertGreaterEqual(cap,h)
        self.assertLess(21*cert.DEN*cert.GRID+cert.NOISE,1<<63)


if __name__ == '__main__':
    unittest.main()
