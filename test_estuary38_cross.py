"""The two-factor sensitivity check uses complete histories and keeps censored lessons."""
import unittest

import numpy as np

from analysis.estuary38_cross import paired


class TestCross(unittest.TestCase):
    def test_exact_decomposition_with_failures(self) -> None:
        data = {}
        for name,step in [('bank',2),('solo',7),('same',17),('cross',4)]:
            scores = np.where(np.arange(17)>=step,300,180)
            hits = np.broadcast_to(scores[None,None,:,None],(2,9,17,2))
            old = np.broadcast_to(np.tri(9)[None,:,:,None]*scores[-1],(2,9,9,2))
            data[name] = dict(hits=hits,old=old,paid=np.full((2,9),16))
        row = paired(data,draws=4)['late']['stable']
        self.assertEqual(row['on_bank'],[-15.]*3)
        self.assertEqual(row['on_solo'],[-3.]*3)
        self.assertEqual(row['total'],[-5.]*3)
        self.assertEqual(row['learner'],[-9.]*3)
        self.assertEqual(row['trajectory'],[4.]*3)


if __name__=='__main__':
    unittest.main()
