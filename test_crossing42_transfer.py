"""Accounting and mixture invariants without checkpoints or teacher access."""
import unittest

import numpy as np

from analysis.crossing42_transfer import components, rebuild, sweep


class PairedTransferTests(unittest.TestCase):
    def test_factorial_split(self):
        rng = np.random.default_rng(421)
        a,b,c,d = rng.uniform(size=(4,13))
        pair = components(a,b,c,d)
        swapped = components(c,d,a,b)
        np.testing.assert_allclose(pair['total'],a-d)
        np.testing.assert_allclose(pair['use'],swapped['use'])
        np.testing.assert_allclose(pair['trajectory'],-swapped['trajectory'])
        np.testing.assert_allclose(components(a,a,c,c)['use'],0.)
        np.testing.assert_allclose(components(a,b,a,b)['trajectory'],0.)

    def test_sweep_requires_sustained_passage_and_penalizes_misses(self):
        hits = np.full((1,9,17,120),288,dtype=int)
        hits[0,0,3,1] = 287
        hits[0,6:,-1,1] = 287
        out = sweep({'a':{'hits':hits}})['a']
        self.assertEqual(out['80']['passed'],6)
        self.assertEqual(out['80']['late'],0)
        self.assertEqual(out['80']['late_stable'],17)
        self.assertAlmostEqual(out['80']['stable'],(4.+51.)/9)
        self.assertEqual(out['79']['stable'],0)
        self.assertEqual(out['81']['stable'],17)

    def test_deleted_or_audit_feedback_never_enters_trace(self):
        # No score arrays are attached to skipped or audit events.
        row = dict(x=[[0,0,0],[1,0,-1]],ij=[0,1],bit=1,buy=True)
        skipped = dict(buy=False)
        data = dict(games=[dict(review=False,idx=0,events=[skipped,row,skipped,row]),
                           dict(review=True,idx=0,events=[{'buy':True}])],lessons=[dict(paid=2)])
        lesson = [(None,(0,'key','word'))]
        first = rebuild(data,lesson,True)
        actual = rebuild(data,lesson)
        self.assertEqual(len(first.tracks[0]),2)
        self.assertEqual(len(actual.tracks[0]),3)
        np.testing.assert_array_equal(first.tracks[0],actual.tracks[0][:2])


if __name__=='__main__':
    unittest.main()
