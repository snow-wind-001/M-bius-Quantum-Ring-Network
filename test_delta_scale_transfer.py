"""The same-block control must keep equivalent internal decompositions."""
import unittest

import numpy as np

from experiments.delta_scale_transfer import Reader


class TestCrossBlock(unittest.TestCase):
    def test_uniform_guard_bound(self):
        from math import factorial
        from mqr.studies.delta_agent import new_task, permutation
        from mqr.studies.delta_scale import posterior
        rng = np.random.default_rng(20804)
        names = [(str(j),rng.permutation(8)) for j in range(128)]
        t = new_task(names,2,'guard')
        self.assertGreater(len(t.maps),factorial(8)/(.99*20))
        for confidence in (0,1,2,4):
            t.wins = confidence*np.eye(8,dtype=np.int64)
            rows = posterior(t.wins)
            q = .01+.92*rows
            mass,_ = permutation(rows)
            _,_,ratio,b = t.estimate()
            n = len(t.maps)
            subset = np.prod(q[np.arange(8),t.maps],axis=1).sum()
            self.assertLessEqual(subset,1.+1.e-12)
            self.assertAlmostEqual(ratio,8**8*subset/(n*max(1.,b)),places=11)
            self.assertLessEqual(ratio,factorial(8)/(mass*n)+1.e-12)
        self.assertGreater(mass,.99)
        self.assertLess(ratio,20.)

    def test_same_feedback_shadow_keeps_preupdate_predictions(self):
        from experiments.delta_scale_recall import shadow
        y = np.arange(8)
        votes = (y==0).astype(int)
        wins = np.zeros((8,8),dtype=np.int64)
        wins[0,0] = 5
        # Identical visible states, one charge. A noncausal implementation
        # predicts the later answer even before that charge.
        audit = shadow([(0,votes,0,wins),(0,votes,1,None)],[('a',y)],y)
        self.assertEqual(audit['hits'],1)
        self.assertEqual(audit['paid'],1)

    def test_allowed_path_set_and_order(self):
        # a and b are in different blocks, so b(a(i)) must disappear unless there is
        # an equally good within-block construction for the same map.
        a = np.roll(np.arange(8),1)
        b = np.array([1,0,2,3,4,5,6,7])
        x = dict(a=dict(slot=0,estimated=a),b=dict(slot=1,estimated=b))
        block = Reader('internal',x)
        full = Reader('guard',x)
        v = block.new_skill(block.archive(),2)
        t = full.new_skill(full.archive(),2)
        self.assertFalse(any(np.array_equal(y,b[a]) for y in v.maps))
        self.assertTrue(any(np.array_equal(y,b[a]) for y in t.maps))
        self.assertTrue(all(len({x[w]['slot'] for w in path})==1 for path in v.source))
        self.assertEqual(len(Reader('novel',x).new_skill(block.archive(),2).maps),0)

    def test_internal_derivation_even_when_first_path_crosses(self):
        x = {k:dict(estimated=[(i+j)%8 for i in range(8)],slot=j//2)
             for j,k in enumerate('four')}
        model = Reader('internal',x)
        t = model.new_skill(model.archive(),2)
        # A shift by four has both (o,r) and (u,u) decompositions.
        pos = np.nonzero((t.maps==(np.arange(8)+4)%8).all(1))[0]
        self.assertEqual(len(pos),1)
        self.assertEqual(t.source[pos[0]],('u','u'))


if __name__=='__main__':
    unittest.main()
