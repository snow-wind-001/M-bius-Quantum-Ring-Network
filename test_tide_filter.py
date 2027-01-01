"""Independent finite references for the sign mixture, selection and online state."""
from itertools import combinations
import unittest

import numpy as np

from experiments.tide_online import course, schedule
from mqr.studies.tide_filter import (
    K, MAPS, OUTLIER, TRI, Tracker, entropy_pair, hypotheses, products, value,
)


class FilterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(12909)
        self.bits = self.rng.choice([-1, 1], size=(32, 5, 4))
        self.ref = np.array([0, 6, 17])
        self.lottery = np.array([0, 29])

    def test_map_columns_exhaustive(self) -> None:
        self.assertEqual((K,len(MAPS)), (640,120))
        for col, triple in enumerate(TRI):
            self.assertEqual(len(set(triple//4)), 3)
            self.assertEqual(hypotheses(triple)[0], col)
        x = products(self.bits)
        for j, (i, q) in enumerate(zip(MAPS, hypotheses(self.ref))):
            indices = 4*i[self.ref//4]+self.ref % 4
            expected = self.bits.reshape(-1,20)[:, indices].prod(1)
            np.testing.assert_array_equal(value(x, int(q)+1), expected)
            np.testing.assert_array_equal(value(x, -int(q)-1), -expected)

    def test_entropy_against_mixture_enumeration(self) -> None:
        x = products(self.bits)
        p, n = self.rng.dirichlet(np.ones(2*K)).reshape(2,K)
        ids = entropy_pair(x,p,n)
        signed = np.concatenate((x,-x),axis=1)
        w = np.r_[p,n]
        h = {}
        for i,j in combinations(range(32), 2):
            obs = np.array([w @ (np.where(signed[i] == a,.98,.02)*np.where(signed[j] == b,.98,.02))
                            for a in (-1,1) for b in (-1,1)])
            h[i,j] = -obs @ np.log(obs)
        self.assertAlmostEqual(h[tuple(ids)], max(h.values()), places=11)

    def test_signed_posterior_and_contaminated_position_update(self) -> None:
        tracker = Tracker('filter')
        t = tracker.start(self.ref)
        plus, minus = t.p*.5, t.p*.5
        likelihood = np.ones((2,K))*.5
        for _ in range(8):
            b = self.rng.choice([-1,1], size=(32,5,4))
            pred, ids = t.offer(b, self.lottery)
            if t.window == 0:
                np.testing.assert_array_equal(pred, np.zeros(32))
            y = self.rng.choice([-1,1], size=len(ids))
            for row, label in zip(products(b)[ids], y):
                a = np.where(row == label,.98,.02)
                c = np.where(-row == label,.98,.02)
                likelihood *= [a,c]
                plus *= a
                minus *= c
            z = plus.sum()+minus.sum()
            t.feedback(y)
            np.testing.assert_allclose(t.pos, plus/z, atol=1e-13)
            np.testing.assert_allclose(t.neg, minus/z, atol=1e-13)
        old = tracker.mass.copy()
        tracker.finish(t)
        avg = likelihood.sum(0)
        weights = t.prior*((1-OUTLIER)*avg[t.which]+OUTLIER*avg.mean())
        np.testing.assert_allclose(tracker.fast, weights/weights.sum())
        np.testing.assert_allclose(tracker.mass, old+tracker.fast)
        with self.assertRaises(RuntimeError):
            tracker.finish(t)

    def test_teacher_and_state_boundaries(self) -> None:
        s = Tracker('active')
        for bad in ([1,2,3], [0,4,20], [-1,4,8]):
            with self.assertRaises(ValueError):
                s.start(np.array(bad))
        t = s.start(self.ref)
        with self.assertRaises(RuntimeError):
            s.start(self.ref)
        with self.assertRaises(ValueError):
            t.offer(self.bits, np.array([1,1]))
        t.offer(self.bits, self.lottery)
        with self.assertRaises(RuntimeError):
            s.finish(t)
        with self.assertRaises(RuntimeError):
            t.offer(self.bits, self.lottery)
        with self.assertRaises(ValueError):
            t.feedback(np.array([1]))
        t.feedback(np.array([-1,1]))
        self.assertEqual(t.n,2)

    def test_reserved_material_and_actual_transitions(self) -> None:
        for seed in range(13301,13333):
            ids, r, p = course(seed)
            self.assertEqual((len(r),len(set(ids))), (80,80))
            self.assertEqual((ids[:64],r[:64],p[:64]), schedule(seed))
            self.assertEqual([i for i in range(1,64) if p[i] != p[i-1]],[8,24,32,48,56])
            self.assertTrue(all(p[i] == p[8 if i<72 else 32] for i in range(64,80)))
            self.assertTrue(all(len({x//2 for x in rule[:3]}) == 3 for rule in r))


if __name__ == '__main__':
    unittest.main()
