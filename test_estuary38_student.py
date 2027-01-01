"""Offline E38 checks of active querying, finite-step protection and lifecycle semantics."""
import unittest

import numpy as np

from mqr.studies.estuary38_cache import LocalCouncil
from mqr.studies.estuary38_general import Adaptive
from mqr.studies.estuary38_student import (
    BASIS, Book, CONDITIONAL, HYP, K, L, Q, R, Student, likelihood, protect,
)


class EstuaryStudentTest(unittest.TestCase):
    def test_antipodes_and_information_gain(self) -> None:
        # Constant conditional means need not imply identical informative questions.
        np.testing.assert_allclose(CONDITIONAL @ HYP, 0., atol=1.e-14)
        s = Student()
        s.begin((1,))
        rng = np.random.default_rng(381)
        x = rng.uniform(-1., 1., (16,3))
        s.p = rng.dirichlet(np.ones(K))
        initial = s.gain(x)
        self.assertGreater(np.ptp(initial), 0.1)
        s.update(x[1]-x[3], 0)
        p = s.p @ s.cond
        mu = p @ HYP
        before = s.cond.copy()
        direct = []
        for d in x[R]-x[L]:
            total = 0.
            for sign in (-1., 1.):
                joint = p * likelihood(sign*d)
                total += joint.sum() * np.linalg.norm((joint / joint.sum()) @ HYP - mu)**2
            direct.append(total)
        np.testing.assert_allclose(s.gain(x), direct, rtol=1.e-11, atol=1.e-13)
        i, _, buy, _ = s.choose(x, list(range(16)))
        k = np.argmax(direct)
        self.assertEqual(i, [L[k], R[k]])
        self.assertTrue(buy)
        np.testing.assert_array_equal(s.cond, before)
        self.assertEqual(len(s.cards), 1)

    def test_growth_preserves_every_old_packet(self) -> None:
        np.testing.assert_allclose(np.linalg.matrix_power(Q,6), -np.eye(6), atol=2.e-14)
        np.testing.assert_allclose(BASIS @ BASIS.T, np.eye(6), atol=2.e-14)
        a,b = Book(), Book(True)
        rng = np.random.default_rng(382)
        for j in range(14):
            m = rng.normal(size=(K,3))
            row = rng.normal(size=3)
            for book in (a,b):
                book.add((j,),m,row,float(j))
            self.assertEqual(len(a.blocks), j//6+1)
            for key in a.keys:
                for aa,bb in zip(a.read(key),b.read(key),strict=True):
                    np.testing.assert_allclose(aa,bb,rtol=0.,atol=2.e-13)
        for aa,bb in zip(a.constraints(),b.constraints(),strict=True):
            np.testing.assert_allclose(aa,bb,rtol=0.,atol=2.e-13)

    def test_finite_step_constraints(self) -> None:
        p = np.array([.5,.25,.25])
        raw = np.array([.03,.07,.90])
        guard = np.eye(3)[:2]
        lower = np.array([.4,.2])
        new, n = protect(raw,p,guard,lower)
        self.assertGreater(n,0)
        np.testing.assert_allclose(new,[.4,.2,.4],rtol=0.,atol=4.e-11)
        self.assertEqual(protect(p,p,guard,lower)[1],0)
        # An almost parallel simplex face forces a finite-iteration safe fallback.
        new,n = protect(raw,p,np.array([[1.,1.,.999]]),np.array([.9997]))
        self.assertEqual(n,-1)
        np.testing.assert_array_equal(new,p)

    def test_recall_guards_and_reset(self) -> None:
        rng = np.random.default_rng(383)
        for cls in (Student,Adaptive):
            live,table,reset = cls(),cls(direct=True),cls('solo')
            for j in range(9):
                for s in (live,table,reset):
                    s.begin((j,))
                    np.testing.assert_allclose(s.mean(),0.)
                np.testing.assert_allclose(reset.p,1./len(reset.p))
                for _ in range(6):
                    d,bit = rng.normal(size=3),int(rng.integers(2))
                    for s in (live,table,reset):
                        s.update(d,bit)
                        self.assertTrue(np.all(s.a@s.p>=s.b-1.e-9))
                for s in (live,table,reset):
                    s.seal()
                if j==0:
                    old = reset.recall((0,))
                np.testing.assert_allclose(reset.recall((0,)),old,atol=1.e-13)
                for key in live.book.keys:
                    np.testing.assert_allclose(live.recall(key),table.recall(key),atol=1.e-8)

    def test_equal_scores_follow_menu_in_general(self) -> None:
        s = Adaptive()
        s.begin((0,))
        self.assertEqual(s.choose(np.zeros((16,3)),list(reversed(range(16))))[:3],
                         ([0,1],0,False))

    def test_rejection_changes_no_transfer_state(self) -> None:
        s = Student()
        s.begin(('old',))
        s.update(np.array([.6,.8,0.]),1)
        s.seal()
        p,archive = s.p.copy(),s.book.blocks[0].copy()
        c = LocalCouncil(s)
        expected = {}
        for k in range(7):
            c.begin((k,))
            d = np.array([1.,.3,.2])
            for bit in (0,1,0):
                c.update(d,bit)
            expected[k] = c.mean()
            self.assertGreater(np.linalg.norm(expected[k]),.01)
            self.assertEqual(c.seal()['choice'],'freeze')
            self.assertEqual(len(c.banks),1)
            np.testing.assert_array_equal(c.banks[0].p,p)
            np.testing.assert_array_equal(c.banks[0].book.blocks[0],archive)
            for j in expected:
                np.testing.assert_allclose(c.recall((j,)),expected[j],atol=1.e-14)
        self.assertEqual(len(c.local),2)


if __name__=='__main__':
    unittest.main()
