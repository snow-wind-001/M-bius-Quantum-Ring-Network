"""Offline tests on synthetic instructions and hand-made scores, with no model calls."""
from __future__ import annotations

import unittest

import numpy as np

from analysis.sound39_text_check import audit
from experiments.sound39_text_data import corpus,parts
from experiments.sound39_text_encode import restore
from experiments.sound39_text_transfer import choose,extra
from mqr.studies.sound39_text import Reader,KEEP,design,lexical,store,chosen_clause


class LanguageTests(unittest.TestCase):
    def setUp(self):
        self.words = parts('看当前，量本点。不要那组，倒回四手，只算斜角。')
        self.raw = np.array([[.2,0.,.1],[.1,.3,-.2],[.2,.5,.6]])
        self.x = design(self.words,self.raw,0,'online')

    def test_native_permutation(self):
        target = np.array([-.4,.7,1.4])
        matrix = np.array([[np.roll(target,-j)+j for j in range(3)] for _ in range(2)])
        np.testing.assert_allclose(restore(matrix),target+1.)
        with self.assertRaises(ValueError):
            restore(np.zeros((2,2,3)))

    def test_two_writes_and_direct_equivalence(self):
        a,b = store(self.raw[1],self.raw[2])
        np.testing.assert_array_equal(a,self.raw[1])
        np.testing.assert_array_equal(b,self.raw[2])
        np.testing.assert_array_equal(self.x,design(self.words,self.raw,0,'direct'))
        order = [1,0,2]
        np.testing.assert_allclose(self.x[order],design(self.words,self.raw[:,order],0,'online'))

    def test_decline_and_receipt_gate(self):
        r = Reader()
        initial = r.w.copy()
        pred,buy = r.decide(self.x,False)
        self.assertFalse(buy)
        self.assertEqual(pred,int(self.x[:,0].argmax()))
        with self.assertRaises(RuntimeError):
            r.pay(1)
        r.decide(self.x,True)
        np.testing.assert_array_equal(r.w,initial)
        with self.assertRaises(RuntimeError):
            r.decide(self.x)
        with self.assertRaises(RuntimeError):
            r.seal()
        r.pay(0)
        with self.assertRaises(RuntimeError):
            r.pay(0)

    def test_conflicting_constraints(self):
        r = Reader()
        r.decide(self.x,True)
        r.pay(0)
        r.seal()
        self.assertEqual(len(r.anchors),1)
        limited = False
        for _ in range(15):
            r.decide(self.x,True)
            s = r.pay(1)
            limited |= s['scale']<1.
            for z,m in r.anchors:
                self.assertGreaterEqual(float((z@r.w-m).min()),-1.e-10)
        self.assertTrue(limited)

    def test_scope_gap(self):
        train,test = corpus()
        self.assertFalse(any(KEEP[1].search(parts(w)[-1]) for g in train for w,_ in g))
        self.assertTrue(all(KEEP[1].search(parts(g[6])[-1]) for g in test))
        self.assertTrue(all(KEEP[1].search(parts(g[2])[-1]) for g in extra()))
        for g in train:
            for w,_ in g:
                v = design(parts(w),self.raw,1,'online')
                self.assertTrue((v[:,9:11]==0).all())

    def test_symmetric_expert_update(self):
        self.assertEqual(choose(np.array([0,1,1,2]),np.zeros(4)),1)
        self.assertEqual(choose(np.array([0,1,1,2]),np.array([0,0,0,3])),2)
        self.assertEqual(chosen_clause(self.words,1),1)
        self.assertEqual(lexical('黑白各悔四手',0),2)
        self.assertEqual(lexical('黑白各悔两手',0),1)

    def test_offline_archive(self):
        audit()


if __name__=='__main__':
    unittest.main()
