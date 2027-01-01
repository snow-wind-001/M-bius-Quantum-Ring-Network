"""CPU-only tests for E31. No GTP, network access, or paid files."""
from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from experiments import arc_engine as sim
from experiments.arc_engine_score import Exam, times, transfer
from mqr.studies.arc_engine import DIM, L, R, RIDGE, Ranker, features, initial, rank_receipt
from mqr.studies.arc_engine_log import LogRanker
from mqr.studies.tidal_engine import public


class ArcEngineTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(31800)
        self.x = self.rng.normal(size=(16,DIM))
        self.ranks = rank_receipt([3.,1.,1.,2.]*4)

    def test_ordinal_compression(self):
        self.assertEqual(self.ranks, [2,0,0,1]*4)
        self.assertEqual(rank_receipt(list(range(16))), list(range(16)))
        self.assertEqual(rank_receipt([12.,5.,5.,9.]*4), self.ranks)

    def test_no_change_on_ties(self):
        for kind in (Ranker, LogRanker):
            learner = kind()
            before = learner.w.copy(), learner.precision.copy()
            self.assertEqual(learner.learn(self.x, 0),0.)
            self.assertEqual(learner.learn(self.x, [0]*16),0.)
            self.assertEqual(learner.updates, 0)
            np.testing.assert_array_equal(before[0], learner.w)
            np.testing.assert_array_equal(before[1], learner.precision)

    def test_ridge_optimum(self):
        learner = Ranker()
        learner.learn(self.x, self.ranks)
        rank = np.array(self.ranks)
        g = RIDGE*(learner.w-initial())
        for i,j in zip(L,R):
            if rank[i] == rank[j]:
                continue
            d = self.x[j]-self.x[i]
            g += d*(d@learner.w-np.sign(rank[j]-rank[i]))/120.
        np.testing.assert_allclose(g,0.,atol=1.e-13)

    def test_logistic_first_step(self):
        learner = LogRanker()
        before = learner.w.copy()
        d = self.x[1]-self.x[0]
        learner.learn(self.x, 1)
        q = 1./(1.+np.exp(-(d@before)))
        expected = d*(1-q)/(.2+q*(1-q)*(d@d))
        np.testing.assert_allclose(learner.w-before,expected,atol=1.e-13)

    def test_constraints_and_updates(self):
        for kind in (Ranker,LogRanker):
            learner = kind()
            for _ in range(15):
                x = self.rng.normal(size=self.x.shape)
                learner.learn(x, 2*learner.propose(x,[7,1])[0]-1)
            learner.switch()
            self.assertEqual(len(learner.fixed),3)
            self.assertFalse(learner.history)
            w = learner.w.copy()
            for _ in range(10):
                learner.learn(self.rng.normal(size=self.x.shape), self.ranks)
            self.assertGreater(np.linalg.norm(w-learner.w),1.e-4)
            np.testing.assert_allclose(learner.fixed @ learner.w, learner.targets, atol=1.e-12)

    def test_history_removed(self):
        y = features(self.x, True)
        self.assertEqual(int((y == 0).sum()),16*15)
        self.assertTrue((self.x != 0).all())

    def test_failure_and_persistence(self):
        a,b = times(np.array([[.8,.7,.8],[.8,.8,.8],[.7,.7,.7],[.5,.8,.5]]))
        self.assertEqual(a.tolist(),[0,0,3,1])
        self.assertEqual(b.tolist(),[2,0,3,3])

    def test_cost_ratio(self):
        self.assertIsNone(transfer([0,1,49],[0,49,2])['ratio'])
        result = transfer([0,2,49],[1,4,49])
        self.assertEqual(result['ratio'],.75)
        self.assertEqual(result['pairs'],2)

    def test_ordinal_permutation(self):
        perm = self.rng.permutation(16)
        for kind in (Ranker, LogRanker):
            a, b = kind(), kind()
            a.learn(self.x, self.ranks)
            b.learn(self.x[perm],np.array(self.ranks)[perm].tolist())
            np.testing.assert_allclose(a.w,b.w,atol=1.e-12)

    def test_order_game_then_teacher_then_update(self):
        events = []

        class Student(Ranker):
            def propose(self, x, pair):
                events.append('predict')
                return super().propose(x, pair)

            def learn(self, x, receipt):
                events.append('learn')
                self.received = receipt
                return super().learn(x,receipt)

        def grade(_, original, choices, previous):
            self.assertEqual(events[-1],'predict')
            self.assertEqual(len(board.move_history),len(original.move_history)+1)
            self.assertIn(board.move_history[-1], choices[:2])
            events.append('grade')
            return [float(i) for i in range(16)]

        keys = {v:{'code':0} for v in sim.TEXT[0]}
        for j in (1,12):
            model = Student()
            board, delay = sim.beginning(4,j,None)
            events.clear()
            with patch.object(sim,'beginning',return_value=(board,delay)), patch.object(sim,'grade',grade):
                result = sim.game(31703,j,0,model,keys,None,None)
            self.assertEqual(result['history'][-2:],[100,100])
            self.assertEqual(model.updates,0 if j==12 else 8)
            self.assertEqual(events,(['predict','grade'] if j==12 else ['predict','grade','learn'])*8)

    def test_exam_clusters(self):
        e = sim.panel(27,0,None,{'p':[0.,0.,1.,2.]*4})
        exam = Exam([e])
        learner = Ranker()
        strict, positive = exam.correct(learner.w[None,:],False)
        self.assertEqual(strict.shape,(1,1))
        self.assertTrue(0 <= positive[0] <= strict[0,0] <= exam.strict.sum())
        self.assertEqual(exam.positive.sum(),16)
        self.assertEqual(exam.strict.sum(),80)

    def test_original_prior(self):
        board, d = sim.beginning(4,4,None)
        choices = sim.menu(board,sim.random.Random(17),16)
        profile = features(public(board,d,choices[:2])[0][choices])
        self.assertEqual(Ranker().propose(profile,choices)[0],
                         LogRanker().propose(profile,choices)[0])


if __name__ == '__main__':
    unittest.main()
