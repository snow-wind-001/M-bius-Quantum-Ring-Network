"""E32 isolated behavior checks. Teacher and game timing use local stubs only."""
from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from experiments import loom_engine as sim
from experiments.loom_engine_score import draw, paid_times
from mqr.studies.arc_engine import initial, rank_receipt
from mqr.studies.loom_engine import BASE, D, Learner, Schedule, extend


class LocalTeacher:
    def __init__(self, board=None):
        self.calls = []
        self.board = board

    def raw_policy(self, original):
        self.calls.append(len(original.move_history))
        if self.board is not None and self.board.move_history[:-1] != original.move_history:
            raise AssertionError('teacher requested before a move was committed')
        return list(range(100))


class LoomEngineTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(32911)
        self.rows = self.rng.normal(size=(16,129))
        self.x = extend(self.rows)
        self.model = Learner()
        self.keys = {text:{'code':0} for text in sim.TEXT[0]}

    def test_starting_rule_and_precision(self):
        self.assertEqual(self.x.shape,(16,D))
        np.testing.assert_allclose(self.x@self.model.w,self.rows@initial(),atol=1.e-13)
        np.testing.assert_array_equal(np.diag(self.model.precision),BASE)
        self.assertGreater(BASE.min(),0.)
        self.assertEqual(self.model.size(),8*(D*D+2*D))

    def test_variance_and_merit_are_public(self):
        w = self.model.w.copy()
        before,merit = self.model.utility(self.x)
        self.assertAlmostEqual(before,1.,places=12)
        self.assertGreater(merit,0.)
        np.testing.assert_array_equal(w,self.model.w)
        self.model.learn(self.x,list(range(16)))
        after,_ = self.model.utility(self.x)
        self.assertTrue(0.<after<before)

    def test_variance_constant_under_reordering(self):
        self.model.learn(self.x,list(range(16)))
        a = self.model.utility(self.x)
        b = self.model.utility(self.x[self.rng.permutation(16)])
        np.testing.assert_allclose(a,b,atol=1.e-13)

    def test_exact_quota_and_forced_tail(self):
        for k in range(1,9):
            schedule = Schedule(k,1.)
            for merit in (0.,2.):
                ok = []
                for i in range(8):
                    ok.append(schedule.buy(merit,sum(ok),i))
                self.assertEqual(sum(ok),k)
                expected = [True]*k+[False]*(8-k)
                self.assertEqual(ok,expected if merit>1. else expected[::-1])

    def test_lagged_quota_can_increase(self):
        s = Schedule()
        for variance,k in ((.18,8),(.09,4),(.01,1),(.20,8)):
            s.finish([[variance,i] for i in range(8)])
            self.assertEqual(s.k,k)
            self.assertAlmostEqual(s.threshold,(1-k/8)*7)

    def test_multi_boundary_score_invariance(self):
        for t in range(2):
            for _ in range(10):
                mat = extend(self.rng.normal(size=(16,129)))
                label = 2*self.model.propose(mat,[5,7])[0]-1
                self.model.learn(mat,label)
            self.model.protect(last=t==1)
            self.assertEqual(len(self.model.targets),3*(t+1))
        w = self.model.w.copy()
        self.model.learn(self.x,list(range(16)))
        self.assertGreater(np.linalg.norm(w-self.model.w),.001)
        np.testing.assert_allclose(self.model.fixed@self.model.w,self.model.targets,atol=1.e-12)

    def test_skip_never_calls_teacher(self):
        board,delay = sim.beginning(101,1,None)
        teacher = LocalTeacher(board)

        class AfterAction(Schedule):
            def buy(self, merit, used, turn):
                if len(board.move_history) != sim.AT[turn]+1:
                    raise AssertionError('purchase decided before the move')
                return super().buy(merit,used,turn)

        schedule = AfterAction(2,1.e99)
        with patch.object(sim,'beginning',return_value=(board,delay)):
            g = sim.game(32812,1,2,'active',self.model,schedule,None,self.keys,teacher,None)
        self.assertEqual(teacher.calls,list(sim.AT[-2:]))
        self.assertEqual(g['history'][-2:],[100,100])
        self.assertEqual([r['p'] is None for r in g['events']],[True]*6+[False]*2)
        self.assertEqual(self.model.updates,2)

    def test_replay_never_requests_a_missing_label(self):
        teacher = LocalTeacher()
        record = sim.game(32805,1,0,'active',self.model,Schedule(3,0.),None,self.keys,teacher,None)
        replayed = sim.game(32805,1,0,'active',Learner(),Schedule(3,0.),None,self.keys,None,record)
        self.assertEqual(record,replayed)
        self.assertEqual(len(teacher.calls),3)

    def test_fixed_controls_share_random_order(self):
        early = set(sim.pick_times(3,32805,5))
        baseline = set(sim.pick_times(5,32805,5))
        late = set(sim.pick_times(7,32805,5))
        self.assertTrue(early < baseline < late)

    def test_no_audit_updates_or_budget_effect(self):
        teacher = LocalTeacher()
        weights = self.model.w.copy()
        scheduler = Schedule(3,1.25)
        record = sim.game(32810,6,0,'active',self.model,scheduler,None,self.keys,teacher,None)
        self.assertEqual(teacher.calls,list(sim.AT))
        self.assertEqual(record['quota'],0)
        self.assertFalse(record['recent'])
        self.assertEqual(scheduler,Schedule(3,1.25))
        np.testing.assert_array_equal(weights,self.model.w)

    def test_same_quota_comparator_uses_no_current_label(self):
        teacher = LocalTeacher()
        g = sim.game(32806,3,1,'random',self.model,Schedule(),3,self.keys,teacher,None)
        self.assertEqual(teacher.calls,[sim.AT[k] for k in sorted(sim.pick_times(3,32806,3))])
        self.assertEqual(sum(e['buy'] for e in g['events']),3)

    def test_all_ties_paid_but_do_not_move(self):
        receipt = rank_receipt([0.]*16)
        w = self.model.w.copy()
        self.assertEqual(self.model.learn(self.x,receipt),0.)
        self.assertEqual(self.model.updates,0)
        np.testing.assert_array_equal(w,self.model.w)

    def test_cost_uses_paid_count_and_common_censoring(self):
        rates = np.zeros((4,49))+.75
        rates[0] = .8
        rates[1,6:] = .8
        rates[2,6:10] = .85
        rates[2,24:] = .81
        bills = np.zeros(48,int)
        bills[[5,9,23]] = 1
        first,stable = paid_times(rates,bills)
        self.assertEqual(first.tolist(),[0,1,1,49])
        self.assertEqual(stable.tolist(),[0,1,3,49])

    def test_paired_student_resampling(self):
        orders = np.array(list(sim.ORDERS)*2)
        users,panels = draw(orders)
        np.testing.assert_allclose(users[:,:6]+users[:,6:],1/6.)
        np.testing.assert_allclose(panels.sum(1),sim.N)


if __name__ == '__main__':
    unittest.main()
