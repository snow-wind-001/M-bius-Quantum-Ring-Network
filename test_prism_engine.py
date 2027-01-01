"""E33. Deterministic channel separation and preconditioning checks without an engine."""
from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from experiments import prism_engine as sim
from mqr.studies.arc_engine import rank_receipt
from mqr.studies.loom_engine import BASE, D, extend
from mqr.studies.prism_engine import GAIN, Student, center, directions, information
from mqr.studies.tidal_engine import public


def message(policy: np.ndarray, ownership: np.ndarray) -> str:
    def grid(a):
        return '\n'.join(' '.join(f'{x:.6f}' for x in row) for row in a.reshape(10,10))
    return ('probabilities: \n'+grid(policy)+'\npass probabilities: 0\nownership: \n'
            +grid(ownership)+'\n')


class LocalTeacher:
    def __init__(self):
        self.calls = []
        self.response = message(np.arange(100)*.0001,np.arange(99,-1,-1)*.01)

    def sync_board(self,b):
        self.calls.append(len(b.move_history))

    def command(self,command):
        if command!='sayuri-raw_nn':
            raise AssertionError('unknown request')
        return self.response


class PrismEngineTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(33902)
        self.x = extend(self.rng.normal(size=(16,129)))

    def test_integer_neighbor_mean(self):
        p = np.arange(100)/10000.
        o = (np.arange(100)-50)/100.
        fields = sim.channels(message(p,o))
        self.assertEqual(fields.shape,(3,100))
        self.assertEqual(fields[0,28],2800)
        self.assertEqual(fields[1,19],-310000)
        self.assertEqual(fields[2,0],6*(fields[1,1]+fields[1,10]))
        self.assertEqual(fields[2,3],4*fields[1,[2,4,13]].sum())
        self.assertEqual(fields[2,58],3*fields[1,[57,59,48,68]].sum())

    def test_independent_task_channel(self):
        b,_ = sim.beginning(33911,0,None)
        e = LocalTeacher()
        points = list(range(16))
        receipt = sim.receipt(e,b,points,None)
        self.assertEqual(receipt[0],points)
        self.assertEqual(receipt[1],points[::-1])
        for t in range(3):
            self.assertEqual(sim.receipt(e,b,points,t),receipt[t])

    def test_neighbor_answers_not_identified_by_point_ranks(self):
        o = np.zeros(100)
        old = sim.channels(message(o,o))
        o[1],o[98] = 1.,-1.
        new = sim.channels(message(np.zeros(100),o))
        np.testing.assert_array_equal(new[:2,[0,99]],old[:2,[0,99]])
        self.assertNotEqual(new[2,0],new[2,99])

    def test_woodbury_identity(self):
        u = directions([self.rng.normal(size=D),self.rng.normal(size=D)])
        p = np.diag(1./BASE)+GAIN*u@u.T
        np.testing.assert_allclose(information(u)@p,np.eye(D),atol=1.e-12)
        self.assertGreater(np.linalg.eigvalsh(information(u)).min(),0.)

    def test_repeated_readouts_still_invertible(self):
        a = self.rng.normal(size=D)
        u = directions([a,a])
        self.assertGreater(np.linalg.eigvalsh(information(u)).min(),0.)

    def test_whitened_gram_is_preserved(self):
        inputs = [self.rng.normal(size=D) for _ in range(2)]
        u,v = directions(inputs),directions(inputs,111)
        np.testing.assert_allclose((u.T*BASE)@u,(v.T*BASE)@v,atol=1.e-13)
        self.assertFalse(np.array_equal(u,v))

    def test_shared_task_start_and_different_update(self):
        learners = [Student(mode,112,0) for mode in ('bridge','cold','permuted')]
        for s in learners:
            s.learn(0,self.x,list(range(16)))
            s.switch(2,False)
            np.testing.assert_array_equal(s.read(2),center(2))
            s.learn(2,self.x,list(reversed(range(16))))
        for other in learners[1:]:
            self.assertGreater(np.linalg.norm(learners[0].read(2)-other.read(2)),1.e-6)

    def test_old_head_isolated(self):
        pupil = Student('bridge',11,1)
        pupil.learn(1,self.x,list(range(16)))
        old = pupil.read(1).copy()
        for t in (2,0):
            pupil.switch(t,t==0)
            pupil.learn(t,self.x,list(reversed(range(16))))
        np.testing.assert_array_equal(old,pupil.read(1))

    def test_one_head_constrains_old_scores(self):
        pupil = Student('carry',1,0)
        for t in (0,1,2):
            if t:
                pupil.switch(t,t==2)
            for _ in range(8):
                x = extend(self.rng.normal(size=(16,129)))
                labels = rank_receipt(x@pupil.read(t))
                pupil.learn(t,x,labels)
        self.assertEqual(len(pupil.model.targets),6)
        np.testing.assert_allclose(pupil.model.fixed@pupil.read(2),pupil.model.targets,atol=1.e-12)

    def test_color_prior_matches_public_channels(self):
        b,d = sim.beginning(103,0,None)
        ids = sim.menu(b,sim.random.Random(33),16)
        x = extend(public(b,d,ids[:2])[0][ids])
        from mqr.studies.reef_engine import NEAR
        score = NEAR[ids]@np.array(b.board)/4.
        for t in (1,2):
            np.testing.assert_allclose(x@center(t),score,atol=1.e-7)

    def test_paid_depth_balance(self):
        for stage in range(3):
            masks = np.array([[sim.purchase(7*stage+j,k) for k in range(8)] for j in range(6)])
            np.testing.assert_array_equal(masks.sum(1),[4]*6)
            np.testing.assert_array_equal(masks.sum(0),[3]*8)
            self.assertFalse(any(sim.purchase(7*stage+6,k) for k in range(8)))

    def test_real_action_precedes_single_receipt(self):
        b,d = sim.beginning(83,0,None)
        teacher = LocalTeacher()
        request = sim.receipt
        def timed(e,original,points,t):
            self.assertEqual(b.move_history[:-1],original.move_history)
            self.assertIn(b.move_history[-1],points[:2])
            return request(e,original,points,t)
        with patch.object(sim,'beginning',return_value=(b,d)),patch.object(sim,'receipt',timed):
            g = sim.play(33903,0,[0,1,2],Student('bridge',33903,0),teacher,None)
        self.assertEqual(teacher.calls,list(sim.AT[::2]))
        self.assertEqual(g['history'][-2:],[100,100])
        for e in g['events']:
            self.assertEqual(e['ranks'] is not None,e['buy'])
            if e['buy']:
                self.assertEqual(len(e['ranks']),16)

    def test_no_feedback_on_return(self):
        s = Student('bridge',13,0)
        s.switch(1,False)
        s.switch(2,True)
        old = [s.read(t).copy() for t in (0,1,2)]
        teacher = LocalTeacher()
        g = sim.play(33904,21,[0,1,2],s,teacher,None)
        self.assertEqual(len(teacher.calls),8)
        self.assertTrue(all(e['step']==0. and not e['buy'] for e in g['events']))
        for t in (0,1,2):
            np.testing.assert_array_equal(old[t],s.read(t))


if __name__=='__main__':
    unittest.main()
