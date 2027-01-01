"""Clock-free controller, archive, and classroom integrity checks for E34."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.quay_classroom import Journal
from mqr.studies.loom_filter import unit
from mqr.studies.quay_price import Priced, value
from mqr.studies.quay_late import Late, reward
from mqr.studies.quay_stream import Stream
from mqr.studies.quay_student import probabilities


class Offline:
    def encode(self, j, text):
        return np.eye(6)[len(text)%6].tolist()

    def reply(self, board):
        return int(board.legal_moves(include_pass=False)[0])


class Classroom(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)/'test.bin'
        self.j = Journal(self.path,34193,Offline())

    def send(self, op, text=None, correct=None):
        return self.j.handle(dict(op=op,version=self.j.version,text=text or ['ab','cd'],correct=correct))

    def test_secret_until_graded_and_reload(self):
        row = self.send('ask')
        self.assertFalse(set(('options','reply','reference','move')).intersection(row['last']))
        other = Journal(self.path,1,Offline())
        self.assertEqual(other.view(),row)
        self.send('mark',correct=True)
        with self.assertRaises(ValueError):
            self.j.handle(dict(op='ask',version=row['version']))
        self.assertEqual(self.send('correct')['paid'],1)
        self.assertEqual(Journal(self.path,1,Offline()).view(),self.j.view())
        self.assertEqual(self.j.tutor.cold.paid,self.j.tutor.student.paid)

    def test_unseen_blind_does_not_change_training(self):
        self.send('teach')
        self.send('mark',correct=True)
        self.send('seal')
        other = deepcopy(self.j.tutor)
        self.assertTrue(self.send('test',['longer','new'])['testing'])
        self.send('mark',correct=False)
        self.send('correct')
        self.assertEqual(self.j.tutor.bank,other.bank)
        self.assertEqual(self.j.tutor.tests[(0,'longer'),(1,'new')][2],1)
        self.assertEqual(self.j.tutor.rng.getstate(),other.rng.getstate())
        self.assertEqual(self.j.tutor.total,other.total)
        self.assertEqual(self.j.tutor.board.move_history,other.board.move_history)
        for name in ('student','cold'):
            a,b = getattr(other,name),getattr(self.j.tutor,name)
            np.testing.assert_array_equal(a.memory.rows,b.memory.rows)
            self.assertEqual(a.paid,b.paid)
            for k in a.axes:
                np.testing.assert_array_equal(a.axes[k].root.factor,b.axes[k].root.factor)
        self.assertEqual(Journal(self.path,2,Offline()).view(),self.j.view())

    def test_no_learning_from_skip(self):
        self.send('ask')
        self.send('skip')
        self.assertEqual(self.j.view()['paid'],0)
        with self.assertRaises(ValueError):
            self.send('seal')
        with self.assertRaises(ValueError):
            self.send('mark',correct=True)

    def test_exact_ledger_and_double_pass(self):
        for i in range(16):
            self.send('teach')
            self.send('mark',correct=i%2==1)
        self.assertTrue(self.j.tutor.board.game_over)
        self.assertEqual(self.j.view()['games'],1)
        self.assertGreater(self.send('seal')['used'],0)
        with self.assertRaises(ValueError):
            self.send('teach')
        self.assertEqual(self.send('ask',['word','x'])['total'],17)
        self.assertEqual(Journal(self.path,2,Offline()).view(),self.j.view())

    def test_late_classroom_uses_independent_archive(self):
        self.j = Journal(self.path,34193,Offline(),'D')
        probes = []
        for i in range(32):
            state = self.send('teach' if i<12 else 'ask')
            if state['pending']:
                if i>=12:
                    probes.append(self.j.tutor.last['probe']!=self.j.tutor.last['options'])
                self.send('mark',correct=i%3==1)
        self.assertTrue(any(probes))
        self.assertEqual(self.send('seal')['used'],9)
        self.assertEqual(Journal(self.path,2,Offline(),'D').view(),self.j.view())
        with self.assertRaises(ValueError):
            Journal(self.path,2,Offline(),'A')


class CarryTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(340127)
        self.args = [np.arange(6),{(1,2):np.eye(36)[0],(3,4):np.eye(36)[1]}]

    def test_no_drift_on_return(self):
        s = Stream(*self.args)
        s.listen((1,2))
        np.testing.assert_allclose(s.pooled(),.25)
        for _ in range(16):
            s.propose(self.rng.normal(size=12),force=True)
            s.settle(True)
        target = .72*s.pooled()+.07
        s.seal()
        s.listen((1,2))
        s.propose(np.ones(12))
        s.settle(None)
        s.listen((3,4))
        np.testing.assert_allclose(s.pooled(),target,atol=1.e-14)

    def test_expected_reward_by_counterfactual_updates(self):
        s = Priced(*self.args)
        s.listen((1,2))
        for i in range(20):
            b = s.belief
            stats = b.predict(unit(self.rng.normal(size=12)))
            proposed = value(b,stats)
            self.assertGreaterEqual(proposed,-1.e-12)
            p = probabilities(stats[1])
            mean = b.pi @ b.m
            estimates = []
            for y in (0,1):
                copy = deepcopy(b)
                copy.learn((p,*stats[1:]),bool(y))
                estimates.append(np.linalg.norm(copy.pi @ copy.m))
            expected = np.array([1-b.pi@p,b.pi@p])@estimates-np.linalg.norm(mean)
            self.assertAlmostEqual(proposed,float(expected),places=12)
            b.learn(stats,bool(i%2))

    def test_rejected_purchase_does_not_see_answer(self):
        s = Priced(*self.args,'twelve')
        s.listen((1,2))
        for _ in range(12):
            s.propose(self.rng.normal(size=12),force=True)
            s.settle(True)
        before = s.w.copy()
        self.assertFalse(s.propose(np.zeros(12))[1])
        with self.assertRaises(ValueError):
            s.settle(False)
        s.settle(None)
        self.assertEqual(s.paid,12)
        np.testing.assert_array_equal(s.w,before)

    def test_late_questions_match_expected_value(self):
        s = Late(*self.args)
        s.listen((1,2))
        for i in range(16):
            s.propose(self.rng.normal(size=12),force=True)
            contrasts = self.rng.normal(size=(28,12))
            b = s.belief
            scores = [value(b,b.predict(unit(x))) for x in contrasts]
            np.testing.assert_allclose(scores,reward(b,contrasts),atol=1.e-12)
            index = s.select(contrasts,17)
            if i>=12:
                self.assertEqual(np.argmax(scores),index)
            s.settle(bool(i%2))

    def test_late_gate_before_the_answer(self):
        s = Late(*self.args)
        s.listen((1,2))
        for _ in range(12):
            s.propose(np.eye(12)[0],force=True)
            s.settle(True)
        self.assertFalse(s.propose(np.eye(12)[0])[1])
        with self.assertRaises(ValueError):
            s.select(np.eye(12),18)
        s.settle(None)
        self.assertEqual(s.paid,12)


if __name__=='__main__':
    unittest.main()
