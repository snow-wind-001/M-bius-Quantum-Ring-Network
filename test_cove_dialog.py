"""E36 Taskmaster arm. Offline tests, no checkpoint or human transcript access."""
from __future__ import annotations

import unittest

import numpy as np

from analysis.cove_dialog_score import assess, n80, run_student
from experiments.cove_dialog import match, questions
from mqr.studies.cove_dialog import Calibrator, features, givens


class TestCoveDialog(unittest.TestCase):
    def test_match_on_field_turn_id_and_text(self):
        def row(k,uid,key,n):
            return (k,uid,key,[None]*n)
        records = [row('d.f.accept',0,0,3),row('d.f',1,1,4),row('d.g',2,2,3),
                   row('d.f',0,3,3),row('d.f',3,0,3),row('d.f',4,4,3)]
        groups = match(records)
        self.assertEqual(len(groups['d']),1)
        self.assertEqual(groups['d'][0][1][1],4)

    def test_prompt_order(self):
        qs = questions(('a','z'))
        self.assertEqual(len(qs),6)
        self.assertNotIn('Customer: z',qs[0])
        self.assertNotIn('Agent: a',qs[2])
        self.assertIn('Customer: z',qs[4])
        self.assertIn('Agent: a',qs[4])
        self.assertEqual(qs[0].splitlines()[-3][3:],qs[1].splitlines()[-2][3:])

    def test_rotation_is_lossless_and_resets(self):
        rng = np.random.default_rng(3611)
        x = rng.normal(size=(11,3))
        cue = np.ones(11)
        design = features(x,cue)
        np.testing.assert_array_equal(design[:,1:4],x)
        np.testing.assert_allclose(np.linalg.norm(design[:,1:3],axis=1),
                                   np.linalg.norm(x[:,:2],axis=1),atol=1e-12)
        np.testing.assert_array_equal(features(x,cue,'noagent')[:,[1,3,4]],0)
        np.testing.assert_array_equal(design[4:5],features(x[4:5],cue[4:5]))

    def test_rotation_factor(self):
        x = np.random.default_rng(3612).normal(size=(100,6))
        r = np.sqrt(2.)*np.eye(6)
        for row in x:
            givens(r,row)
        np.testing.assert_allclose(r.T@r,2*np.eye(6)+x.T@x,atol=2e-12,rtol=1e-13)
        np.testing.assert_array_equal(np.tril(r,-1),0.)

    def test_receipt_is_single_use(self):
        head = Calibrator()
        x = np.array([1.,1.,0.,0.,0.,0.])
        before = head.w.copy()
        pred,buy = head.decide(x)
        self.assertTrue(buy)
        self.assertEqual(pred,1)
        np.testing.assert_array_equal(before,head.w)
        with self.assertRaises(RuntimeError):
            head.decide(x)
        with self.assertRaises(RuntimeError):
            head.seal()
        head.update(-1)
        self.assertEqual(head.predict(x),-1)
        with self.assertRaises(ValueError):
            head.update(-1)
        head.decide(x,False)
        with self.assertRaises(ValueError):
            head.update(1)

    def test_anchor_crossing(self):
        a = np.array([1.,0.,0.,0.,0.,0.])
        head = Calibrator()
        head.decide(a,True)
        head.update(1)
        head.seal()
        self.assertEqual(len(head.constraints),1)
        before = a@head.w
        head.decide(a,True)
        state = head.update(-1)
        self.assertTrue(state['limited'])
        self.assertGreaterEqual(a@head.w,.5*before)
        self.assertLess(a@head.w,before)
        self.assertAlmostEqual(state['scale'],.475)

    def test_blind_labels_cannot_change_updates(self):
        x = np.random.default_rng(3613).normal(size=(28,6))
        y = np.tile([1,-1],14)
        courses = [(row[:6],row[6:]) for row in np.arange(28).reshape(2,14)]
        left = run_student(x,y,courses,'main')
        for _,quiz in courses:
            y[quiz] *= -1
        right = run_student(x,y,courses,'main')
        np.testing.assert_array_equal(left['weights'],right['weights'])
        self.assertEqual(left['purchases'],right['purchases'])
        self.assertEqual(left['steps'],right['steps'])

    def test_failure_and_sustained(self):
        self.assertEqual(n80([1.,.5,.7]),(0,7))
        self.assertEqual(n80([.7]),(7,7))
        self.assertEqual(n80([.7,.8,.7,.9,.8]),(1,3))

    def test_complete_direct_control(self):
        rng = np.random.default_rng(3614)
        x = rng.uniform(-1.,1.,size=(140,3))
        y = np.tile([1,-1],70)
        cues = rng.choice([-1.,1.],size=140)
        courses = [[(row[:6],row[6:]) for row in s]
                   for s in np.arange(len(x)).reshape(2,5,14)]
        result = assess(x,cues,cues,y,courses)
        self.assertTrue(result['direct_match'])
        self.assertLess(result['direct_error'],1e-12)
        self.assertEqual(result['metrics']['full']['paid_total'],60)
        self.assertEqual(result['metrics']['main']['paid_total'],
                         result['metrics']['same_receipts']['paid_total'])
        courses[0][0][0][0] = 3
        with self.assertRaises(ValueError):
            assess(x,cues,cues,y,courses)


if __name__=='__main__':
    unittest.main()
