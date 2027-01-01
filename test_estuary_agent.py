"""E21 protocol and deployment invariants. No model weights or network required."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from analysis.estuary_verify import test_case as verify_lesson
from experiments.estuary_live import Archive
from experiments.estuary_sleep import compile_policy, table
from experiments.keel_play import closest
from mqr.studies.estuary_agent import Bank, CoupledLesson, Diagnostic, Lesson
from mqr.studies.estuary_engine import Course


class TestAgent(unittest.TestCase):
    def test_exact(self):
        for cls in (Lesson,CoupledLesson):
            for value in verify_lesson(cls,101).values():
                self.assertLess(value,1.e-11)

    def test_prior(self):
        t = ('q',-1.,[('a',np.arange(8))],{},.6)
        left,right = [cls(*t) for cls in (Lesson,CoupledLesson)]
        np.testing.assert_allclose(left.state.signed,right.state.signed,atol=1.e-14)
        x = np.eye(8,dtype=np.int64)
        self.assertGreater(np.max(abs(left.infer(x,8).signed-right.infer(x,8).signed)),1.e-4)

    def test_evidence(self):
        p = Diagnostic()
        p.activate('a',np.eye(64)[0],'near',0.)
        for j in range(8):
            p.observe(j)
        correct_log = 0.
        for i in range(5):
            q = p.ask(i,list(range(20,32)),teach=True)
            v = p.pending[1]
            support = v if q.choice else ~v
            correct_log += np.log(.5+.44*p.current.state.signed[q.index]@(2.*support-1.))
            p.settle(True)
            self.assertAlmostEqual(p.current.log_ratio,correct_log-max(p.current.null),places=12)

    def test_rejected_label(self):
        p = Diagnostic()
        p.activate('z',np.eye(64)[0],'near',0.)
        for i in range(8):
            p.observe(i)
        p.ask(4,[12,21],teach=False)
        with self.assertRaises(ValueError):
            p.settle(False)
        self.assertEqual(p.paid,0)
        p.settle(None)
        p.ask(4,list(range(12)),teach=True)
        with self.assertRaises(ValueError):
            p.clear_board()
        with self.assertRaises(ValueError):
            p.activate('x',None,'near',0.)
        p.settle(None,skip=True)
        self.assertFalse(p.committed)
        self.assertEqual(p.current.paid,0)

    def test_shared_direction_and_sleep(self):
        b = Bank(max_blocks=2)
        x = np.eye(64)[0]
        for i,k in enumerate((x,(x+np.eye(64)[1])/2,x)):
            t = Lesson('near',1.,[],{},.5)
            b.install(str(i),k,t,t.state.signed)
            if i==1:
                t.state.signed *= .5
                b.write(t.state.signed)
        self.assertIsNone(b.blocks[0].matrix)
        self.assertEqual(b.sleeps,1)
        b.wake('1')
        np.testing.assert_allclose(b.read(),b.stats['1'].state.signed,atol=1.e-12)
        b.wake('0')
        np.testing.assert_allclose(b.read(),b.stats['0'].state.signed,atol=1.e-12)
        with self.assertRaises(ValueError):
            b.install('bad',x,t,t.state.signed)
        self.assertEqual(b.name,'0')
        self.assertEqual(b.wakes,1)

    def test_noisy_drafts(self):
        p = Diagnostic()
        for i in range(7):
            p.activate(str(i),np.eye(64)[i],'phrase',0.)
        self.assertEqual((len(p.drafts),p.rejected,len(p.bank.stats)),(4,3,0))
        self.assertFalse(p.words)
        with self.assertRaises(ValueError):
            p.activate('other',np.zeros(64),'q',1.)
        self.assertEqual(p.active,'6')

    def test_unsafe_rounding(self):
        x = np.zeros((8,8))
        y = x.copy()
        y[0,0] = 1.e-9
        self.assertEqual(len(table(y)),256)
        with self.assertRaises(ArithmeticError):
            compile_policy(x,y)

    def test_engine_pending(self):
        x = np.linspace(-1.,1.,14)
        p = Course(np.array([1.,-.7]))
        p.offer(x,0,False)
        with self.assertRaises(ValueError):
            p.settle(True)
        p.settle(None)
        prior = p.w.copy()
        q = Course(np.zeros(2),p)
        q.offer(x,1,True)
        q.settle(False)
        self.assertEqual(q.paid,1)
        np.testing.assert_array_equal(p.w,prior)
        self.assertGreater(np.linalg.eigvalsh(q.p).min(),0)


class Fake:
    def value(self, kind: str, text: str):
        return np.eye(64)[0] if kind=='keys' else -.5


class TestLive(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = Path(d.name)/'demo.e21'
        self.a = Archive(self.path,21083,Fake())

    def send(self, op, **kw):
        return self.a.handle(dict(version=self.a.version,op=op,**kw))

    def test_hidden_and_reload(self):
        for field in ('key','rule','mapping','direction','margin','private'):
            with self.assertRaises(ValueError):
                self.send('play',text='near',signal='alias',**{field:1})
        x = self.send('play',text='near',signal='alias')
        self.assertTrue(x['pending'])
        self.assertEqual(x,Archive(self.path,0,None).view())
        self.send('mark',correct=False)
        y = self.send('correct')
        self.assertEqual((y['paid'],y['correct'],y['corrections']),(1,1,1))
        self.assertEqual(y,Archive(self.path,0,None).view())
        self.assertFalse(y['adjustable'])
        with self.assertRaises(ValueError):
            self.send('correct')

    def test_teach_then_rephrase(self):
        rule = [2,4,0,6,7,1,3,5]
        def cycle(text):
            s = self.send('play',signal='word',text=text)
            if s['pending']:
                v = s['last']
                truth = closest(v['history'],v['pair'],rule[v['index']-1])
                s = self.send('mark',correct=v['move']==v['pair'][truth])
            if s['score'] is not None:
                self.send('next')
            return s
        for _ in range(48):
            if cycle('near')['learned']['done']:
                break
        self.assertTrue(self.a.tutor.model.done)
        m = self.a.tutor.model.response().copy()
        for _ in range(15):
            if cycle('closer')['meanings']>=2:
                break
        self.assertGreaterEqual(self.a.tutor.variants,2)
        np.testing.assert_array_equal(self.a.tutor.model.response(),m)
        self.assertEqual(Archive(self.path,0,None).view(),self.a.view())


if __name__=='__main__':
    unittest.main()
