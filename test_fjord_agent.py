"""E22 offline tests. No Qwen weights, network or Sayuri binary required."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from analysis.estuary_verify import test_case as exact
from experiments.estuary_sleep import table
from experiments.fjord_live import Archive, Tutor
from experiments.fjord_interrupt import merge
from mqr.studies.estuary_agent import Diagnostic, Lesson
from mqr.studies.fjord_agent import Separate, Limited
from mqr.studies.fjord_memory import Learner, BALLOTS, policy
from mqr.studies.fjord_packet import Compact
from mqr.studies.fjord_sources import SourceLesson


class Teacher:
    def value(self, kind, text):
        if kind=='keys':
            return np.eye(64)[len(text)%64].tolist()
        return .75

    def reply(self, board):
        return min(board.legal_moves(include_pass=False))


def open_trial(p, n):
    p.activate(str(n),np.eye(64)[n],'近\n靠近',-.1)
    for pos in range(0,80,10):
        p.observe(pos)


def make_source(p, j):
    t = Lesson('q',.2,[],{},.5)
    t.state.address = np.roll(np.eye(8),j,axis=0)
    t.state.signed = t.state.address.copy()
    p.bank.install('s'+str(j),np.eye(64)[j+10],t,t.state.signed)


class TestFjord(unittest.TestCase):
    def test_exact_custom_priors(self):
        for cls in (SourceLesson,Limited):
            self.assertLess(max(exact(cls,994).values()),1.e-11)

    def test_clamp_prior_only(self):
        t = Limited('a',0.,[('b',np.arange(8))],{},.9)
        self.assertEqual(t.share,.16)
        state = t.infer(10*(1+np.eye(8,dtype=int)),160)
        self.assertGreater(state.paths.sum(),.99)

    def test_gain_metric(self):
        p = Separate()
        make_source(p,0)
        open_trial(p,1)
        t = p.current
        t.counts[0,0] = 1
        t.paid,t.state = 1,t.infer(t.counts,1)
        values = (.5+.5*t.state.signed@(2.*BALLOTS.T-1.)).clip(0.,1.)
        gain = p.priorities(values,BALLOTS)[0]-Diagnostic.priorities(p,values,BALLOTS)[0]
        a = Lesson(t.text,t.raw,[],{},.5).infer(t.counts,1)
        fresh = .5+.5*a.signed@(2.*BALLOTS.T-1.)
        left,right = [.06+.88*u for u in (values,fresh)]
        mid = .5*(left+right)
        direct = sum(u*np.log(u/mid)+(1.-u)*np.log((1.-u)/(1.-mid)) for u in (left,right))
        np.testing.assert_allclose(gain,.75*direct,atol=5.e-15)
        self.assertGreater(gain.max(),0.)

    def test_freeze_sources_on_pause(self):
        p = Learner()
        for i in range(4):
            make_source(p,i)
        open_trial(p,1)
        for _ in range(4):
            p.ask(3,list(range(12,24)),teach=True)
            p.settle(False)
        t = deepcopy(p.current)
        previous = p.paid,p.steps
        open_trial(p,2)
        self.assertIn('1',p.standby)
        p.usage['s1'] = 1.e5
        p.trust = np.array([1.,0.,0.,0.,0.])
        p.words[t.text] = 10.
        p.bank.stats['s1'].state.address = np.eye(8)
        with self.assertRaises(ValueError):
            p.activate('1',None,'other',.2)
        self.assertIn('1',p.standby)
        self.assertEqual(p.active,'2')
        p.activate('1',None,t.text,99.)
        self.assertEqual((p.paid,p.steps),previous)
        self.assertEqual((p.resumed,p.current.paid),(1,4))
        for k in ('maps','prior','counts','null'):
            np.testing.assert_array_equal(getattr(t,k),getattr(p.current,k))
        np.testing.assert_array_equal(t.state.signed,p.current.state.signed)
        self.assertEqual(t.log_ratio,p.current.log_ratio)
        self.assertEqual(t.raw,p.current.raw)

    def test_binary_standby_survives_block_growth(self):
        p = Compact(budget=8192)
        for i in range(12):
            make_source(p,i)
        open_trial(p,0)
        prior,source = p.current.prior.copy(),p.current.maps.copy()
        open_trial(p,1)
        self.assertEqual(p.standby['0'][:1],b'B')
        self.assertLess(p.size(),900)
        t = Lesson('z',0.,[],{},.5)
        p.bank.install('z',np.eye(64)[10],t,t.state.signed)
        self.assertEqual(len(p.bank.blocks),2)
        p.activate('0',None,'近\n靠近',-4.)
        np.testing.assert_array_equal(p.current.maps,source)
        np.testing.assert_array_equal(p.current.prior,prior)
        # A long interactive session must never wrap a one-byte count.
        p.current.paid = 256
        p.current.counts[0,0] = 256
        p.current.state = p.current.infer(p.current.counts,256)
        open_trial(p,2)
        self.assertEqual(p.standby['0'][:1],b'J')
        open_trial(p,0)
        self.assertEqual(p.current.counts[0,0],256)

    def test_pending_and_byte_cap(self):
        p = Learner(budget=1000)
        for i in range(9):
            open_trial(p,i)
            self.assertLessEqual(p.size(),p.budget)
            self.assertEqual(len(p.drafts),1)
        self.assertGreater(p.evictions,0)
        p.ask(3,list(range(12,24)),teach=True)
        with self.assertRaises(ValueError):
            open_trial(p,9)
        self.assertEqual(p.active,'8')
        p.settle(None,skip=True)
        self.assertEqual((p.paid,p.steps),(0,1))
        with self.assertRaises(ValueError):
            p.activate('bad',np.zeros(64),'test',0.)
        self.assertEqual(p.active,'8')

    def test_evidence_and_insertion_order(self):
        for priority in (True,False):
            p = Learner(priority=priority)
            open_trial(p,0)
            p.current.log_ratio = 1.
            open_trial(p,1)
            p.budget = p.size()+25
            p.current.log_ratio = -1.
            open_trial(p,2)
            self.assertEqual(list(p.standby),['0' if priority else '1'])
            self.assertFalse(p.bank.stats)

    def test_exhaustive_table(self):
        rng = np.random.default_rng(122)
        w = rng.normal(size=(8,8))
        encoded = policy(w)
        self.assertEqual(encoded,table(w))
        for row in range(8):
            for k in range(256):
                bit = (encoded[row*32+k//8]>>(k%8))&1
                x = np.array([2*((k>>j)&1)-1 for j in range(8)])
                self.assertEqual(bit,int(w[row]@x>0))

    def test_retire_aborts_on_mismatch(self):
        p = Learner()
        for i in range(8):
            make_source(p,i)
        key = 's0'
        p.sealed.add(key)
        t = p.bank.stats[key]
        t.maps = np.zeros((40,8),dtype=np.uint8)
        p.bank.blocks[0].matrix[0,10] += .001
        p.release()
        self.assertEqual((p.denied,len(p.frozen)),(1,0))
        self.assertEqual(t.maps.shape,(40,8))
        p.bank.blocks[0].matrix[0,10] -= .001
        p.release()
        self.assertEqual(p.verified,2048)
        self.assertEqual(p.bank.stats[key].maps.size,0)
        open_trial(p,1)
        before = p.delay.rows.copy()
        p.activate(key,None,'q',0.)
        self.assertEqual(p.delay.rows,before)
        self.assertTrue(p.delay.fifo)
        p.ask(0,[0,19],teach=False)
        p.settle(None)
        self.assertEqual(p.offers,1)
        open_trial(p,2)
        self.assertFalse(p.delay.fifo)

    def test_interrupted_threshold_keeps_regression(self):
        def record(curve):
            return dict(exam=curve,paid=len(curve)-1,online=.8,margins=[0],trace='',initial=.4,
                        admit=0,audit=0,ms=0)
        t = merge(record([.5,.8,.9]),record([.4,.85]),'iid')
        self.assertEqual((t['paid'],t['n80'],t['sustained']),(3,1,3))
        self.assertAlmostEqual(t['interruption'],.5)

    def test_persistent_replay_after_branch(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)/'test.e22'
            a = Archive(path,1,Teacher())
            def send(op,**kw):
                return a.handle(dict(op=op,version=a.version,**kw))
            play = dict(signal='天气',text='近')
            send('play',**play)
            send('mark',correct=True)
            state = send('correct')
            self.assertEqual((state['engine_calls'],state['paid'],state['corrections']),(2,1,1))
            with self.assertRaises(ValueError):
                send('correct')
            send('play',signal='雨',text='远')
            send('skip')
            state = send('play',**play)
            self.assertTrue(state['pending'])
            self.assertEqual(state['resumed'],1)
            b = Archive(path,99,None)
            self.assertEqual(b.view(),state)
            with self.assertRaises(ValueError):
                send('play',signal='x',text='near',private='12345678')
            damaged = deepcopy(a.records[0])
            damaged['white'][0][0] = 'not the same black move'
            with self.assertRaises(ValueError):
                Tutor(1).apply(damaged)

    def test_compact_profile_reopens_without_teacher(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)/'demo.packet.e22'
            a = Archive(path,11,Teacher(),compact=True)
            for signal in ('a','bb','a'):
                a.handle(dict(op='play',signal=signal,text='请靠近',version=a.version))
                a.handle(dict(op='mark',correct=False,version=a.version))
            view = a.view()
            self.assertEqual(view['paused'],['bb'])
            self.assertTrue(view['compact'])
            self.assertEqual(view['resumed'],1)
            self.assertEqual(Archive(path,2,None,compact=True).view(),view)


if __name__=='__main__':
    unittest.main()
