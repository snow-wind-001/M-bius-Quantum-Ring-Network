"""Deterministic tests of E21 admission, delayed availability and history interventions."""
import random
import unittest

import numpy as np

from experiments.estuary_scale import Lesson, captured, cube, panel, replay, school
from mqr.studies.estuary_scale import (COUNT, TRI, Contest, Selective, State,
                                        features, value, width)

HISTORY = list(range(32))
PAIR = (65,98)


def question(p, name, h=HISTORY, pair=PAIR):
    p.start()
    for point in h:
        p.observe(point)
    return p.offer(name,pair)


def saved(mode):
    p = Selective(mode)
    p.routes = {'near':0,'deep':62,'also':63}
    p._change('install',32,32,'deep')
    for _ in range(8):
        offer = question(p,'near')
        if offer.buy:
            raise AssertionError('Registered route demanded a label')
        p.settle(None)
    return p


class Intervention(unittest.TestCase):
    def test_exact_history_sufficiency(self):
        for lag in (8,15,16,31):
            t = Lesson('h','B' if lag<16 else 'C',2*lag)
            data,pair = captured(t,random.Random(128+lag))
            left,right = map(replay,data)
            self.assertEqual([i for i,(x,y) in enumerate(zip(*data)) if x!=y],[31-lag])
            self.assertEqual(left.position_key(),right.position_key())
            self.assertEqual(left.legal_moves(),right.legal_moves())
            self.assertEqual(left.board.count(0),69)
            self.assertNotEqual(t.answer(data[0],pair),t.answer(data[1],pair))
            for d in (8,16,32):
                v = []
                for h in data:
                    s = State(d)
                    s.start()
                    for position in h:
                        s.observe(position)
                    v.append(s.votes(pair))
                self.assertEqual(v[0]==v[1],d<=lag)
                if d>lag:
                    self.assertEqual(v[0]^v[1],3<<(2*lag))

    def test_cubic_truth_table(self):
        t = Lesson('k','X',64+2*TRI.index((0,1,3))+1)
        histories,pair = cube(t,random.Random(2))
        self.assertEqual(len(histories),8)
        self.assertEqual(len({replay(h).position_key() for h in histories}),1)
        self.assertEqual(sum(t.answer(h,pair) for h in histories),4)
        rows,trace = panel(t,102,2)
        self.assertEqual(len(trace),64)
        for group in rows:
            for code in range(64):
                self.assertEqual(sum(value(code,b)==y for b,y in group),4)
            self.assertEqual(sum(value(t.code,b)==y for b,y in group),8)

    def test_signed_cascade_and_fifo(self):
        for d in (8,16,32):
            a,b = State(d),State(d,True)
            a.start()
            b.start()
            for point in random.Random(84).sample(range(100),32):
                a.observe(point)
                b.observe(point)
            self.assertEqual(a.votes(PAIR),b.votes(PAIR))
            for bank in a.banks:
                q = np.roll(np.eye(len(bank)),1,axis=0)
                q[0,-1] = -1
                np.testing.assert_array_equal(q.T@q,np.eye(len(bank)))

    def test_independent_feature_decoder(self):
        rng = random.Random(52)
        for _ in range(12):
            bits = sum((1+rng.randrange(2))<<(j*2) for j in range(32))
            np.testing.assert_array_equal(features(bits),[value(j,bits) for j in range(COUNT)])
        self.assertEqual([width(j) for j in (15,16,31,32,63,64,175)],[8,16,16,32,32,8,8])
        with self.assertRaises(ValueError):
            width(176)

    def test_fixed_unannounced_schedule(self):
        known,schedule = school(21810)
        self.assertEqual(len(known),18)
        self.assertEqual(sum(len(s) for _,s in schedule),1600)
        self.assertEqual(sum(k=='new' for k,_ in schedule),22)
        self.assertEqual(sum(k=='return' for k,_ in schedule),6)
        self.assertEqual({t.code for t in known if t.group=='A'},
                         {t.code for t in known if t.group=='R'})


class Selection(unittest.TestCase):
    def test_inactive_sensors_cannot_earn_evidence(self):
        t = Contest({0,1,31},False)
        self.assertLessEqual(np.exp(t.score).sum(),1.+1.e-14)
        original = t.score.copy()
        stored = t.commit(0x5555,65535)
        t.update(stored,1)
        np.testing.assert_array_equal(t.score[16:64],original[16:64])
        np.testing.assert_array_equal(t.gain[16:64],np.zeros(48))
        np.testing.assert_array_equal(t.relative[16:64],np.zeros(48))

    def test_prospective_null_expectation(self):
        t = Contest({20,14,100},False)
        v = t.commit(int('55'*8,16),2**64-1)
        prior = np.exp(t.score)
        after = []
        for bit in range(2):
            candidate = Contest({20,14,100},False)
            candidate.update(v,bit)
            after.append(np.exp(candidate.score))
        np.testing.assert_allclose(.5*(after[0]+after[1]),prior,atol=1.e-14,rtol=0.)

    def test_no_gain_no_allocation(self):
        p = Selective('grow')
        for _ in range(64):
            decision = question(p,'flat')
            self.assertEqual(decision.choice,0)
            self.assertTrue(decision.buy)
            r = p.settle(True)
        self.assertEqual(r['decision'],'freeze')
        self.assertIsNone(p.routes['flat'])
        self.assertEqual((p.live,p.state.width),(8,8))
        self.assertEqual(p.cost['paid'],64)
        self.assertFalse(question(p,'flat').buy)
        p.settle(None)

    def test_payment_and_phase_order(self):
        p = Selective('grow')
        with self.assertRaises(ValueError):
            p.offer('fresh',PAIR)
        d = question(p,'fresh')
        self.assertEqual((d.choice,d.buy),(0,True))
        prior = p.trial.score.copy()
        for op in (lambda:p.settle(None),lambda:p.settle(1),
                   lambda:p.offer('other',PAIR),p.start,lambda:p.observe(5)):
            with self.assertRaises(ValueError):
                op()
        np.testing.assert_array_equal(p.trial.score,prior)
        p.settle(True)
        self.assertEqual(p.cost['paid'],1)
        with self.assertRaises(ValueError):
            p.settle(True)

    def test_probes_do_not_see_the_past(self):
        p = Selective('grow')
        for i in range(14):
            question(p,'f')
            p.settle(bool(i%2))
            if p.state.width>8:
                break
        self.assertEqual((p.live,p.state.width,p.state.filled),(8,16,0))
        self.assertFalse(p.routes)
        p.start()
        for k in range(31):
            p.observe(k)
        with self.assertRaises(ValueError):
            p.offer('f',PAIR)
        p.observe(31)
        self.assertTrue(p.offer('f',PAIR).buy)

    def test_protected_wake_preserves_first_service(self):
        t = Lesson('deep','C',62)
        histories,pair = captured(t,random.Random(29))
        for h in histories:
            p = saved('grow')
            self.assertEqual((p.live,p.state.width),(8,8))
            self.assertEqual(len(p.values),1)
            d = question(p,'deep',h,pair)
            self.assertFalse(d.cold)
            self.assertEqual(d.choice,t.answer(h,pair))
            self.assertFalse(d.buy)
            p.settle(None)
            self.assertEqual(p.live,32)
            self.assertEqual(len(p.values),0)
            self.assertEqual(p.cost['pin_reads'],1)

    def test_without_pins_a_cold_return_is_impossible(self):
        t = Lesson('deep','C',62)
        histories,pair = captured(t,random.Random(29))
        hits = []
        for h in histories:
            p = saved('cold')
            d = question(p,'deep',h,pair)
            self.assertTrue(d.cold)
            hits.append(d.choice==t.answer(h,pair))
            p.settle(None)
            self.assertEqual(p.live,32)
        self.assertEqual(sum(hits),1)


if __name__=='__main__':
    unittest.main()
