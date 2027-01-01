"""Deterministic E16 engine and human-session tests. No local model needed."""
from __future__ import annotations

from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.keel_live import Archive, Tutor
from experiments.keel_play import closest, menu, program, questions
from mqr.go import GoBoard
from mqr.studies.keel_agent import Adapter, Coach, Delay, LanguageRow
from mqr.studies.keel_review import Reviewer


def encode(s):
    return LanguageRow.build(1.,np.arange(32,dtype=float)+len(s))


class TestDelay(unittest.TestCase):
    def test_signed_cycles_and_lag(self):
        d = Delay()
        f = Delay(fifo=True)
        rng = random.Random(51)
        stream = []
        for j in range(128):
            if j in (15,60):
                before = list(d.rows)
                d.grow()
                f.grow()
                self.assertEqual(d.rows,before+[0]*len(before))
            p = rng.randrange(100)
            d.push(p)
            f.push(p)
            stream.append(p)
            self.assertEqual(d.rows,f.rows)
            seen,picks = d.features((12,36))
            for k in range(len(d.rows)):
                if seen>>2*k&1:
                    self.assertEqual((picks>>2*k)&1,closest(stream,(12,36),k))
                    self.assertEqual((picks>>(2*k+1))&1,1-closest(stream,(12,36),k))

    def test_fixed_panel_legal_and_nonrepeated(self):
        ex = questions(16400)
        self.assertEqual(len(ex),32)
        self.assertEqual(len({tuple(a) for a,b,c in ex}),32)
        for r,pair,gold in ex:
            d = Delay(8)
            d.rows = r
            _,bits = d.features(pair)
            self.assertEqual(gold,tuple((bits>>(2*i))&1 for i in range(8)))

    def test_same_final_board_opposite_answer(self):
        a,b = GoBoard(10),GoBoard(10)
        for board,order in [(a,[0,4,99,95]),(b,[99,4,0,95])]:
            for p in order:
                board.play(p)
        self.assertEqual(a.board,b.board)
        self.assertEqual(a.legal_moves(),b.legal_moves())
        self.assertNotEqual(closest(a.move_history,(11,88),1),closest(b.move_history,(11,88),1))

    def test_teacher_always_survives(self):
        d = Reviewer(encode,1)
        b = GoBoard(10)
        rng = random.Random(715)
        for j in range(8):
            p = menu(b,rng,1)[0]
            d.observe(p)
            b.play(p)
        for _ in range(32):
            pair = tuple(menu(b,rng,2))
            m = d.offer('hello','pine',pair)
            target = 1-closest(b.move_history,pair,6)
            b.play(pair[m.choice])
            d.observe(pair[m.choice])
            p = menu(b,rng,1)[0]
            b.play(p)
            d.observe(p)
            d.settle(m.choice==target if m.buy else None)
            self.assertTrue(d.restrict(('hello','pine'))&(1<<13))
        self.assertEqual(d.facts['hello','pine'],13)

    def test_exact_old_score_retention(self):
        a = Adapter()
        rng = np.random.default_rng(771)
        locked = []
        for j in range(48):
            x = LanguageRow.build(rng.normal(),rng.normal(size=32))
            a.fit(x,j%2)
            locked.append((x,a.score(x)))
            for xx,y in locked:
                self.assertAlmostEqual(a.score(xx),y,places=11)
        self.assertEqual(a.basis.shape,(32,32))

    def test_unpaid_actions_cannot_update(self):
        c = Coach(encode,'quiet',2)
        c.sides['t'] = c.lags['q'] = 0
        c.observe(33)
        choice = c.offer('t','q',(1,2))
        self.assertFalse(choice.buy)
        with self.assertRaises(ValueError):
            c.settle(False)
        with self.assertRaises(ValueError):
            c.offer('t','q',(3,7))
        c.settle(None)
        self.assertEqual((c.moves,c.paid,c.steps),(1,0,0))
        self.assertEqual(len(c.override),0)

    def test_audit_each_phrase(self):
        c = Reviewer(encode,0)
        c.observe(22)
        c.lags['x'] = 0
        c.sides = dict.fromkeys('abcd',0)
        payments = {k:0 for k in 'abcd'}
        for k in 'abcd'*8:
            offer = c.offer(k,'x',(21,88))
            payments[k] += offer.buy
            c.settle(True if offer.buy else None)
        self.assertEqual(list(payments.values()),[2]*4)

    def test_override_is_separate(self):
        c = Coach(encode,'all',0)
        c.lags['x'] = c.sides['a'] = 0
        c.observe(1)
        self.assertEqual(c.offer('a','x',(2,98)).choice,0)
        c.settle(False)
        self.assertEqual(c.offer('a','x',(2,98)).choice,1)
        self.assertEqual(c.predict(('a','x'),c.delay.features((2,98)),True)[0],0)
        c.settle(False)
        self.assertFalse(c.override)

    def test_held_pairs_never_taught(self):
        for seed in range(16201,16233):
            stages,held = program(seed,'local')
            taught = {t.query() for row in stages for t in row}
            self.assertFalse({t.query() for row in held for t in row}&taught)
            self.assertEqual(sum(t.changed for row in stages for t in row),8)


class TestSession(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.file = Path(self.temp.name)/'example.e16'
        self.session = Archive(self.file,16072,encode)

    def apply(self,op,**kw):
        return self.session.handle(dict(op=op,version=self.session.version,**kw))

    def play(self):
        return self.apply('play',text='近些',signal='竹影')

    def test_pending_restart_and_duplicate(self):
        r = self.play()
        self.assertTrue(r['pending'])
        self.session = Archive(self.file,16072,None)
        self.assertEqual(r,self.session.view())
        with self.assertRaises(ValueError):
            self.play()
        res = self.apply('mark',correct=True)
        with self.assertRaises(ValueError):
            self.session.handle(dict(version=r['version'],op='mark',correct=True))
        with self.assertRaises(ValueError):
            self.apply('mark',correct=False)
        self.assertEqual(self.session.view(),res)

    def test_decline_is_not_a_verdict(self):
        self.play()
        with self.assertRaises(ValueError):
            self.apply('mark',correct='no')
        r = self.apply('skip')
        self.assertEqual((r['paid'],r['skips'],r['total']),(0,1,1))

    def test_correction_replaces_only_the_last_verdict(self):
        self.play()
        r = self.apply('mark',correct=True)
        corrected = self.apply('correct')
        self.assertEqual((corrected['paid'],corrected['correct']),(1,0))
        self.assertEqual(corrected['history'],r['history'])
        self.session = Archive(self.file,16072,None)
        self.assertEqual(corrected,self.session.view())
        self.play()
        with self.assertRaises(ValueError):
            self.apply('correct')

    def test_fault_does_not_clobber_state(self):
        self.play()
        original = self.file.read_bytes()
        self.file.write_bytes(original[:-2])
        with self.assertRaises(ValueError):
            self.apply('skip')
        with self.assertRaises(ValueError):
            Archive(self.file,16072,None)
        self.assertEqual(self.file.read_bytes(),original[:-2])

    def test_interactive_game_and_recovery(self):
        for _ in range(32):
            r = self.play()
            if r['pending']:
                u = r['last']
                j = closest(u['history'],u['pair'],2)
                r = self.apply('mark',correct=u['move']==u['pair'][j])
        self.assertIsNotNone(r['score'])
        self.assertEqual(r['history'][-2:],[100,100])
        self.assertEqual(r['signals'],['竹影'])
        self.assertLess(r['paid'],32)
        self.session = Archive(self.file,16072,None)
        self.assertEqual(self.session.view(),r)
        again = self.apply('next')
        self.assertEqual(again['signals'],r['signals'])
        self.assertEqual(again['game'],2)
        self.assertEqual(len(again['history']),8)


if __name__=='__main__':
    unittest.main()
