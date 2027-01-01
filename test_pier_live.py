"""Offline protocol tests. No human sessions, engines, language model calls or GPUs."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from analysis.pier_live_report import report
from experiments.pier_live import Journal, read_image
from mqr.go import GoBoard
from mqr.studies.loom_filter import unit
from mqr.studies.pier_live import candidate, private_course, room
from mqr.studies.pier_student import Pier
from mqr.studies.quay_late import Late


class Fake:
    def encode(self,j: int,text: str) -> list:
        return np.eye(6)[(j+len(text))%6].tolist()

    def reply(self,board: GoBoard) -> int:
        return board.legal_moves(include_pass=False)[0]


class Quiet(Late):
    """A deterministic abstaining controller to distinguish assignment from shadowing."""
    def propose(self, delta: np.ndarray, *, force: bool=False) -> tuple:
        _,ask = super().propose(delta,force=force)
        if not force:
            self.pending = False,self.pending[1]
        return 1,bool(force)


def silent(channels: dict, addresses: dict, variant: str) -> Quiet:
    return Quiet(channels,addresses,'aim')


def snapshot(t) -> tuple:
    return tuple((s.paid,s.memory.rows.tobytes(),tuple(s.memory.keys),s.prior.tobytes(),
                  tuple((k,a.root.factor.tobytes(),a.mass) for k,a in s.axes.items()),
                  s.w.tobytes(),s.key,s.turn) for s in t.pair)


class Protocol(unittest.TestCase):
    def setUp(self):
        t = TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.home = Path(t.name)
        self.j = Journal(self.home/'fake.e35',35039,Fake(),tests=3)

    def send(self,op,**extra):
        return self.j.handle(dict(version=self.j.version,op=op,**extra))

    def begin(self,n=0):
        return self.send('begin',text=['棋面'+str(n),'回看'+str(n)])

    def train(self,skip=False):
        for i in range(32):
            if self.send('ask')['pending']:
                if skip or i%9==1:
                    self.send('skip')
                else:
                    self.send('mark',correct=i%2==0)
        self.send('seal')

    def test_variants(self):
        self.assertIs(type(candidate({}, {},'aim')),Late)
        for mode in ('floor','watch','spread'):
            s = candidate({}, {},mode)
            self.assertIsInstance(s,Pier)
            self.assertEqual(s.variant,mode)
        rng = np.random.default_rng(34115)
        s = candidate([0,1],{(0,1):np.eye(36)[0]},'spread')
        s.listen((0,1))
        for _ in range(12):
            s.propose(rng.normal(size=12),force=True)
            s.settle(False)
        x = rng.normal(size=(28,12))
        s.propose(x[0],force=True)
        self.assertEqual(s.select(x,13),s.belief.value(x).argmax())

    def test_assignment_and_force(self):
        self.assertEqual({private_course(i,0) for i in range(32)},{0,1})
        for arm in (0,1):
            seed = next(i for i in range(32) if private_course(i,0)==arm)
            self.j = Journal(self.home/f'{arm}.tmp',seed,Fake(),factory=silent)
            self.begin()
            state = self.send('ask')
            self.assertEqual(self.j.tutor.controller,arm)
            self.assertEqual(state['pending'],arm==1)
            move = self.j.records[-1]['train']
            self.assertEqual(move['black'],move['actual'][1-arm])
            if arm==1:
                self.send('mark',correct=True)
            self.assertEqual([s.paid for s in self.j.tutor.pair],[arm,arm])

    def test_randomized_gap_keeps_unscored_courses(self):
        seed = next(i for i in range(32) if private_course(i,0)!=private_course(i,1))
        self.j = Journal(self.home/'paired.tmp',seed,Fake(),tests=1)
        for i in range(2):
            self.begin(i)
            self.train(skip=self.j.tutor.controller==1)
            self.send('test')
            if i:
                self.send('skip')
            else:
                self.send('mark',correct=True)
            self.send('finish')
        result = report(self.j)
        gap = result['experienced_minus_cold']['assigned']
        self.assertTrue(gap['paid_per_assignment']>0)
        self.assertIsNone(gap['controller_answered_accuracy'])
        self.assertLessEqual(gap['controller_planned_bounds'][0],0.)
        self.assertGreaterEqual(gap['controller_planned_bounds'][1],0.)
        self.assertEqual(result['all']['exam_coverage'],.5)
        self.assertEqual(result['all']['zero_paid'],1)

    def test_causal_pair(self):
        self.begin()
        public = self.send('ask')
        self.assertEqual(set(public['last']),{'board','history','probe'})
        self.assertFalse({'seed','controller','arm','hits','score','prediction'}&public.keys())
        b = GoBoard(10)
        for p in public['last']['history']:
            b.play(p)
        self.assertEqual(b.board,public['last']['board'])
        probe = public['last']['probe']
        self.assertTrue(all(b.is_legal(k) for k in probe))
        raw = room.raw(b,probe,[b.move_history[-i] for i in room.LAGS])@room.whitening()
        for s in self.j.tutor.pair:
            self.assertTrue(s.pending[0])
            self.assertEqual(s.paid,0)
            for got,want in zip(s.pending[1],s.belief.predict(unit(raw))):
                np.testing.assert_allclose(got,want,atol=1.e-11)
        self.send('mark',correct=True)
        for s in self.j.tutor.pair:
            self.assertEqual(s.paid,1)
            self.assertEqual(s.belief.n,1)
        with self.assertRaises(ValueError):
            self.send('mark',correct=False)

    def test_skip_cannot_teach(self):
        self.begin()
        self.send('ask')
        views = [(s.belief.pi.copy(),s.belief.m.copy(),s.belief.cov.copy()) for s in self.j.tutor.pair]
        self.send('skip')
        for s,(p,m,c) in zip(self.j.tutor.pair,views):
            np.testing.assert_array_equal(s.belief.pi,p)
            np.testing.assert_array_equal(s.belief.m,m)
            np.testing.assert_array_equal(s.belief.cov,c)
            self.assertEqual(s.belief.n,0)
            self.assertEqual(s.turn,1)
        with self.assertRaises(ValueError):
            self.send('correct')
        x = report(self.j)['all']
        self.assertEqual((x['asked'],x['skipped'],x['paid']),(1,1,0))

    def test_correction_single_count(self):
        self.begin()
        self.send('ask')
        self.send('mark',correct=True)
        w = self.j.tutor.pair[0].w.copy()
        self.send('correct')
        self.assertFalse(np.array_equal(w,self.j.tutor.pair[0].w))
        x = report(self.j)['all']
        self.assertEqual((x['train_corrected'],x['paid']),(1,1))
        with self.assertRaises(ValueError):
            self.send('correct')
        self.assertEqual(self.j.view(),Journal.offline(self.j.path).view())

    def test_restart_preserves_pending_and_omits_wait(self):
        self.begin()
        original = self.send('ask')
        self.j = Journal(self.j.path,1,Fake(),tests=3)
        self.assertEqual(self.j.view(),original)
        self.send('mark',correct=False)
        self.assertIsNone(self.j.records[-1]['wait_ns'])
        stats = report(self.j)['all']
        self.assertEqual(stats['train_unmeasured_waits'],1)
        self.assertEqual(stats['train_human_answer_count'],0)
        self.assertIsNone(stats['train_human_answer_ms'])
        self.assertIsNone(stats['train_wall_ms'])
        self.assertGreater(stats['train_observed_ms'],0)
        with self.assertRaises(ValueError):
            Journal(self.j.path,None,Fake(),policy='watch',tests=3)
        with self.assertRaises(ValueError):
            Journal(self.j.path,None,Fake(),tests=4)
        with self.assertRaises(ValueError):
            Journal.offline(self.j.path).handle(dict(version=self.j.version,op='ask'))

    def test_exam_held_out_and_blind(self):
        self.begin()
        self.train()
        before = snapshot(self.j.tutor)
        tr = read_image(self.j.path)['training']
        self.assertEqual(self.j.tutor.games,2)
        self.assertEqual(len(self.j.tutor.board.move_history),66)
        self.assertTrue(self.j.tutor.board.game_over)
        for k in range(3):
            state = self.send('test')
            self.assertEqual(set(state['last']),{'history','board','probe'})
            with self.assertRaises(ValueError):
                self.send('ask')
            assert self.j.tutor.exam_boards.isdisjoint(self.j.tutor.forbidden)
            if k==1:
                self.send('skip')
            else:
                expected = self.j.records[-1]['exam']['predictions'][0]
                self.send('mark',correct=not bool(expected))
                self.send('correct')
            self.assertEqual(snapshot(self.j.tutor),before)
        self.assertEqual(len(self.j.tutor.exam_boards),3)
        self.send('finish')
        self.assertEqual(read_image(self.j.path)['training'],tr)
        self.assertTrue(all('train' not in e for e in read_image(self.j.path)['evaluation']))
        self.assertTrue(all('exam' not in e for e in tr))
        x = report(self.j)['all']
        self.assertEqual((x['exam_scored'],x['exam_skipped'],x['exam_corrected']),(2,1,2))
        self.assertEqual(x['experienced_planned_bounds'],[2/3,1.])
        self.assertEqual(x['experienced_answered_accuracy'],1.)
        self.assertEqual(x['actions'],x['asked']+x['unasked'])
        self.assertEqual(x['asked'],x['paid']+x['skipped'])
        self.assertTrue(x['train_wall_ms']>0 and x['exam_wall_ms']>0)
        self.assertEqual(report(self.j),report(Journal.offline(self.j.path)))
        with self.assertRaises(ValueError):
            self.begin()
        self.begin(1)
        self.assertEqual(self.j.view()['total'],0)
        self.assertEqual(self.j.view()['paid'],0)
        self.assertEqual(report(self.j)['all']['courses'],2)

    def test_complete_empty_training(self):
        self.begin()
        self.train(skip=True)
        x = report(self.j)['all']
        self.assertEqual(x['paid'],0)
        self.assertEqual(x['skipped'],32)
        self.assertEqual(x['zero_paid'],1)
        self.assertEqual(x['experienced_planned_bounds'],[0.,1.])
        self.assertFalse(self.j.tutor.pair[0].memory.keys)
        for _ in range(3):
            self.send('test')
            self.send('skip')
        self.send('finish')
        self.assertIsNone(report(self.j)['all']['controller_answered_accuracy'])

    def test_reversing_every_test_answer_cannot_change_future_actions(self):
        self.begin()
        self.train()
        original = self.j.path.read_bytes()
        transcripts = []
        predictions = []
        for answer in (False,True):
            path = self.home/f'branch-{int(answer)}.tmp'
            path.write_bytes(original)
            self.j = Journal(path,None,Fake(),tests=3)
            for _ in range(3):
                self.send('test')
                self.send('mark',correct=answer)
            self.send('finish')
            predictions.append(report(self.j)['all']['experienced_hits'])
            self.begin(1)
            events = []
            for i in range(8):
                state = self.send('ask')
                events.append(self.j.records[-1]['train'])
                if state['pending']:
                    self.send('mark',correct=i%3==1)
            transcripts.append((self.j.tutor.controller,events,snapshot(self.j.tutor)))
        self.assertEqual(sum(predictions),3)
        self.assertEqual(transcripts[0],transcripts[1])

    def test_human_cost_does_not_merge_test_or_corrections(self):
        self.begin()
        self.train()
        self.send('test')
        self.send('mark',correct=True)
        self.send('correct')
        self.send('test')
        self.send('skip')
        self.send('test')
        r = report(self.j)['all']
        self.assertEqual(r['teacher_labels'],r['paid']+1)
        self.assertEqual(r['response_clicks'],r['paid']+r['skipped']+3)
        self.assertEqual(r['exam_waiting'],1)
        self.assertEqual(r['exam_missing'],2)
        self.assertEqual(r['exam_human_answer_count'],1)
        self.assertEqual(r['exam_human_skip_count'],1)
        self.assertEqual(r['exam_wall_measured_courses'],0)
        self.assertEqual(r['exam_observed_measured_courses'],1)
        self.assertEqual(r['train_wall_measured_courses'],1)

    def test_no_forged_inputs_or_stale_writes(self):
        with self.assertRaises(ValueError):
            self.send('begin',text=['a','b'],arm=0)
        original = self.begin()
        other = Journal(self.j.path,None,Fake(),tests=3)
        self.send('ask')
        payload = dict(op='ask',version=original['version'])
        with self.assertRaises(ValueError):
            self.j.handle(payload)
        with self.assertRaises(ValueError):
            other.handle(payload)
        with self.assertRaises(ValueError):
            self.send('mark',correct=1)
        with self.assertRaises(ValueError):
            self.send('mark',correct=False,decision=1)
        with self.assertRaises(ValueError):
            self.send('seal')
        self.assertEqual(self.j.path.stat().st_mode&0o777,0o600)
        self.assertEqual(self.j.view(),Journal.offline(self.j.path).view())

    def test_bad_opponent_does_not_commit(self):
        self.begin()
        old = self.j.path.read_bytes()
        self.j.lookup.reply = lambda board: 100
        with self.assertRaises(ValueError):
            self.send('ask')
        self.assertEqual(self.j.path.read_bytes(),old)
        self.assertEqual(self.j.tutor.trained,0)
        self.assertFalse(self.j.tutor.question)

    def test_public_data_is_copied(self):
        self.begin()
        question = self.send('ask')
        changed = deepcopy(question)
        changed['last']['board'].clear()
        self.assertEqual(self.j.view(),question)
        preview = report(self.j)['all']
        self.assertEqual(preview['train_waiting'],1)
        self.assertEqual(preview['finished'],0)
        self.assertEqual(preview['paid'],0)


if __name__=='__main__':
    unittest.main()
