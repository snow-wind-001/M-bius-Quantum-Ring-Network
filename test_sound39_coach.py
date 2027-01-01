"""Offline E39 classroom tests. Only temporary private logs and one public game record."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments import sound39_coach as coach


def quiet(_):
    pass


def choose_bit(blind: str = '1'):
    messages = []
    count = 0

    def ask(_):
        nonlocal count
        if '盲评' in messages[-1]:
            return blind
        count += 1
        return ('1','2','2','1','s')[count%5]

    return ask,messages.append


class TestSound39(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix='sound39_coach_')
        self.path = Path(self.directory.name)/'lesson'
        self.room = coach.Classroom(self.path,new=True,checks=2)
        self.assertTrue(self.room.resume())

    def tearDown(self):
        self.directory.cleanup()

    def test_commit_blind_before_asking_and_reopen(self):
        messages = []
        def pause(_):
            row = json.loads(self.path.read_bytes())['data']['courses'][0]
            self.assertTrue(row['pending'])
            self.assertNotIn('pred',row)
            self.assertFalse(row['rows'])
            return 'q'
        self.assertFalse(self.room.new_course([9,10],pause,messages.append))
        panel = messages[-1]
        self.assertIn('课前盲评',panel)
        self.assertIn('答案均已锁定',panel)
        for s in ('已落','倾向','收益','预测为','gain','选了'):
            self.assertNotIn(s,panel)
        first = self.path.read_bytes()
        other = coach.Classroom(self.path)
        self.assertFalse(other.resume(pause,messages.append))
        self.assertEqual(messages[-1],panel)
        self.assertEqual(first,self.path.read_bytes())
        self.assertEqual(self.path.stat().st_mode & 0o777,0o600)

    def test_skipping_all_is_neither_training_nor_accuracy(self):
        with patch.object(coach.Pupil,'update',side_effect=AssertionError('No grades')):
            self.room.new_course([1,1],lambda _:'s',quiet)
        fees = coach.billed(self.room.data)
        self.assertEqual(fees['checks']['offered'],4)
        self.assertGreater(fees['teaching']['offered'],0)
        self.assertEqual(fees['checks']['paid']+fees['teaching']['paid'],0)
        self.assertIn('无回答',coach.report(self.room.data))
        self.assertIsNone(self.room.courses[0]['end']['n80'][0]['stable'])
        self.assertEqual(len(self.room.courses[0]['end']['curve']),1)

    def test_no_blind_label_leakage(self):
        paths = [self.room,coach.Classroom(self.path.with_name('other'),new=True,checks=2)]
        paths[1].resume()
        for room,blind in zip(paths,('1','2')):
            for ids in ([9,10],[1,2],[3,8]):
                room.new_course(ids,*choose_bit(blind))
        for a,b in zip(paths[0].courses,paths[1].courses,strict=True):
            self.assertEqual(a['end']['models'],b['end']['models'])
            self.assertEqual(a['end']['trajectory'],b['end']['trajectory'])
            self.assertEqual(a['end']['teach'],b['end']['teach'])
            self.assertNotEqual(a['rows'][0]['bit'],b['rows'][0]['bit'])
        self.assertEqual(coach.model_digest(paths[0].actors),coach.model_digest(paths[1].actors))

    def test_shadow_pays_once_and_both_receive_identical_evidence(self):
        received = {'bank':[],'solo':[]}
        calls = []
        select = coach.Pupil.choose
        update = coach.Pupil.update
        def audited(actor,x,pts,review=None):
            self.assertEqual(actor.arm,'bank')
            r = select(actor,x,pts,review)
            calls.append(r)
            return r
        def learn(actor,x,y):
            self.assertEqual(x.shape,(6,))
            received[actor.arm].append((x.tobytes(),y))
            return update(actor,x,y)
        with patch.object(coach.Pupil,'choose',audited),patch.object(coach.Pupil,'update',learn):
            for ids in ([1,1],[5,10]):
                self.room.new_course(ids,*choose_bit())
        totals = coach.billed(self.room.data)
        self.assertEqual(received['bank'],received['solo'])
        self.assertEqual(len(calls),32)
        self.assertEqual(totals['teaching']['offered'],sum(bool(x[2]) for x in calls))
        self.assertEqual(totals['teaching']['paid'],len(received['bank']))
        self.assertGreater(totals['teaching']['skipped'],0)
        self.assertEqual(totals['checks']['paid'],10)
        for s in self.room.actors:
            self.assertEqual(len(s.maps),2)
        solo = self.room.actors[1]
        for x in solo.maps.values():
            np.testing.assert_array_equal(np.ones(4)/4,x)

    def test_fresh_review_does_not_update_or_reuse_boards(self):
        for key in ([9,1],[5,8],[3,3]):
            self.room.new_course(key,*choose_bit())
        initial = coach.model_digest(self.room.actors)
        size = len(self.room.blind)
        with patch.object(coach.Pupil,'choose',side_effect=AssertionError('No active exam')), \
             patch.object(coach.Pupil,'update',side_effect=AssertionError('No grades')):
            self.assertTrue(self.room.review(1,lambda _:'2',quiet))
            self.assertTrue(self.room.review(1,lambda _:'1',quiet))
        self.assertEqual(len(self.room.blind),size+4)
        self.assertEqual(len(self.room.seen),len(self.room.blind)+48)
        self.assertEqual(initial,coach.model_digest(self.room.actors))
        self.assertEqual(self.room.courses[-1]['end']['revisit']['age'],2)
        v = coach.summary(self.room.data)
        self.assertEqual(v['lessons'][0]['later'],3)
        self.assertIsNone(v['lessons'][-1]['worst_pp'][0])
        self.assertEqual(v['visits'][-1]['fixed_after'],v['lessons'][0]['scores']['after'])
        self.assertEqual(v['visits'][-1]['fixed_now'],v['visits'][-2]['fixed_now'])
        self.assertEqual(v['visits'][-1]['fresh']['paid'],2)
        old = self.path.read_bytes()
        student = coach.Classroom(self.path)
        self.assertTrue(student.resume(lambda _:self.fail('charged twice'),quiet))
        self.assertEqual(old,self.path.read_bytes())
        self.assertEqual(coach.summary(student.data),v)

    def test_interrupted_end_and_automatic_old_review(self):
        self.room.new_course([5,1],lambda _:'1',quiet)
        transcript = []
        def until(stage):
            return lambda _: 'q' if stage in transcript[-1] else '2'
        self.assertFalse(self.room.new_course([7,4],until('结课盲评'),transcript.append))
        resumed = coach.Classroom(self.path)
        self.assertFalse(resumed.resume(until('旧课盲评'),transcript.append))
        n = coach.billed(resumed.data)['teaching']['paid']
        final = coach.Classroom(self.path)
        self.assertTrue(final.resume(lambda _:'2',quiet))
        self.assertEqual(coach.billed(final.data)['teaching']['paid'],n)
        self.assertEqual(len(final.lessons),2)
        self.assertIn('第 1 课，之后学了 1 课',coach.report(final.data))

    def test_n80_includes_failures_and_stability(self):
        path = [dict(paid=5,hits=h) for h in ([4,2],[3,3],[5,2],[4,1])]
        self.assertEqual(coach.threshold(path),[dict(first=0,stable=2),dict(first=None,stable=None)])

    def test_transfer_does_not_discard_unpriced_cases(self):
        self.assertEqual(coach.transfer([dict(first=1,stable=4),dict(first=2,stable=3)]),
                         dict(first=.5,stable=-1/3))
        self.assertEqual(coach.transfer([dict(first=1,stable=None),dict(first=0,stable=5)]),
                         dict(first=None,stable=None))

    def test_stale_session_and_integrity(self):
        other = coach.Classroom(self.path)
        other.resume()
        self.room.new_course([4,3],lambda _:'q',quiet)
        original = self.path.read_bytes()
        with self.assertRaises(ValueError):
            other.new_course([5,7],lambda _:'1',quiet)
        self.assertEqual(original,self.path.read_bytes())
        self.path.write_bytes(original[:-3])
        with self.assertRaises(ValueError):
            coach.Classroom(self.path)

    def test_public_e39_trajectory_and_extra_blind_checks(self):
        fixture = coach.ROOT/'analysis/results/sound39_games/39101.json'
        public = json.loads(fixture.read_bytes())['arms']['bank']
        training = iter(g for g in public['games'] if not g['review'])
        held = []
        actual = coach.training
        def verified(*args):
            games = [next(training),next(training)]
            for step in actual(*args):
                original = games[step['game']-1]
                k = coach.env.TIMES.index(len(step['history']))
                e = original['events'][k]
                self.assertEqual([e['points'][v] for v in e['ij']],step['points'][:2])
                self.assertEqual(e['buy'],step['buy'])
                self.assertEqual(e['act'],step['action'])
                self.assertAlmostEqual(e['gain'],step['gain'],places=10)
                self.assertEqual(original['history'][len(step['history'])],step['played'])
                if step['buy']:
                    held.append(str(e['bit']+1))
                yield step
                self.assertFalse(held)
            self.assertEqual([g['history'] for g in games],args[-1])
        messages = []
        def respond(_):
            if '盲评' in messages[-1]:
                return '1'
            self.assertIn('已落',messages[-1])
            return held.pop()
        with patch.object(coach,'training',verified):
            for i,(_,words,_) in enumerate(coach.env.curriculum(39101)):
                ids = [coach.TIME.index(words[0])+1,coach.SPACE.index(words[1])+1]
                self.room.new_course(ids,respond,messages.append)
                expected = public['lessons'][i]
                current = self.room.courses[-1]['end']
                self.assertEqual(current['teach']['paid'],expected['paid'])
                np.testing.assert_allclose(self.room.actors[0].maps[words],expected['weights'],atol=1.e-9)
                self.assertAlmostEqual(self.room.actors[0].p[:32].sum(),expected['confidence'],places=9)
        self.assertEqual(len(self.room.blind),52)
        self.assertEqual(len(self.room.actors[0].book.blocks),4)
        self.room.status()

    def test_no_exam_selection_from_student_preferences(self):
        words = coach.key_of([5,9])
        query = tuple(self.room.language[w] for w in words)
        offer = coach.independent(39101,0,'before',0,0,words,query,set())
        # A different cached spatial operator can change features but cannot
        # change the visible test history or the ordered candidate list.
        other = coach.independent(39101,0,'before',0,0,words,(1,0),set())
        self.assertEqual(offer['history'],other['history'])
        self.assertEqual(offer['points'],other['points'])
        self.assertEqual(len(offer['points']),16)
        self.assertNotIn('action',offer)
        self.assertEqual(coach.display(offer,0,'before',1,2),
                         coach.display(other,0,'before',1,2))

    def test_interrupted_purchase_does_not_charge_twice(self):
        messages = []
        def first(_):
            if '盲评' in messages[-1]:
                return '2'
            if sum('黑棋已落' in x for x in messages) == 1:
                return '1'
            return 'q'
        self.assertFalse(self.room.new_course([9,10],first,messages.append))
        prompt = messages[-1]
        self.assertIn('黑棋已落',prompt)
        before = coach.billed(self.room.data)
        self.assertEqual(before['teaching']['paid'],1)
        resumed = coach.Classroom(self.path)
        tail = []
        self.assertTrue(resumed.resume(lambda _:'s',tail.append))
        self.assertEqual(prompt,tail[0])
        self.assertEqual(coach.billed(resumed.data)['teaching']['paid'],1)
        self.assertEqual(len(resumed.courses[0]['end']['curve']),2)

    def test_terminal_report_readonly(self):
        def process(args,reply):
            return subprocess.run([sys.executable,'-B','-m','experiments.sound39_coach',
                                   '--file',str(self.path),*args],input=reply,text=True,
                                  capture_output=True,check=True,cwd=coach.ROOT,timeout=60).stdout
        seen = process([], 'new 1 1\nq\n')
        self.assertIn('课前盲评',seen)
        self.assertNotIn('已落',seen)
        before = self.path.read_bytes()
        info = json.loads(process(['--json'],''))
        self.assertEqual(self.path.read_bytes(),before)
        self.assertTrue(info['unfinished'])
        self.assertEqual(info['costs']['checks']['paid'],0)


if __name__=='__main__':
    unittest.main()
