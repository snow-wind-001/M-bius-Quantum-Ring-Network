"""E40 private classroom tests. No network or existing personal logs."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from experiments import inlet40_coach as coach


def quiet(_):
    pass


def replies(blind: str='1'):
    """Change only terminal labels while keeping the teaching sequence identical."""
    transcript, count = [], 0
    def answer(_):
        nonlocal count
        if '盲评' in transcript[-1]:
            return blind
        count += 1
        return ('1','2','s','1','2')[count%5]
    return answer, transcript.append


class TestClassroom(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='inlet40-coach-')
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)/'session'
        self.room = self.make('session')

    def make(self, name, checks=2):
        room = coach.Classroom(self.path.with_name(name),new=True,checks=checks)
        self.assertTrue(room.resume())
        return room

    def test_no_feedback_from_blind_labels_or_panel_size(self):
        flipped, tiny = self.make('flipped'), self.make('tiny',1)
        for room,answer in ((self.room,'1'),(flipped,'2'),(tiny,'s')):
            for i in range(4):
                self.assertTrue(room.new_course(room.next_ids(),*replies(answer)))
                if i==1 and room is tiny:
                    room.review(1,lambda _:'2',quiet)
        for other in (flipped,tiny):
            lessons = [entry for entry in other.courses if entry['kind']=='new']
            for a,b in zip(self.room.courses,lessons,strict=True):
                for name in ('trajectory','models','teach','stop_opportunity'):
                    self.assertEqual(a['end'][name],b['end'][name])
            self.assertEqual(coach.model_digest(self.room.actors),coach.model_digest(other.actors))
        for a,b in zip(self.room.courses,flipped.courses,strict=True):
            self.assertEqual(a['prefixes'],b['prefixes'])
            self.assertNotEqual(a['rows'][-1]['bit'],b['rows'][-1]['bit'])
        self.assertEqual(coach.summary(tiny.data)['n80_counts']['no_answer'],4)

    def test_all_prefixes_locked_before_first_blind_question(self):
        transcript = []
        def pause(_):
            course = json.loads(self.path.read_bytes())['data']['courses'][0]
            self.assertTrue(course['pending'])
            self.assertNotIn('pred',course)
            self.assertTrue(all(row['stage']=='teach' for row in course['rows']))
            self.assertEqual(len(course['prefixes']),len(course['rows'])+1+int('盲评' in transcript[-1]))
            return 'q' if '盲评' in transcript[-1] else '1'
        self.assertFalse(self.room.new_course([9,10],pause,transcript.append))
        self.assertIn('结课盲评',transcript[-1])
        self.assertNotIn('已落',transcript[-1])
        self.assertNotIn('预测为',transcript[-1])
        self.assertGreater(coach.billed(self.room.data)['teaching']['paid'],0)
        self.assertEqual(coach.billed(self.room.data)['checks']['paid'],0)
        before = self.path.read_bytes()
        self.assertFalse(coach.Classroom(self.path).resume(pause,transcript.append))
        self.assertEqual(before,self.path.read_bytes())
        self.assertEqual(transcript[-1],transcript[-2])
        teacher = coach.Classroom(self.path)
        self.assertTrue(teacher.resume(lambda _:'1',quiet))
        self.assertEqual(coach.billed(teacher.data)['checks']['paid'],2)
        self.assertEqual(coach.billed(teacher.data)['teaching'],coach.billed(self.room.data)['teaching'])
        end = teacher.courses[0]['end']
        self.assertEqual(end['n80'],coach.threshold(end['curve']))
        self.assertEqual(len(end['curve']),end['teach']['paid']+1)
        self.assertEqual(end['before']['hits'],[2,2])

    def test_replay_detects_different_prefix_despite_repacked_checksum(self):
        self.room.new_course([4,3],lambda _:'1',quiet)
        self.room.courses[0]['prefixes'][0] = 'x'*64
        self.room.save()
        with self.assertRaisesRegex(ValueError,'盲评前缀'):
            coach.Classroom(self.path).resume(lambda _:self.fail('asked'),quiet)

    def test_pending_teaching_and_revisit_bill_once(self):
        transcript = []
        def partial(_):
            return '1' if len(transcript)==1 else 'q'
        self.assertFalse(self.room.new_course([1,3],partial,transcript.append))
        self.assertIn('已落',transcript[-1])
        self.assertEqual(coach.billed(self.room.data)['teaching']['paid'],1)
        next_room = coach.Classroom(self.path)
        tail = []
        self.assertTrue(next_room.resume(lambda _:'s',tail.append))
        self.assertEqual(tail[0],transcript[-1])
        self.assertEqual(coach.billed(next_room.data)['teaching']['paid'],1)
        next_room.new_course([4,5],*replies())
        self.assertFalse(next_room.new_course([11,12],
            lambda _:'q' if '旧课盲评' in tail[-1] else '2',tail.append))
        self.assertEqual(len(next_room.lessons),3)
        self.assertEqual(coach.billed(next_room.data)['checks']['paid'],4)
        loaded = coach.Classroom(self.path)
        self.assertTrue(loaded.resume(lambda _:'1',quiet))
        self.assertEqual(coach.billed(loaded.data)['checks']['paid'],6)
        self.assertEqual(loaded.courses[-1]['end']['revisit']['target'],0)

    def test_all_old_courses_scored_after_every_new_one(self):
        for i in range(4):
            self.room.new_course(self.room.next_ids(),*replies())
            old_hits = self.room.courses[-1]['end']['old_hits']
            self.assertEqual(len(old_hits),i)
            for k,record in enumerate(self.room.lessons[:-1]):
                self.assertEqual(old_hits[k],coach.score(self.room.actors,record['panel'],
                                                          coach.key_of(record['ids']))['hits'])
        result = coach.summary(self.room.data)
        self.assertEqual(result['costs']['checks']['paid'],10)
        self.assertEqual([r['later'] for r in result['lessons']],[3,2,1,0])
        self.assertEqual(result['lessons'][-1]['worst_pp'],[None,None])
        for k,lesson in enumerate(result['lessons'][:-1]):
            for j in (0,1):
                start = lesson['scores']['after']['hits'][j]
                later = [row['old_hits'][k][j] for row in result['lessons'][k+1:]]
                self.assertEqual(lesson['worst_pp'][j],50*max(0,start-min(later)))
        frozen = coach.model_digest(self.room.actors)
        self.room.review(1,lambda _:'2',quiet)
        self.assertEqual(coach.model_digest(self.room.actors),frozen)
        audited = coach.summary(self.room.data)
        self.assertEqual(audited['costs']['checks']['paid'],12)
        self.assertEqual(audited['lessons'],result['lessons'])
        self.assertEqual(len(self.room.blind),12)
        self.assertEqual(len(self.room.seen),4*16+12)

    def test_both_learn_identical_teaching_only(self):
        receipts = [[],[]]
        choose,update = coach.Learner.choose,coach.Learner.update
        calls = []
        def act(actor,*args):
            self.assertIs(actor,self.room.actors[0])
            proposal = choose(actor,*args)
            calls.append(proposal[2])
            return proposal
        def learn(actor,x,y):
            receipts[self.room.actors.index(actor)].append((x.tobytes(),y))
            return update(actor,x,y)
        with patch.object(coach.Learner,'choose',act),patch.object(coach.Learner,'update',learn):
            for _ in range(3):
                self.room.new_course(self.room.next_ids(),*replies())
        bill = coach.billed(self.room.data)
        self.assertEqual(len(calls),48)
        self.assertEqual(sum(calls),bill['teaching']['offered'])
        self.assertEqual(receipts[0],receipts[1])
        self.assertEqual(len(receipts[0]),bill['teaching']['paid'])
        self.assertGreater(bill['teaching']['skipped'],0)

    def test_skip_everything_charges_nothing(self):
        with patch.object(coach.Learner,'update',side_effect=AssertionError('no training')):
            self.room.new_course([4,2],lambda _:'s',quiet)
        summary = coach.summary(self.room.data)
        self.assertEqual(summary['total_paid'],0)
        self.assertEqual(summary['n80_counts']['no_answer'],1)
        self.assertEqual(summary['lessons'][0]['scores']['n80'][0]['stable'],None)
        self.assertIn('无回答',coach.report(self.room.data))

    def test_private_session_isolated_and_write_protected(self):
        self.assertEqual(self.path.stat().st_mode & 0o777,0o600)
        with self.assertRaises(ValueError):
            self.make('session')
        with self.assertRaisesRegex(ValueError,'工程目录外'):
            coach.Classroom(coach.ROOT/'inlet40-invalid-session.json',new=True)
        stale = coach.Classroom(self.path)
        stale.resume()
        self.assertFalse(self.room.new_course([9,2],lambda _:'q',quiet))
        saved = self.path.read_bytes()
        with self.assertRaisesRegex(ValueError,'其他程序'):
            stale.new_course([2,4],lambda _:'2',quiet)
        self.assertEqual(saved,self.path.read_bytes())
        self.path.chmod(0o644)
        with self.assertRaisesRegex(ValueError,'私有'):
            coach.Classroom(self.path)

    def test_public_course_with_deferred_labels_matches_every_action(self):
        fixture = coach.ROOT/'analysis/results/inlet40_games/40101.json'
        log = json.loads(fixture.read_bytes())['arms']['bank']
        games = iter(g for g in log['games'] if not g['review'])
        real = coach.training
        answers,transcript = [],[]

        def checked(*args):
            expected = [next(games),next(games)]
            for d in real(*args):
                g = expected[d['game']-1]
                t = len(d['history'])
                row = g['events'][coach.env.TIMES.index(t)]
                self.assertEqual(d['history'],g['history'][:t])
                self.assertEqual(d['played'],g['history'][t])
                self.assertEqual(d['points'][:2],[row['points'][j] for j in row['ij']])
                self.assertEqual(d['action'],row['act'])
                self.assertEqual(d['buy'],row['buy'])
                self.assertAlmostEqual(d['gain'],row['gain'],places=10)
                if row['buy']:
                    answers.append(str(row['bit']+1))
                yield d
                self.assertFalse(answers)
            self.assertEqual(args[-1],[g['history'] for g in expected])

        def answer(_):
            if '盲评' in transcript[-1]:
                return '1'
            self.assertIn('黑棋已落',transcript[-1])
            return answers.pop()

        room = self.make('public',checks=4)
        with patch.object(coach,'training',checked):
            for i,expected in enumerate(log['lessons']):
                room.new_course(room.next_ids(),answer,transcript.append)
                end = room.courses[i]['end']
                self.assertEqual(end['teach']['paid'],expected['paid'])
                self.assertEqual(room.actors[0].stopped_at,expected['stopped_at'])
                self.assertEqual(end['stop_opportunity'],
                                 None if expected['stopped_at'] is None else expected['stopped_at']+1)
                self.assertEqual(len(room.courses[i]['prefixes']),expected['paid']+2)
                self.assertEqual(len(end['old_hits']),i)
        self.assertIsNone(next(games,None))
        self.assertIsNone(room.next_ids())
        self.assertEqual(coach.billed(room.data)['checks']['paid'],48)
        self.assertEqual(len(room.actors[0].book.blocks),4)
        self.assertTrue(any(row['stopped_at'] is not None for row in log['lessons']))
        saved = room.path.read_bytes()
        restored = coach.Classroom(room.path)
        self.assertTrue(restored.resume(lambda _:self.fail('重复计费'),quiet))
        self.assertEqual(saved,room.path.read_bytes())
        self.assertEqual(coach.summary(restored.data),coach.summary(room.data))
        restored.status()

    def test_read_only_cli(self):
        def launch(*flags,reply=''):
            return subprocess.run([sys.executable,'-B','-m','experiments.inlet40_coach','--file',
                                   str(self.path),*flags],input=reply,capture_output=True,text=True,
                                  check=True,timeout=60,cwd=coach.ROOT).stdout
        first = launch(reply='next\nq\n')
        self.assertIn('已落',first)
        before = self.path.read_bytes()
        self.assertIn('待答题',launch('--report'))
        stats = json.loads(launch('--json'))
        self.assertTrue(stats['unfinished'])
        self.assertEqual(stats['total_paid'],0)
        self.assertEqual(before,self.path.read_bytes())


if __name__=='__main__':
    unittest.main()
