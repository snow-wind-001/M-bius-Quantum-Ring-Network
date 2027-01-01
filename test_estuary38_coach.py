"""Offline E38 terminal tests. Only new temporary classrooms and the public fixture are used."""
from __future__ import annotations

from itertools import cycle
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments import estuary38_coach as coach
from mqr.go import GoBoard


def quiet(_text):
    pass


class HumanCoachTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(prefix='estuary38_coach_')
        self.path = Path(self.folder.name)/'student.json'
        self.room = coach.Classroom(self.path,new=True)
        self.assertTrue(self.room.resume())

    def tearDown(self):
        self.folder.cleanup()

    def test_visible_history_and_commitment(self):
        key = coach.key_of([9,10])
        query = tuple(self.room.language[k] for k in key)
        self.room.student.begin(key)
        d = next(coach.play(self.room.student,key,query,38101,0))
        self.assertTrue(d['buy'])
        self.assertEqual(d['played'],d['pair'][d['choice']])
        self.assertEqual(query,(2,2))
        b = GoBoard(10)
        for i,p in enumerate(d['history'],1):
            b.play(p)
            if i==8:
                self.assertEqual(d['past'],tuple(b.board))
        self.assertEqual(d['current'],tuple(b.board))
        self.assertTrue(all(b.is_legal(p) for p in d['pair']))
        text = coach.prompt_text(d)
        self.assertIn('当前盘',text)
        self.assertIn('学生查询盘 · 8 手',text)
        for p in d['pair']:
            self.assertIn(coach.coord(p),text)
        history = [0]*100
        history[0],history[1] = 1,-1
        self.assertIn('1X 2O',coach.diagram(tuple(history),(0,1))[1])

    def test_reopen_after_grade_and_pending(self):
        responses = iter(['x','2','s','q'])
        panels = []
        def grade(_):
            row = json.loads(self.path.read_text())['data']['courses'][-1]
            self.assertIsNotNone(row['pending'])
            return next(responses)
        self.assertFalse(self.room.new_course([9,10],grade,panels.append))
        first = self.path.read_bytes()
        self.assertEqual(self.path.stat().st_mode & 0o777,0o600)
        self.assertEqual(len(self.room.student.cards),1)
        replay = coach.Classroom(self.path)
        seen = []
        self.assertFalse(replay.resume(lambda _: 'q',seen.append))
        self.assertEqual(seen[-1],panels[-1])
        self.assertEqual(self.path.read_bytes(),first)
        self.assertEqual(len(replay.student.cards),1)
        np.testing.assert_array_equal(self.room.student.p,replay.student.p)
        complete = coach.Classroom(self.path)
        self.assertTrue(complete.resume(lambda _: 's',quiet))
        self.assertIn('收到 1 位点评',complete.status())
        self.assertEqual([r[1] for r in complete.courses[0]['answers'][:2]],[1,-1])

    def test_skip_everything(self):
        with patch.object(self.room.student,'update',side_effect=AssertionError('Skipped grade')):
            self.room.new_course([1,1],lambda _:'s',quiet)
        self.assertIn('收到 0 位点评',self.room.status())
        self.assertIn('保护行 0',self.room.status())

    def test_readonly_reviews_and_retention(self):
        replies = cycle(['1','1','2','1'])
        for ids in ([1,1],[5,5],[9,9]):
            self.room.new_course(ids,lambda _:next(replies),quiet)
        x = self.room.student
        a,b = x.book.constraints()
        self.assertGreater(len(b),0)
        self.assertTrue((a@x.p>=b-1.e-9).all())
        raw = self.path.read_bytes()
        old = x.p.copy()
        with patch.object(x,'update',side_effect=AssertionError('Read-only')):
            self.assertEqual(self.room.review(1,quiet),8)
        self.assertEqual(self.path.read_bytes(),raw)
        np.testing.assert_array_equal(old,x.p)
        with self.assertRaises(ValueError):
            self.room.new_course([1,1],lambda _:'1',quiet)
        self.assertEqual(raw,self.path.read_bytes())

    def test_private_stale_corrupt_or_conflicting_files(self):
        stale = coach.Classroom(self.path)
        stale.resume()
        with self.assertRaises(ValueError):
            coach.Classroom(self.path,new=True)
        self.room.new_course([9,10],lambda _:'q',quiet)
        raw = self.path.read_bytes()
        with self.assertRaises(ValueError):
            stale.new_course([2,3],lambda _:'q',quiet)
        self.assertEqual(raw,self.path.read_bytes())
        self.path.chmod(0o644)
        with self.assertRaises(ValueError):
            coach.Classroom(self.path)
        self.path.chmod(0o600)
        self.path.write_bytes(raw[:-3])
        with self.assertRaises(ValueError):
            coach.Classroom(self.path)

    def test_real_terminal_across_processes(self):
        dest = self.path.parent/'process.json'
        def terminal(replies, *args):
            return subprocess.run([sys.executable,'-B','-m','experiments.estuary38_coach',
                                   '--file',str(dest),*args],cwd=coach.ROOT,text=True,
                                  capture_output=True,input=replies,timeout=45,check=True).stdout
        first = terminal('new 9 10\n1\nq\n','--new')
        self.assertIn('当前盘',first)
        self.assertIn('黑棋已落',first)
        self.assertEqual(first.count('您更偏好哪一点'),2)
        second = terminal('s\n'*16+'list\nreview 1\nq\n')
        self.assertIn('本课有效点评 1 次',second)
        self.assertIn('回访已双停',second)
        self.assertNotIn('您更偏好哪一点',second.split('两盘均已双停')[-1])
        self.assertEqual(len(json.loads(dest.read_bytes())['data']['courses']),1)

    def test_replay_full_public_student(self):
        # The terminal never opens a grader. This test supplies only previously purchased bits.
        source = coach.ROOT/'analysis/results/estuary38_games/38101.json'
        public = json.loads(source.read_bytes())['arms']['bank']
        teaching = iter(g for g in public['games'] if not g['review'])
        real = coach.play
        billed = []
        seen = []
        def checked(*args,**kwargs):
            original = [next(teaching),next(teaching)]
            for d in real(*args,**kwargs):
                event = original[d['game']]['events'][d['turn']]
                pair = tuple(event['points'][i] for i in event['ij'])
                self.assertEqual(pair,d['pair'])
                self.assertEqual(d['choice'],event['act'])
                self.assertEqual(d['buy'],event['buy'])
                self.assertAlmostEqual(d['gain'],event['gain'],places=9)
                self.assertEqual(list(d['history']),original[d['game']]['history'][:len(d['history'])])
                if d['buy']:
                    billed.append(str(event['bit']+1))
                seen.append(d['played'])
                yield d
            self.assertEqual(kwargs['history_out'],[g['history'] for g in original])
        with patch.object(coach,'play',checked):
            for k,(_,words,_) in enumerate(coach.env.curriculum(38101)):
                ids = [coach.TIME.index(words[0])+1,coach.SPACE.index(words[1])+1]
                self.room.new_course(ids,lambda _:billed.pop(),quiet)
                self.assertFalse(billed)
                self.assertEqual(len(self.room.courses[k]['answers']),public['lessons'][k]['paid'])
        self.assertEqual(len(seen),144)
        self.assertEqual(len(self.room.student.book.blocks),2)
        rebuilt = coach.Classroom(self.path)
        self.assertTrue(rebuilt.resume(lambda _:self.fail('double payment'),quiet))
        np.testing.assert_array_equal(self.room.student.p,rebuilt.student.p)
        for k in self.room.student.book.keys:
            np.testing.assert_array_equal(self.room.student.recall(k),rebuilt.student.recall(k))
        self.assertIn('收到 43 位点评',rebuilt.status())


if __name__=='__main__':
    unittest.main()
