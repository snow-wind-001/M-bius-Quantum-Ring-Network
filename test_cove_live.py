"""Offline paired interactive classroom tests. No external files or services."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from analysis.pier_live_report import report
from experiments.cove_live import Journal
from experiments.pier_live import read_image
from test_pier_live import Fake


class ClassroomTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/'example.e36'
        self.service = Journal(self.path, 360012, Fake(), tests=2)

    def send(self, op, **other):
        return self.service.handle(dict(version=self.service.version, op=op, **other))

    def prepare(self, skip=False):
        self.send('begin', text=['棋串大小', '一手以前'])
        for i in range(32):
            if self.send('ask')['pending']:
                if skip:
                    self.send('skip')
                else:
                    self.send('mark', correct=i%2 == 0)
        self.send('seal')

    def test_precommit_and_restart(self):
        self.send('begin', text=['气', '八手前'])
        before = self.service.version
        last = self.send('ask')
        self.assertTrue(last['pending'])
        self.assertFalse({'arm','predictions','score','seed','controller'} & set(last))
        self.assertEqual(set(last['last']), {'history','probe','board'})
        self.assertEqual(len(last['last']['history']), 32)
        with self.assertRaises(ValueError):
            self.service.handle(dict(op='mark', version=before, correct=True))
        self.assertEqual(Journal.offline(self.path).view(), last)
        self.send('mark', correct=True)
        before = self.service.tutor.pair[0].belief.w.copy()
        self.send('correct')
        for s in self.service.tutor.pair:
            self.assertEqual(s.paid, 1)
            self.assertFalse(np.array_equal(before, s.belief.w))
        with self.assertRaises(ValueError):
            self.send('correct')
        self.assertEqual(report(self.service), report(Journal.offline(self.path)))

    def test_blind_feedback_does_not_train(self):
        self.prepare()
        s = self.service.tutor
        w = [a.memory.recall(s.key) for a in s.pair]
        for i in range(2):
            self.send('test')
            self.send('mark', correct=bool(i))
            self.send('correct')
        self.send('finish')
        self.assertEqual(report(self.service)['all']['exam_scored'], 2)
        r = Journal.offline(self.path)
        self.assertEqual(report(self.service), report(r))
        for i, a in enumerate(r.tutor.pair):
            np.testing.assert_array_equal(a.memory.recall(s.key), w[i])
        with self.assertRaises(ValueError):
            self.send('begin', text=['棋串大小','一手以前'])

    def test_zero_and_invalid(self):
        self.prepare(skip=True)
        self.assertEqual(self.service.view()['skips'], 32)
        self.send('test')
        self.send('skip')
        self.assertFalse(self.service.tutor.pair[0].memory.index)
        self.assertEqual(report(self.service)['all']['paid'], 0)
        self.assertEqual(read_image(self.path)['evaluation'][0]['exam']['predictions'], [0,0])
        with self.assertRaises(ValueError):
            self.send('seal')
        events = deepcopy(self.service.records)
        events[-1]['stream'] = 'training'
        with self.assertRaises(ValueError):
            self.service.replay(events)

    def test_edits_cannot_change_exposure(self):
        self.send('begin', text=['气','八手前'])
        self.send('ask')
        with self.assertRaises(ValueError):
            self.send('mark', correct=True, choose='bank')
        replay = deepcopy(self.service.records)
        replay[-1]['train']['black'] = -1
        with self.assertRaises(ValueError):
            self.service.replay(replay)


if __name__ == '__main__':
    unittest.main()
