"""Isolated calibration boards, correction receipts, and durable restarts."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.keel_play import closest
from experiments.sail_live import Archive
from mqr.studies.keel_agent import LanguageRow


class TeachingTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)/'anonymous.e17'
        self.archive = self.open()
        self.key = {'text':'come close','signal':'竹影'}

    def open(self):
        return Archive(self.path,17072,lambda _: LanguageRow.build(2.,np.ones(32)))

    def issue(self, op, **kw):
        return self.archive.handle(dict(version=self.archive.version,op=op,**kw))

    def test_short_calibration_then_return_without_backfill(self):
        old = self.archive.view()
        for count in (6,4):
            frame = self.issue('train',**self.key)
            n = 0
            while frame['attempt']:
                n += 1
                self.archive = self.open()
                last = frame['last']
                a = closest(last['history'],last['pair'],2)
                frame = self.issue('mark',correct=(last['move']==last['pair'][a]))
            self.assertEqual(n,count)
            self.assertEqual(frame['result']['code'],4)
            self.assertEqual(frame['history'],old['history'])
            self.assertEqual(frame['stones'],old['stones'])
        self.assertEqual(frame['paid'],10)
        self.assertEqual(frame['total'],0)
        self.assertEqual(self.issue('play',**self.key)['total'],1)

    def test_cancel_discards_unsaved_evidence(self):
        self.issue('train',**self.key)
        self.issue('mark',correct=False)
        s = self.issue('skip')
        self.assertFalse(s['pending'])
        self.assertEqual(s['paid'],1)
        self.assertFalse(self.open().tutor.model.recent)

    def test_correction_does_not_double_charge(self):
        self.issue('train',**self.key)
        self.issue('mark',correct=True)
        s = self.issue('correct')
        self.assertEqual(s['correct'],0)
        self.assertEqual(s['probe'],1)
        self.assertEqual(self.open().version,s['version'])
        self.assertEqual(self.issue('correct')['correct'],1)

    def test_outstanding_game_move_blocks_calibration(self):
        s = self.issue('play',**self.key)
        self.assertTrue(s['pending'])
        with self.assertRaises(ValueError):
            self.issue('train',**self.key)
        self.assertEqual(self.archive.version,s['version'])
        with self.assertRaises(ValueError):
            self.issue('mark',correct=1)
        self.assertEqual(self.open().version,s['version'])

    def test_stale_or_changed_journal_stops_writes(self):
        v = self.archive.version
        self.issue('train',**self.key)
        with self.assertRaises(ValueError):
            self.archive.handle(dict(op='mark',correct=False,version=v))
        self.path.write_bytes(b'incomplete')
        with self.assertRaises(ValueError):
            self.issue('mark',correct=False)
        with self.assertRaises(ValueError):
            self.open()


if __name__=='__main__':
    unittest.main()
