"""Local transaction and behavior preservation without network access or user profiles."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.keel_play import closest
from experiments.sound_live import Archive, split_alias
from mqr.studies.keel_agent import LanguageRow


class Sessions(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)/'synthetic.e18'
        self.store = self.open()

    def open(self):
        return Archive(self.path,18072,lambda _:LanguageRow.build(1.,np.ones(32)))

    def issue(self, op, **kw):
        return self.store.handle(dict(version=self.store.version,op=op,**kw))

    def move(self, lag=2, reverse=False):
        state = self.issue('play',text='close',signal='pine')
        if state['pending']:
            row = state['last']
            y = closest(row['history'],row['pair'],lag)^int(reverse)
            state = self.issue('mark',correct=(row['pair'][y]==row['move']))
        return state

    def test_split(self):
        self.assertEqual(split_alias(' a / b  '),('a','b'))
        self.assertEqual(split_alias('a'),('a',''))
        for value in ('','a/','/b','a/b/c'):
            with self.assertRaises(ValueError):
                self.issue('play',text='close',signal=value)

    def test_suspended_evidence_and_fresh_history(self):
        for j in range(16):
            current = self.move()
        memory = self.store.tutor.model.book['close','pine','']
        self.assertEqual(memory.saved,4)
        self.assertEqual(self.issue('swap')['paid_here'],0)
        self.assertEqual(self.store.tutor.model.book,{})
        for j in range(16):
            other = self.move(4,True)
        self.assertEqual(other['score'] is not None,True)
        self.assertEqual(self.store.tutor.model.book['close','pine',''].saved,9)
        self.issue('next')
        after = self.issue('swap')
        self.assertEqual(after['paid_here'],current['paid'])
        self.assertEqual(after['total'],32)
        self.assertEqual(self.store.tutor.model.book['close','pine',''].ledger,memory.ledger)
        self.assertEqual(self.store.tutor.model.delay.rows,[a+1 for a in after['history'][::-1]])
        self.assertEqual(self.open().version,self.store.version)
        self.assertEqual(self.move()['paid'],other['paid'])

    def test_pending_recovery_and_reversible_correction(self):
        v = self.store.version
        state = self.issue('play',signal='pine / bronze',text='come closer')
        self.assertTrue(state['pending'])
        self.store = self.open()
        self.assertEqual(self.store.version,state['version'])
        with self.assertRaises(ValueError):
            self.issue('swap')
        with self.assertRaises(ValueError):
            self.store.handle(dict(op='mark',correct=True,version=v))
        first = self.issue('mark',correct=True)
        self.assertEqual(self.issue('correct')['correct'],0)
        second = self.issue('correct')
        self.assertEqual(first['commitment'],second['commitment'])
        self.assertEqual(first['paid'],second['paid'])
        self.assertEqual(self.open().version,self.store.version)

    def test_decline_and_damaged_store(self):
        self.issue('play',signal='pine',text='close')
        state = self.issue('skip')
        self.assertEqual(state['paid'],0)
        self.assertFalse(state['pending'])
        self.path.write_bytes(b'damaged')
        with self.assertRaises(ValueError):
            self.issue('swap')
        with self.assertRaises(ValueError):
            self.open()

    def test_count_profile_independent_replay(self):
        self.issue('swap')
        self.move()
        old = self.store.view()
        self.issue('quantity')
        with self.assertRaises(ValueError):
            self.issue('swap')
        words = []
        self.store.lookup.quantity = lambda word: words.append(word) or 2
        s = self.issue('play',text='close',signal='pine / two jars',quantity=7)
        self.assertEqual(s['reading'],2)
        with self.assertRaises(ValueError):
            self.issue('quantity')
        self.issue('skip')
        self.issue('play',text='close',signal='pine/two jars')
        self.issue('mark',correct=True)
        self.issue('correct')
        self.assertEqual(words,['two jars'])
        self.store = self.open()
        self.assertEqual(self.store.view()['reading'],2)
        resume = self.issue('quantity')
        self.assertEqual(resume['profile'],1)
        self.assertEqual(resume['paid_here'],old['paid_here'])
        self.assertEqual(resume['paid'],old['paid']+1)
        self.assertEqual(resume['total'],old['total']+2)
        self.assertEqual(self.issue('quantity')['paid_here'],1)
        self.assertEqual(self.store.tutor.model.delay.rows,[p+1 for p in resume['history'][:-9:-1]])


if __name__=='__main__':
    unittest.main()
