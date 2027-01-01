"""Private-teacher transcript integrity, recovery and paired counterfactuals."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.delta_live import Archive
from experiments.keel_play import closest


class Fake:
    def value(self, kind, text):
        return np.eye(64)[ord(text[0])%64] if kind=='keys' else 1.


class TestDeltaRoom(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name)/'example.e20'
        self.a = Archive(self.path,20083,Fake())

    def do(self, op, **kw):
        return self.a.handle(dict(version=self.a.version,op=op,**kw))

    def test_blind_and_rollback(self):
        v = self.do('play',signal='a',text='near')
        self.assertTrue(v['pending'])
        self.assertIsNone(v['quiz'])
        self.assertEqual(Archive(self.path,1,None).view(),v)
        self.assertEqual(v['total'],1)
        after = self.do('mark',correct=True)
        self.assertEqual((after['paid'],after['total']),(1,2))
        self.assertIsNotNone(after['quiz'])
        self.assertEqual(after['learned']['bills'],1)
        changed = self.do('correct')
        other = Archive(self.path.with_name('b.e20'),20083,Fake())
        other.handle(dict(op='play',version=other.version,signal='a',text='near'))
        other.handle(dict(op='mark',version=other.version,correct=False))
        self.assertEqual(self.a.tutor.state(),other.tutor.state())
        self.assertEqual(changed,Archive(self.path,1,None).view())

    def test_no_private_rule_or_stale_input(self):
        old = self.a.version
        for key in ('mapping','privateRow','answer','margin','key','correct','direction'):
            with self.assertRaises(ValueError):
                self.do('play',signal='a',text='near',**{key:1})
        self.assertFalse(self.path.exists())
        self.do('play',signal='a',text='near')
        with self.assertRaises(ValueError):
            self.a.handle(dict(op='mark',version=old,correct=True))
        with self.assertRaises(ValueError):
            self.do('mark',correct=1)
        w = self.do('skip')
        self.assertEqual((w['skips'],w['paid'],w['turn']),(1,0,2))

    def test_completed_games_and_reactivation(self):
        auto = 0
        for j in range(3):
            if j:
                start = self.do('next')
                self.assertEqual(len(start['history']),8)
            for _ in range(16):
                state = self.do('play',signal='a',text='near')
                if state['pending']:
                    v = state['last']
                    good = closest(v['history'],v['pair'],v['index']-1)
                    state = self.do('mark',correct=v['move']==v['pair'][good])
                else:
                    auto += 1
                self.assertIsNotNone(state['quiz'])
                self.assertEqual(state['paid'],state['learned']['bills']+state['meanings'])
            self.assertEqual(state['history'][-2:],[100,100])
            self.assertEqual(len(state['history']),74)
        self.assertGreater(auto,0)
        self.assertGreater(state['meanings'],0)
        self.assertEqual(state,Archive(self.path,1,None).view())
        self.do('next')
        old = self.a.tutor.model.read('a')
        self.do('play',signal='b',text='near')
        self.do('mark',correct=True)
        np.testing.assert_allclose(old,self.a.tutor.model.read('a'),atol=1.e-12)


if __name__=='__main__':
    unittest.main()
