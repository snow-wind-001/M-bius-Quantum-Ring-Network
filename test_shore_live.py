"""No network or model required. Check local session isolation and replay."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.shore_live import Archive, split


class Fake:
    def value(self, kind: str, text: str):
        return np.eye(64)[ord(text[0])%64].tolist() if kind=='keys' else 1.


class TestRoom(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)/'a'
        self.a = Archive(self.path,19083,Fake())

    def act(self, op, **values):
        return self.a.handle(dict(version=self.a.version,op=op,**values))

    def test_replay_and_undo(self):
        old = self.a.version
        s = self.act('play',text='near',signal='a/1',key=[1],margin=-9,answer='private')
        self.assertTrue(s['pending'])
        self.assertEqual(s['paid'],0)
        with self.assertRaises(ValueError):
            self.a.handle(dict(version=old,op='mark',correct=True))
        self.assertEqual(self.a.records[0]['margin'],1)
        self.assertNotIn('private',json.dumps(self.a.records))
        self.assertEqual(Archive(self.path,1,None).view(),s)
        self.act('mark',correct=True)
        u = self.act('correct')
        self.assertEqual((u['paid'],u['correct']),(1,0))
        self.assertEqual(u,Archive(self.path,1,None).view())
        self.assertEqual(Archive(self.path.with_name('b'),19083,Fake()).view()['names'],[])
        self.act('play',text='test',signal='b/1')
        end = self.act('skip')
        self.assertEqual(end['skips'],1)
        self.assertEqual(end['paid'],1)
        self.assertEqual(Archive(self.path,1,None).view(),end)

    def test_incomplete_or_invalid(self):
        for x in (None,'','/1','alias','a/0','x/9','a/b/1'):
            with self.assertRaises(ValueError):
                split(x)
        self.assertFalse(self.path.exists())
        self.act('play',text='near',signal='a/1')
        before = self.path.read_bytes()
        with self.assertRaises(ValueError):
            self.act('play',text='far',signal='b/2')
        self.assertEqual(self.path.read_bytes(),before)
        self.path.write_bytes(before[:-2])
        with self.assertRaises(ValueError):
            Archive(self.path,1,Fake())

    def test_two_pass_and_return(self):
        for j in range(32):
            v = self.act('play',text='near',signal='a/'+str(j%8+1))
            if v['pending']:
                v = self.act('mark',correct=True)
        self.assertIsNotNone(v['score'])
        self.assertEqual(v['history'][-2:],[100,100])
        self.assertEqual(len(v['history']),74)
        w = self.act('next')
        self.assertEqual(len(w['history']),8)
        self.assertEqual((w['game'],w['paid'],w['names']),(2,v['paid'],['a']))
        self.assertEqual(Archive(self.path,0,None).view(),w)


if __name__=='__main__':
    unittest.main()
