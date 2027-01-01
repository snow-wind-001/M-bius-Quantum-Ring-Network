"""E45 classroom invariants. Synthetic models and a temporary journal only."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from analysis.soundings45_live_check import probes
from experiments import soundings45_live as live
from mqr.studies.soundings45_student import action_gain
from test_quay44_live import Menu, quiet, two


def matrix() -> np.ndarray:
    """Competing first and second-class proposals with independent features."""
    row = np.zeros((3,13))
    row[0,0] = 1.
    row[1,1] = 5.
    return row


class LocalClass(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(prefix='soundings45-unit-')
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)/'test.json'
        self.menu = Menu()
        for guard in (patch.object(live,'_predictor',return_value=self.menu),
                      patch.object(live.env,'curriculum',side_effect=AssertionError),
                      patch.object(live.env.lang,'load',side_effect=AssertionError),
                      patch.object(live.env,'SayuriGTPClient',side_effect=AssertionError),
                      patch.object(live,'local_encoder',side_effect=AssertionError)):
            guard.start()
            self.addCleanup(guard.stop)
        self.room = live.Room(self.path,new=True)
        self.assertTrue(self.room.resume())

    def pending(self) -> dict:
        return json.loads(self.path.read_bytes())['data']['events'][-1]

    def restored(self):
        payload = self.path.read_bytes()
        check = live.Room(self.path)
        self.assertTrue(check.resume(readonly=True))
        self.assertEqual(check.report(),self.room.report())
        self.assertEqual(live.reader_id(check.reader),live.reader_id(self.room.reader))
        self.assertEqual(live.model_id(check.student),live.model_id(self.room.student))
        self.assertEqual(self.path.read_bytes(),payload)

    def test_only_public_words_and_history(self):
        text = '取八手前的局面。改用四手前的局面。撤回上一句。'
        calls = []

        def encoder(s):
            calls.append(s)
            return np.array([[0.,0.,4.],[0.,1.,2.]])
        x = live.semantic(0,text,encoder,verify=True)
        self.assertEqual(x.shape,(3,13))
        self.assertTrue(self.room.start(1,'代号',x,two,quiet))
        self.assertEqual(calls,[text,*live.turns(text)])
        self.assertTrue(all('代号' not in line for line in calls))
        self.assertNotIn(text,self.path.read_text())
        self.assertEqual(self.room.reader.count,0)
        self.assertEqual(self.room.events[0]['explicit'],2)
        self.assertEqual(self.path.stat().st_mode & 0o777,0o600)
        self.restored()

    def test_held_utterances_only_differ_at_correct_boundary(self):
        data = probes()
        for a in range(2):
            for j in range(4):
                endings = set()
                for k in range(3):
                    long,expected = data[a,j,k,'long']
                    self.assertEqual(expected,k)
                    self.assertEqual(len(live.turns(long)),9)
                    endings.add(tuple(live.turns(long)[1:]))
                    original,first = data[a,j,k,'amend']
                    twin,second = data[a,j,k,'opposite']
                    self.assertEqual(live.turns(twin)[0],live.turns(original)[0])
                    self.assertNotEqual(first,second)
                self.assertEqual(len(endings),1)

    def test_pending_correction_replay_and_skip(self):
        old = live.model_id(self.room.student)
        initial = live.reader_id(self.room.reader)

        def stop(_):
            e = self.pending()
            self.assertEqual(e['prediction'],0)
            self.assertIsNone(e['reply'])
            self.assertIsNone(e['end'])
            self.assertEqual(e['prior'],initial)
            return 'q'

        self.assertFalse(self.room.teach(1,matrix(),stop,quiet))
        data = self.path.read_bytes()
        self.assertFalse(live.Room(self.path).resume(readonly=True))
        self.assertEqual(data,self.path.read_bytes())
        self.room = live.Room(self.path)
        self.assertTrue(self.room.resume(two,quiet))
        self.assertEqual(live.model_id(self.room.student),old)
        self.assertEqual(self.room.reader.count,1)
        changed = live.reader_id(self.room.reader)
        self.assertNotEqual(changed,initial)
        self.assertEqual(np.argmax(self.room.scores(matrix())),1)
        self.assertTrue(self.room.teach(0,matrix(),lambda _:'s',quiet))
        self.assertEqual(live.reader_id(self.room.reader),changed)
        self.restored()

    def test_language_revision_cannot_relabel_an_old_lesson(self):
        start = live.reader_id(self.room.reader)
        self.assertTrue(self.room.start(0,'风',matrix(),two,quiet))
        self.assertEqual(live.reader_id(self.room.reader),start)
        self.assertTrue(self.room.teach(1,matrix(),two,quiet))
        self.assertTrue(self.room.start(0,'风',matrix(),two,quiet))
        self.assertEqual([r['explicit'] for r in self.room.lessons],[0,1])
        old = live.model_id(self.room.student)
        self.assertTrue(self.room.review(1,two,quiet))
        self.assertEqual(live.model_id(self.room.student),old)
        review = self.room.events[-1]
        self.assertEqual(review['explicit'],0)
        self.assertTrue(all(r['step'] is None and not r['decision']['buy'] for r in review['rows']))
        self.restored()

    def test_conflicting_corrections_respect_realized_margins(self):
        for label in '222111111111':
            self.assertTrue(self.room.teach(1,matrix(),lambda _:label,quiet))
            for z,floor in self.room.reader.anchors:
                self.assertTrue(np.all(z@self.room.reader.w >= floor-1.e-10))
        self.assertGreater(len(self.room.reader.anchors),0)
        self.assertTrue(any(e['end']['step']['scale']<1. for e in self.room.events))
        self.restored()

    def test_each_bought_question_and_prior_commitment(self):
        student = self.room.student
        calls = []

        def pay(_):
            event = self.pending()
            row = event['rows'][-1]
            self.assertIsNone(row['bit'])
            self.assertIsNone(row['step'])
            d = row['decision']
            self.assertEqual(d['before'],live.model_id(student))
            self.assertEqual(d['paid_before'],len(student.cards))
            hist,axis,explicit,pts,x = self.menu.calls[-1]
            self.assertEqual(axis,0)
            self.assertEqual(explicit,0)
            self.assertEqual(len(hist),live.env.TIMES[d['turn']])
            delta = x[live.R]-x[live.L]
            tie = np.array(pts)[live.R]<np.array(pts)[live.L]
            gain = live.gain(delta,student.post)
            score = action_gain(delta,student.post,tie)+.02*gain
            for key,v in (('pair',score),('alternative',gain)):
                k = int(v.round(10).argmax())
                self.assertEqual(d[key],[pts[live.L[k]],pts[live.R[k]]])
            calls.append(d['paid_before'])
            return 's' if len(calls) in (1,3) else '2'

        self.assertTrue(self.room.start(0,'雾',matrix(),pay,quiet))
        self.assertEqual(calls[:4],[0,0,1,1])
        event = self.room.events[0]
        self.assertTrue(2 <= len(calls)-2 <= 4)
        for row in event['rows']:
            d = row['decision']
            h = event['end']['games'][d['game']]
            self.assertEqual(h[live.env.TIMES[d['turn']]],d['pair'][d['action']])
            self.assertEqual(h[-2:],[100,100])
            self.assertEqual(d['buy'],d['alternative'] is not None)
            self.assertEqual(row['step'] is not None,row['bit']>=0)
        self.restored()

    def test_rollback_axis_isolation_expansion_and_zero_anchor(self):
        self.room.teach(0,matrix(),two,quiet)
        for i in range(7):
            self.room.start(int(i==6),'清',matrix(),two,quiet)
        self.assertEqual(self.room.student.latest,{'时间·清':5,'区域·清':6})
        self.assertEqual(len(self.room.student.blocks),2)
        before = live.model_id(self.room.student)
        self.room.start(0,'零',matrix(),lambda _:'s',quiet)
        self.assertEqual(before,live.model_id(self.room.student))
        self.assertEqual(len(self.room.lessons),7)
        self.restored()
        with patch.object(self.menu,'menu',return_value=np.zeros((16,3))):
            self.room.start(0,'零',matrix(),two,quiet)
            self.assertAlmostEqual(self.room.student.read(7)[9],0.)
            with patch.object(self.room.student.learner,'recall',return_value=np.ones(3)):
                with self.assertRaisesRegex(ValueError,'读出发生变化'):
                    self.room._sealed(self.room.events[-1])

    def test_pending_action_replays_without_receipt_duplication(self):
        prompts = []
        seq = iter(('1','q'))
        self.assertFalse(self.room.start(0,'风',matrix(),lambda _:next(seq),prompts.append))
        self.assertFalse(live.Room(self.path).resume(readonly=True))
        self.room = live.Room(self.path)
        repeated = []
        self.assertTrue(self.room.resume(two,repeated.append))
        self.assertEqual(repeated[0],prompts[-1])
        self.assertEqual(self.room.events[-1]['rows'][0]['bit'],0)
        self.assertEqual(self.room.events[-1]['rows'][1]['bit'],1)
        self.restored()

    def test_invalid_clause_and_colliding_journals(self):
        for axis,word in ((0,''),(1,'松'*257),(2,'未知'),(0,'甲。'*25)):
            with self.assertRaises(ValueError):
                live.semantic(axis,word,lambda _:self.fail('should not call model'))
        with self.assertRaises(ValueError):
            live.Room(live.ROOT/'unused.json',new=True)
        with self.assertRaises(ValueError):
            live.Room(self.path,new=True)
        other = live.Room(self.path)
        other.resume()
        self.room.teach(1,matrix(),two,quiet)
        with self.assertRaises(ValueError):
            other.teach(0,matrix(),two,quiet)
        self.menu.fingerprints['4101'] = 'f'*64
        with self.assertRaises(ValueError):
            live.Room(self.path)

    def test_recomputed_outer_digest_does_not_justify_wrong_transitions(self):
        self.room.teach(0,matrix(),two,quiet)
        self.room.start(1,'清',matrix(),two,quiet)
        raw = self.path.read_bytes()
        for key in ('prior','prediction','legacy','step','learner','answer','alias','selected','model'):
            with self.subTest(key=key):
                obj = json.loads(raw)
                first,last = obj['data']['events']
                if key=='prior':
                    last['prior'] = first['prior']
                elif key=='prediction':
                    first['prediction'] += 1
                elif key=='legacy':
                    obj['data']['format'] = live.legacy.FORMAT
                elif key=='step':
                    first['end']['step']['step'] += .5
                elif key=='learner':
                    first['end']['reader'] = 'broken'
                elif key=='answer':
                    first['reply'] = 2
                elif key=='alias':
                    last['label'] += '变'
                elif key=='selected':
                    last['scores'][0] += .2
                elif key=='model':
                    last['mixture']['model'] = 'broken'
                obj['sha256'] = sha256(live.packed(obj['data'])).hexdigest()
                self.path.write_bytes(live.packed(obj))
                with self.assertRaises(ValueError):
                    live.Room(self.path).resume(readonly=True)


if __name__ == '__main__':
    unittest.main()
