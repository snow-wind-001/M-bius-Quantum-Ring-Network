"""Integrated E40 private lessons with cached Qwen responses. No personal logs or GPU."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments import inlet40_coach as coach, sound39_coach as original
from experiments.inlet40_live import Room
from experiments.inlet40_words_data import panel
from experiments.inlet40_words_encode import load
from experiments.inlet40_words_live import Session, prior


def quiet(_):
    pass


def answer(_):
    return '1'


class TestInlet40Live(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scores = load()
        # The first message is genuinely misread by the frozen initial reader.
        cls.words = panel()[0][7],panel()[0][11]
        session = Session(cls.scores.__getitem__,prior())
        cls.features = []
        for message in cls.words:
            assert session.say(message)==(2,0)
            cls.features.append(session.current.copy())
            session.seal()
        cls.public = json.loads((coach.ROOT/'analysis/results/inlet40_games/40101.json').read_bytes())['arms']

    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix='inlet40-live-')
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)

    def room(self, name='course', **kwargs):
        r = Room(self.directory/name,new=True,checks=2,**kwargs)
        self.assertTrue(r.resume())
        return r

    def reopen(self, room):
        before = room.path.read_bytes()
        r = Room(room.path)
        self.assertTrue(r.resume(lambda _:self.fail('Duplicate label request'),quiet))
        self.assertEqual(before,room.path.read_bytes())
        self.assertEqual(r.actors[0].policy,room.actors[0].policy)
        self.assertEqual(coach.model_digest(r.actors,r.reader),coach.model_digest(room.actors,room.reader))
        return r

    def test_old_prediction_locked_then_correction_generalizes_to_later_lesson(self):
        fixed,uncorrected = self.room('corrected'),self.room('control')
        x,y = self.features
        initial = coach.model_digest(fixed.reader)

        def check_before(_):
            self.assertEqual(coach.model_digest(fixed.reader),initial)
            return '1'

        self.assertTrue(fixed.start(x,(0,0),check_before,quiet))
        self.assertTrue(uncorrected.start(x,None,answer,quiet))
        trial,control = fixed.courses[0],uncorrected.courses[0]
        for event in (trial,control):
            self.assertEqual(list(event['query']),[2,0])
            np.testing.assert_array_equal(np.asarray(event['features']),x)
        self.assertEqual(trial['end']['trajectory'],control['end']['trajectory'])
        self.assertEqual(trial['end']['curve'],control['end']['curve'])
        np.testing.assert_array_equal(fixed.actors[0].p,uncorrected.actors[0].p)
        self.assertEqual(coach.model_digest(uncorrected.reader),initial)
        self.assertEqual(fixed.reader.count,uncorrected.reader.count+2)
        self.assertEqual(list(trial['labels']),[0,0])
        self.assertIsNone(control['labels'])
        self.assertNotIn(self.words[0],fixed.path.read_text())
        changed = self.reopen(fixed)
        reference = Session(self.scores.__getitem__,prior())
        reference.say(self.words[0])
        reference.teach(0,0)
        reference.teach(1,0)
        reference.seal()
        np.testing.assert_allclose(changed.reader.w,reference.reader.w,rtol=0.,atol=1.e-12)
        self.assertEqual(reference.say(self.words[1]),(0,0))
        self.assertTrue(changed.start(y,None,answer,quiet))
        self.assertTrue(uncorrected.start(y,None,answer,quiet))
        self.assertEqual(list(changed.courses[1]['query']),[0,0])
        self.assertEqual(list(uncorrected.courses[1]['query']),[2,0])
        self.assertEqual(coach.model_digest(uncorrected.reader),initial)
        self.assertEqual(coach.model_digest(changed.reader),coach.model_digest(fixed.reader))

    def test_stop_and_unchanged_policies_match_published_receipts(self):
        for policy in ('keep','bank','cap'):
            with self.subTest(policy=policy):
                room = self.room(policy,**({} if policy=='keep' else {'policy':policy}))
                self.assertEqual(room.actors[0].policy,policy)
                source = self.public[policy]
                first = source['lessons'][0]
                grades = [str(row['bit']+1) for game in source['games'][:2]
                          for row in game['events'] if row['buy']]
                seen = []
                def respond(_):
                    return '1' if '盲评' in seen[-1] else grades.pop(0)
                self.assertTrue(room.start(self.features[0],(0,0),respond,seen.append))
                self.assertFalse(grades)
                record = room.courses[0]['end']
                self.assertEqual(record['teach']['paid'],first['paid'])
                self.assertEqual(record['stop_opportunity'],dict(keep=None,bank=12,cap=8)[policy])
                self.assertEqual(room.actors[0].stopped_at,first['stopped_at'])
                self.reopen(room)

    def test_pause_at_teaching_and_at_blind_defers_both_semantic_labels(self):
        r = self.room(policy='bank')
        display = []
        initial = coach.model_digest(r.reader)
        self.assertFalse(r.start(self.features[0],(0,0),lambda _:'q',display.append))
        self.assertEqual(initial,coach.model_digest(r.reader))
        self.assertEqual(coach.billed(r.data)['teaching']['paid'],0)
        self.assertEqual(r.path.stat().st_mode & 0o777,0o600)
        again = Room(r.path)
        messages = []
        self.assertFalse(again.resume(lambda _:'q' if '盲评' in messages[-1] else '1',messages.append))
        self.assertEqual(messages[0],display[-1])
        self.assertEqual(initial,coach.model_digest(again.reader))
        self.assertEqual(coach.billed(again.data)['checks']['paid'],0)
        fees = coach.billed(again.data)['teaching']
        self.assertGreater(fees['paid'],0)
        final = Room(r.path)
        left = []
        self.assertTrue(final.resume(answer,left.append))
        self.assertEqual(left[0],messages[-1])
        self.assertEqual(coach.billed(final.data)['teaching'],fees)
        self.assertEqual(final.reader.count,r.reader.count+2)
        self.assertEqual(final.actors[0].policy,'bank')
        self.reopen(final)

    def test_blind_flips_cannot_change_either_learning_path(self):
        rooms = self.room('a'),self.room('b')
        for r,reply in zip(rooms,('1','2'),strict=True):
            seen = []
            for i,x in enumerate((*self.features,self.features[0])):
                target = (0,0) if i==0 else None
                self.assertTrue(r.start(x,target,lambda _:reply if '盲评' in seen[-1] else '1',seen.append))
            self.assertEqual(coach.billed(r.data)['checks']['paid'],8)
        a,b = rooms
        self.assertEqual(coach.model_digest(a.actors,a.reader),coach.model_digest(b.actors,b.reader))
        for x,y in zip(a.courses,b.courses,strict=True):
            self.assertEqual(x['end']['trajectory'],y['end']['trajectory'])
            self.assertEqual(x['prefixes'],y['prefixes'])
            self.assertEqual(x['query'],y['query'])
            self.assertNotEqual(x['rows'][-1]['bit'],y['rows'][-1]['bit'])

    def test_semantic_update_waits_for_automatic_old_audit(self):
        r = self.room()
        x = self.features[0]
        initial = coach.model_digest(r.reader)
        for _ in range(2):
            self.assertTrue(r.start(x,None,answer,quiet))
        seen = []
        def pause(_):
            self.assertEqual(initial,coach.model_digest(r.reader))
            return 'q' if '旧课盲评' in seen[-1] else '2'
        self.assertFalse(r.start(x,(0,0),pause,seen.append))
        self.assertEqual(coach.billed(r.data)['checks']['paid'],6)
        self.assertEqual(initial,coach.model_digest(r.reader))
        fresh = Room(r.path)
        continued = []
        self.assertTrue(fresh.resume(answer,continued.append))
        self.assertEqual(seen[-1],continued[0])
        self.assertEqual(fresh.reader.count,r.reader.count+2)
        self.assertEqual(coach.billed(fresh.data)['checks']['paid'],8)
        self.assertEqual(fresh.route(x),(0,0))
        self.reopen(fresh)

    def test_invalid_features_and_inconsistent_replay_preserve_storage(self):
        room = self.room()
        saved = room.path.read_bytes()
        x = self.features[0]
        for v,target in [(x[0],None),(np.full_like(x,np.nan),None),(x,(0,3)),(x,(False,1))]:
            with self.assertRaises(ValueError):
                room.start(v,target,answer,quiet)
        self.assertEqual(room.path.read_bytes(),saved)
        self.assertTrue(room.start(x,(0,0),answer,quiet))
        room.courses[0]['query'][0] = 1
        room.save()
        inconsistent = room.path.read_bytes()
        with self.assertRaises(ValueError):
            Room(room.path).resume(lambda _:self.fail('Unexpected charge'),quiet)
        self.assertEqual(inconsistent,room.path.read_bytes())

    def test_audit_uses_original_query_after_correction_and_reopen(self):
        room = self.room()
        for x in self.features:
            self.assertTrue(room.start(x,(0,0),answer,quiet))
        active = self.reopen(room)
        self.assertEqual([list(c['query']) for c in active.courses],[[2,0],[0,0]])
        before = coach.model_digest(active.actors,active.reader)
        captured = []
        original_exam = original.independent
        def audit(seed,lesson,stage,occasion,number,words,query,seen):
            captured.append((lesson,query))
            return original_exam(seed,lesson,stage,occasion,number,words,query,seen)
        with patch.object(original,'independent',audit):
            for n in (1,2,1):
                self.assertTrue(active.review(n,answer,quiet))
        self.assertEqual(captured,[(0,(2,0))]*2+[(1,(0,0))]*2+[(0,(2,0))]*2)
        self.assertEqual(before,coach.model_digest(active.actors,active.reader))
        self.reopen(active)


if __name__=='__main__':
    unittest.main()
