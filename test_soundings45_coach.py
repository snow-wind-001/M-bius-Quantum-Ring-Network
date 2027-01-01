"""E45 private teacher checks with synthetic scores, no weights or human data."""
from __future__ import annotations

from hashlib import sha256
from contextlib import nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiments import soundings45_coach as live
from mqr.studies.soundings45_fusion import Fusion


def quiet(_: str) -> None:
    pass


def answer(_: str) -> str:
    return '2'


class Menu:
    """Synthetic menus independent of the teacher, label, hidden time and public clause."""

    def __init__(self):
        self.fingerprints = {'4101':'a'*64,'4102':'b'*64}
        self.calls = []

    def menu(self, history, axis, explicit, points):
        assert axis==0 and explicit==-1
        rng = np.random.default_rng(453301+sum(points)+sum(history))
        x = rng.uniform(-.45,.45,size=(16,9))
        self.calls.append((history.copy(),points.copy(),x))
        return x


class TestFusionCoach(unittest.TestCase):
    def setUp(self) -> None:
        temp = TemporaryDirectory(prefix='coach45-unit-')
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)/'private.json'
        self.grid = Menu()
        for guard in (
            patch.object(live,'_predictor',return_value=self.grid),
            patch.object(live.env,'SayuriGTPClient',side_effect=AssertionError),
            patch.object(live.env,'curriculum',side_effect=AssertionError),
            patch.object(live.env.lang,'load',side_effect=AssertionError),
            patch.object(live,'local_encoder',side_effect=AssertionError),
        ):
            guard.start()
            self.addCleanup(guard.stop)
        self.room = live.Room(self.path,new=True)
        self.assertTrue(self.room.resume())

    def observe(self, _: str) -> str:
        event = json.loads(self.path.read_bytes())['data']['events'][-1]
        self.assertFalse(set(event)&{'side','time','target','truth','meaning','explicit'})
        row = event['rows'][-1]
        self.assertIsNone(row['bit'])
        self.assertIsNone(row['step'])
        d = row['decision']
        self.assertEqual(d['before'],live.model_id(self.room.student))
        self.assertEqual(d['played'],d['pair'][d['action']])
        history,points,grid = self.grid.calls[-1]
        self.assertEqual(history,d['prefix'])
        a,b = [points.index(j) for j in d['pair']]
        return '2' if grid[b,4]>grid[a,4] else '1'

    def test_only_spatial_prompt_and_all_nine_choices(self) -> None:
        obj = object()
        with patch.object(live.berth_text,'encode',return_value=[1,0,2]) as enc:
            scores = live.parse(obj,'  看十字邻居  ')
            enc.assert_called_once_with(obj,1,'看十字邻居')
        self.assertTrue(self.room.start('甲','看十字邻居',scores,self.observe,quiet))
        self.assertNotIn('看十字邻居',self.path.read_text())
        event = self.room.events[0]
        self.assertEqual(len(event['rows']),8)
        self.assertEqual(event['end']['history'][-2:],[100,100])
        self.assertTrue(1<=live.bill(event)['updates']<=4)
        self.assertEqual(len(event['end']['post']),18)
        for row in event['rows']:
            d = row['decision']
            self.assertEqual(event['end']['history'][live.env.TIMES[d['turn']]],d['played'])

    def test_skip_credit_and_no_fifth_purchase(self) -> None:
        with patch.object(self.grid,'menu',return_value=np.zeros((16,9))):
            values = iter(['wrong','s','1','s','2','2','1'])
            self.assertTrue(self.room.start('乙','本点',[0]*3,lambda _:next(values),quiet))
        event = self.room.events[0]
        self.assertEqual([r['decision']['paid_before'] for r in event['rows']],[0,0,1,1,2,3,4,4])
        self.assertEqual([r['decision']['buy'] for r in event['rows']],[True]*6+[False]*2)
        self.assertEqual([r['bit'] for r in event['rows']],[-1,0,-1,1,1,0,-2,-2])
        self.assertEqual(event['end']['bill']['updates'],4)
        self.assertEqual(event['end']['bill']['replies'],4)
        self.assertEqual(event['end']['bill']['free'],2)

    def test_paid_prefix_and_last_unanswered_comparison_survive_pause(self) -> None:
        screens = []
        replies = iter(('1','q'))
        self.assertFalse(self.room.start('甲','看本点',[2,1,0],lambda _:next(replies),screens.append))
        prior = self.path.read_bytes()
        view = live.Room(self.path)
        self.assertFalse(view.resume(lambda _:self.fail('read-only prompted'),quiet,readonly=True))
        self.assertEqual(self.path.read_bytes(),prior)
        self.assertEqual(live.model_id(view.student),live.model_id(self.room.student))
        self.assertIn('教学 1 次',view.report())
        with self.assertRaises(ValueError):
            self.room.start('乙','其他要求',[0]*3,answer,quiet)
        again = live.Room(self.path)
        recovered = []
        self.assertTrue(again.resume(answer,recovered.append))
        self.assertEqual(recovered[0],screens[-1])
        complete = again.events[0]
        self.assertEqual(complete['rows'][0],json.loads(prior)['data']['events'][0]['rows'][0])
        self.assertEqual(live.bill(complete)['updates'],live.bill(complete)['replies'])
        check = live.Room(self.path)
        old = self.path.read_bytes()
        self.assertTrue(check.resume(readonly=True))
        self.assertEqual(check.report(),again.report())
        self.assertEqual(self.path.read_bytes(),old)
        with self.assertRaises(ValueError):
            check.review(1,answer,quiet)
        with self.assertRaises(ValueError):
            check.resume()

    def test_review_pause_and_skip_rollback(self) -> None:
        self.room.start('甲','看本点',[2,1,0],answer,quiet)
        before = live.model_id(self.room.student)
        self.assertFalse(self.room.review(1,lambda _:'q',quiet))
        again = live.Room(self.path)
        self.assertTrue(again.resume(answer,quiet))
        self.assertEqual(live.model_id(again.student),before)
        self.assertTrue(all(not r['decision']['buy'] and r['step'] is None for r in again.events[-1]['rows']))
        self.assertIn('回访 8 次',again.report())
        self.assertTrue(again.start('新课','看十字邻居',[0,1,0],lambda _:'s',quiet))
        self.assertEqual(again.events[-1]['end']['index'],0)
        self.assertEqual(live.bill(again.events[-1])['replies'],0)
        self.assertEqual(live.model_id(again.student),before)
        self.assertEqual(again.games,3)
        self.assertEqual(len(again.lessons),1)
        self.assertEqual(again.student.memory(),6*23*8)

    def test_both_priors_retained_and_side_independent(self) -> None:
        self.room.start('甲','横竖',[0.,1.,-1.],self.observe,quiet)
        post = np.asarray(self.room.lessons[0]['end']['post']).reshape(2,3,3)
        for label,phrase in [('甲','斜邻'),('乙','横竖'),('甲','横竖')]:
            p = np.exp([1.,.2,.1])
            scope = p/p.sum()
            time = np.full(3,1/3)
            if label=='甲':
                time = .95*post.sum((0,2))+.05*time
            if phrase=='横竖':
                scope = .95*post.sum((0,1))+.05*scope
            def skip(_):
                student = self.room.student
                np.testing.assert_allclose(student.post[:9],np.outer(time,scope).ravel()*.5,
                                           atol=1.e-13,rtol=0.)
                np.testing.assert_array_equal(student.p,np.zeros(9))
                return 's'
            self.room.start(label,phrase,[1.,.2,.1],skip,quiet)
        self.assertEqual(len(self.room.lessons),1)

    def test_seventh_lesson_adds_one_block_and_keeps_old_readouts(self) -> None:
        self.assertIsInstance(self.room.student,Fusion)
        self.assertEqual(self.room.student.mode,'both')
        for k in range(7):
            self.room.start('晨风','斜邻' if k%2 else '本点',[0,1,2],answer,quiet)
        self.assertEqual(self.room.student.memory(),2*6*23*8)
        for j,event in enumerate(self.room.lessons):
            p = np.array(event['end']['post'])
            np.testing.assert_allclose(self.room.student.recall(j),p[:9]-p[9:],atol=1.e-12,rtol=0.)
        view = live.Room(self.path)
        self.assertTrue(view.resume(readonly=True))
        self.assertEqual(view.report(),self.room.report())

    def test_file_binding_and_stale_writers(self) -> None:
        self.assertEqual(self.path.stat().st_mode&0o777,0o600)
        with self.assertRaises(ValueError):
            live.Room(live.ROOT/'unused.json',new=True)
        with self.assertRaises(ValueError):
            live.Room(self.path,new=True)
        alt = live.Room(self.path)
        self.assertTrue(alt.resume())
        self.room.start('甲','本点',[0]*3,answer,quiet)
        with self.assertRaises(ValueError):
            alt.start('甲','本点',[0]*3,answer,quiet)
        self.grid.fingerprints['4101'] = 'f'*64
        with self.assertRaises(ValueError):
            live.Room(self.path)
        self.path.chmod(0o644)
        with self.assertRaises(ValueError):
            live.Room(self.path)

    def test_recomputed_digest_cannot_hide_inconsistent_decisions(self) -> None:
        self.room.start('甲','看十字邻居',[0]*3,answer,quiet)
        self.room.review(1,answer,quiet)
        original = self.path.read_bytes()
        for choice in ('policy','old','action','credit','post','score','review','threshold','skip'):
            with self.subTest(choice=choice):
                wrapper = json.loads(original)
                data = wrapper['data']
                event = data['events'][0]
                row = event['rows'][0]
                if choice=='policy':
                    data['policy'] = 'reset'
                elif choice=='old':
                    data['format'] = 'quay44-private/1'
                elif choice=='action':
                    row['decision']['action'] ^= 1
                elif choice=='credit':
                    row['decision']['paid_before'] = 1
                elif choice=='post':
                    row['step']['post'][0] += .04
                elif choice=='score':
                    event['scores'][1] = 10.
                elif choice=='review':
                    data['events'][1]['rows'][0]['decision']['buy'] = True
                elif choice=='threshold':
                    event['end']['drift'] = .01
                else:
                    row['bit'] = -1
                wrapper['sha256'] = sha256(live.packed(data)).hexdigest()
                self.path.write_bytes(live.packed(wrapper))
                with self.assertRaises(ValueError):
                    live.Room(self.path).resume(readonly=True)

    def test_invalid_lesson_never_appends(self) -> None:
        saved = self.path.read_bytes()
        for text in (' ', '举例\n第二行', '多'*257):
            with self.assertRaises(ValueError):
                self.room.start('甲',text,[1,0,1],answer,quiet)
        with self.assertRaises(ValueError):
            self.room.start('甲','对角',[1,0,float('nan')],answer,quiet)
        with self.assertRaises(ValueError):
            self.room.review(1,answer,quiet)
        self.assertEqual(self.path.read_bytes(),saved)

    def test_rehearsal_phases_without_weights_or_teacher(self) -> None:
        from analysis import soundings45_coach_check as run

        path = self.path.parent/'scripted.json'
        def reply(room,engine):
            d = run.pending(room)
            return str(2-d['action'])
        with patch.object(live,'local_encoder',return_value=object()), \
                patch.object(live.berth_text,'encode',return_value=[.3,.2,.1]), \
                patch.object(run,'referee',return_value=nullcontext()), \
                patch.object(run,'teacher',side_effect=reply):
            run.first(path,'cpu')
            record = dict(script=run.metadata(),**run.finish(path))
        summary = run.verify(self.path.parent/'verify.json',record)
        self.assertEqual(summary['games'],3)
        self.assertEqual(summary['teacher_calls'],2*(8+summary['ledger'][0]['updates']))


if __name__ == '__main__':
    unittest.main()
