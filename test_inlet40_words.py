"""E40. No model downloads or private records. All examples here are synthetic."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.inlet40_words import fit, teaching, threshold
from experiments.inlet40_words_data import ROUTES, REPORT, panel
from experiments.inlet40_words_encode import load
from experiments.inlet40_words_live import LocalState, Session, prior
from mqr.studies.inlet40_words import (
    BASIS, Q, WIDTH, Reader, Turns, ablate, packet, predict, turns, views,
)


class TestInlet40Words(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scores = load()
        cls.example = panel()[8][10]

    def test_blocks_no_overwrite(self):
        np.testing.assert_allclose(Q.T@Q,np.eye(6),atol=2.e-15)
        np.testing.assert_allclose(BASIS@BASIS.T,np.eye(6),atol=2.e-15)
        values = np.random.default_rng(40131).normal(size=(24,WIDTH))
        ring = Turns()
        for k,v in enumerate(values):
            ring.push(v)
            self.assertEqual(len(ring.blocks),k//6+1)
            for i in range(k+1):
                np.testing.assert_allclose(ring.read(i),values[i],atol=5.e-15,rtol=0.)
        with self.assertRaises(IndexError):
            ring.read(-1)
        with self.assertRaises(IndexError):
            ring.read(24)

    def test_partial_and_undo(self):
        memory = Turns()
        raw = np.arange(6).reshape(2,3)
        for phrase,expected in (
            ('当前局面，取斜向四邻的均值',(0,0)),
            ('位置照旧，改用四手前的棋盘',(1,0)),
            ('时间不变，只看本点',(1,2)),
            ('别用“现在，上下左右均值”',(1,2)),
            ('撤回上一条',(1,0)),
        ):
            memory.push(packet(phrase,raw))
            self.assertEqual(memory.resolve(),expected)
        self.assertEqual(memory.resolve(False),(4,4))

    def test_no_semantic_leakage(self):
        rows = teaching()
        asked = [[int(y[a] is not None) for a in range(2)] for group in rows for _,y in group]
        self.assertEqual(np.sum(asked,0).tolist(),[14,21])
        used = {s for group in rows for word,_ in group for s in [word,*turns(word)]}
        test = {s for group in panel() for word in group for s in [word,*turns(word)]}
        self.assertFalse(used&test)
        x,stats,_ = fit(rows,{k:self.scores[k] for k in used},'online')
        old = json.loads(REPORT.read_bytes())['stats']['online']
        self.assertEqual(stats['receipts'],old['receipts'])
        self.assertEqual(stats['weights'],old['weights'])
        self.assertEqual(len(x),6)
        self.assertEqual(stats['paid'],35)

    def test_paid_answer_changes_next_update_only(self):
        row = teaching()[0]
        name,y = next((s,y) for s,y in row if None not in y)
        u,log,_ = fit([[(name,y)]],self.scores,'online')
        v,other,_ = fit([[(name,[(y[0]+1)%3,y[1]])]],self.scores,'online')
        self.assertEqual([r['predicted'] for r in log['receipts']],
                         [r['predicted'] for r in other['receipts']])
        np.testing.assert_array_equal(u[0][0],v[0][0])
        self.assertGreater(np.linalg.norm(u[0][1]-v[0][1]),1.e-4)

    def test_history_is_present(self):
        x,indices,size = views(self.example,self.scores)
        y,direct,_ = views(self.example,self.scores,direct=True)
        self.assertEqual(indices,direct)
        self.assertEqual(indices,(8,0))
        self.assertEqual(size,1536)
        np.testing.assert_allclose(x,y,atol=1.e-10)
        self.assertEqual(x.shape,(2,3,13))

    def test_no_qwen_ignores_all_logits(self):
        w = self.example
        x = ablate(views(w,self.scores)[0],'no_qwen')
        blank = {s:np.zeros((2,3)) for s in [w,*turns(w)]}
        z = ablate(views(w,blank)[0],'no_qwen')
        np.testing.assert_allclose(x,z,atol=1.e-9)

    def test_initial_success_failure_and_interruption(self):
        self.assertEqual(threshold([15,16],18),(0,0))
        self.assertEqual(threshold([15,14,17],18),(0,2))
        self.assertEqual(threshold([14,14],18),(2,2))
        self.assertEqual(threshold([15,14],18),(0,2))

    def test_online_readout_and_sealing(self):
        reader = prior()
        old = reader.w.copy()
        answer = json.loads(ROUTES.read_bytes())['routes']['online'][8][10]
        self.assertEqual(list(predict(self.example,self.scores,old)),answer)
        session = Session(self.scores.__getitem__,reader)
        self.assertEqual(list(session.say(self.example)),answer)
        session.teach(0,0)
        with self.assertRaises(ValueError):
            session.teach(0,1)
        self.assertEqual(session.paid,[1,0])
        self.assertGreater(np.linalg.norm(reader.w-old),1.e-7)
        self.assertTrue(all((z@reader.w>=floor-1.e-9).all() for z,floor in reader.anchors))
        session.seal()
        self.assertFalse(session.cache)
        with self.assertRaises(ValueError):
            session.teach(1,1)

    def test_contradictory_receipts_can_freeze_a_guarded_direction(self):
        # A synthetic one-dimensional infeasible change to an observed convention.
        x = np.zeros((3,13))
        x[:,0] = [1.,0.,-1.]
        for mode in ('online','unprotected'):
            reader = Reader(mode)
            reader.decide(x,True)
            reader.pay(0)
            reader.seal()
            updates = []
            for _ in range(3):
                reader.decide(x,True)
                updates.append(reader.pay(2))
            if mode=='online':
                self.assertAlmostEqual(reader.w[0],.5,places=12)
                self.assertAlmostEqual(updates[0]['scale'],.875,places=12)
                self.assertEqual([v['step'] for v in updates[1:]],[0.,0.])
                self.assertEqual(int(np.argmax(x@reader.w)),0)
            else:
                self.assertAlmostEqual(reader.w[0],-1./11.,places=12)
                self.assertEqual(int(np.argmax(x@reader.w)),2)

    def test_private_state_keeps_constraints_and_rejects_stale_writer(self):
        with TemporaryDirectory() as temp:
            p = Path(temp)/'course.json'
            def open_session():
                return Session(self.scores.__getitem__,prior())
            a = open_session()
            store = LocalState(p,a,new=True)
            self.assertEqual(p.stat().st_mode&0o777,0o600)
            stale = LocalState(p,open_session())
            a.say(self.example)
            a.teach(1,2)
            with self.assertRaises(ValueError):
                store.commit()
            a.seal()
            store.commit()
            self.assertNotIn(self.example,p.read_text())
            with self.assertRaises(ValueError):
                stale.commit()
            b = open_session()
            LocalState(p,b)
            self.assertEqual(a.paid,b.paid)
            self.assertEqual(b.reader.count,36)
            np.testing.assert_array_equal(a.reader.w,b.reader.w)
            np.testing.assert_array_equal(a.reader.h,b.reader.h)
            self.assertEqual(a.say(self.example),b.say(self.example))
            self.assertEqual(a.teach(0,1),b.teach(0,1))

    def test_refuse_wrong_archive(self):
        with TemporaryDirectory() as temp:
            p = Path(temp)/'copy.json'
            session = Session(lambda s:None,Reader())
            LocalState(p,session,new=True)
            raw = json.loads(p.read_bytes())
            raw['data']['w'][1] = .125
            p.write_text(json.dumps(raw))
            with self.assertRaises(ValueError):
                LocalState(p,session)


if __name__=='__main__':
    unittest.main()
