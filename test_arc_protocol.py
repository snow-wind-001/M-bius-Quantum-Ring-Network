"""Exact, deterministic E31 invariants. No model loading or network dependencies."""
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from analysis.arc_check import audit
from analysis.arc_grid import verify_grid
from analysis.arc_noise import run
from analysis.arc_score import cost
from experiments.arc_classroom import Journal
from experiments.arc_study import EVAL, schedule, SEEDS
from mqr.studies.arc_protocol import (
    ALL, LINEAR, REPLY, Lesson, Network, Reader, compose, execute, inverse, tree,
)
from mqr.studies.arc_certificate import Certified
from mqr.studies.arc_noise import Grid
from mqr.studies.tidal_words import TRAIN


class Player:
    def reply(self, b):
        return min(b.legal_moves(include_pass=False))


def learn(i, hint=None):
    trial = Certified(hint)
    while (q := trial.next_question()) >= 0:
        x = trial.commit(q,(1,0))
        trial.grade(1-x == REPLY[i][q])
    return trial


class ProtocolTests(unittest.TestCase):
    def test_historical_labels_do_not_leak(self):
        for seed in SEEDS:
            keys, tasks = schedule(seed, 6)
            labels = keys+[t[3] for t in tasks]
            self.assertEqual(len(set(labels)),53)
            self.assertFalse(set(labels) & set(EVAL))
            self.assertEqual(len({t[:2] for t in tasks}),45)
            self.assertEqual(sum(t[4] for t in tasks),6)

    def test_singleton_and_single_corruption(self):
        self.assertEqual(tree(ALL)[0],112)
        self.assertEqual(audit()['wrong'],{1:672})
        self.assertEqual(run()['adaptive']['one'],1344)
        self.assertEqual(verify_grid(),dict(clean_8=168, fault_9=1344))

    def test_precommit_order(self):
        for k in (Lesson, Certified, Grid):
            s = k(2)
            with self.assertRaises(ValueError):
                s.grade(True)
            q = s.next_question()
            before = s.best
            x = s.commit(q,(1,0))
            self.assertEqual(x,1-REPLY[before][q])
            self.assertEqual(s.steps,0)
            with self.assertRaises(ValueError):
                s.next_question()
            with self.assertRaises(ValueError):
                s.grade(1)
            s.grade(False)
            self.assertNotEqual(before,s.best)

    def test_paths(self):
        for a, b in product(range(6),repeat=2):
            for direct in (True,False):
                net = Network(direct)
                self.assertEqual(net.transport(0,2),(None,0))
                self.assertFalse(net.publish(0,2,Lesson(3)))
                net.publish(0,1,learn(a*4+3))
                net.publish(2,1,learn(b*4+2))
                expected = compose(inverse(LINEAR[b]), LINEAR[a])
                self.assertEqual(net.transport(0,2),(LINEAR.index(expected),1))
                self.assertEqual(net.transport(2,0),(LINEAR.index(inverse(expected)),1))

    def test_no_self_reinforcement(self):
        graph = Network()
        trial = Lesson(0)
        while (q:=trial.next_question())>=0:
            trial.commit(q,(1,0))
            trial.grade(True)
        self.assertTrue(len(trial.keep)>1)
        self.assertFalse(graph.publish(0,1,trial))
        self.assertFalse(graph.links)

    def test_ring_readback(self):
        for p,c in product(ALL,range(2)):
            for seq in ((1,0),(0,1,3,1,2,1),(1,)*32):
                self.assertEqual(execute(p,seq,c),execute(p,seq,c,'direct'))
        self.assertNotEqual(execute(0,(1,0),0),execute(0,(1,0),0,'cut'))

    def test_protected_rows(self):
        rng = np.random.default_rng(817)
        bank = rng.normal(size=(10,5)), rng.normal(size=(10,4))
        x = Reader(bank)
        x.learn({1:2})
        old = x.resolve(list(range(10)))
        x.learn({3:1,6:0})
        self.assertEqual(x.resolve([1,3,6]),(2,1,0))
        with self.assertRaises(ValueError):
            x.learn({1:0})
        y = Reader(bank)
        y.learn(dict(list(x.paid.items())[:1]))
        self.assertEqual(old,y.resolve(list(range(10))))

    def test_failure_coding(self):
        self.assertEqual(cost(np.array([.8,.75,.9])),0)
        self.assertEqual(cost(np.array([.8,.75,.9]),True),2)
        self.assertEqual(cost(np.array([.8,.75]),True),11)
        self.assertEqual(cost(np.array([.2,.7])),11)

    def test_receipt_and_recovery(self):
        with TemporaryDirectory() as folder:
            p = Path(folder)/'trial'
            j = Journal(p,31331,Player())
            def push(op, **kw):
                return j.handle(dict(version=j.version,op=op,**kw))
            with self.assertRaises(ValueError):
                push('ask',signal=[True,2,0])
            view = push('ask',signal=[0,1,1])
            with self.assertRaises(ValueError):
                j.handle(dict(version='stale',op='mark',correct=True))
            self.assertEqual(Journal(p,0,None).view(),view)
            while view['pending']:
                d = view['last']
                answer = (d['c'],1-d['c'],0,1)[d['natural']]
                first = view['paid']==0
                view = push('mark',correct=(d['end']==answer) != first)
                if first:
                    view = push('correct')
                if not view['saved']:
                    view = push('ask',signal=[0,1,0])
            self.assertEqual(view['paid'],8)
            self.assertEqual(view['saved'][0]['rule'],[0,1,2,3])
            self.assertEqual(Journal(p,0,None).view(),view)
            text = next(w for g in TRAIN for w in g if j.tutor.bank[w] not in j.tutor.known)
            for c in range(2):
                row = push('teach',signal=[0,1,1],text=text)
                self.assertEqual(row['last']['c'],c)
                push('mark',correct=True)
            view = push('test',signal=[0,1,0],text=text)
            self.assertEqual(view['last']['version'],8)
            self.assertEqual((view['known'],view['paid']),(9,10))
            self.assertEqual(Journal(p,0,None).view(),view)


if __name__=='__main__':
    unittest.main()
