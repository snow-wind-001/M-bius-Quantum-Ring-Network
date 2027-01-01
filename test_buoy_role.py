"""E14 local-role extraction, paid evidence and frozen choices, without external archives."""
from __future__ import annotations

from dataclasses import replace
from itertools import combinations
import unittest

import numpy as np

from experiments.buoy_cycle import EXAMS, text
from experiments.buoy_text import NAMES
from experiments.stride_arena import draw
from mqr.studies.buoy_query import tokenize
from mqr.studies.buoy_role import MODES, RoleReader, Roles, analyze

PAIR = ((0,1,2),(0,1,3))
VOCAB = tuple(n.lower() for n in NAMES)
KEYS = list(combinations(range(4),3))
TITLES = [{VOCAB[j] for j in triple} for triple in KEYS]


def observations(body: str) -> np.ndarray:
    return np.random.default_rng(919).normal(size=(len(tokenize(body)),5,1024))


def lesson(key: str = 'v') -> Roles:
    return Roles((key,),tuple((name,) for name in 'abcd'),np.arange(4),np.eye(4,5120))


def cases(n: int = 4) -> np.ndarray:
    a = -np.ones((n,32),dtype=int)
    a[0] = 1
    return a


def publish(reader: RoleReader, item: Roles) -> None:
    for _ in range(3):
        reader.offer(item,cases(),np.arange(32))
        reader.settle(True)


class RoleTests(unittest.TestCase):
    def test_balanced_cells_identify_same_dropped_context_only_from_positions(self) -> None:
        for family in EXAMS:
            evidence = []
            for cell in range(4):
                words,target = text(PAIR,family,cell)
                r = analyze(words,observations(words),VOCAB,TITLES,np.arange(4))
                np.testing.assert_allclose(r.vectors.mean(0),0.,atol=1.e-12)
                self.assertEqual(r.vectors.shape,(4,5120))
                self.assertEqual(sorted(r.row.tolist()),[0,1,2,3])
                evidence.append((r.key,r.names,int(r.row[KEYS.index(PAIR[target])])))
            self.assertEqual(len(set(evidence)),1)

    def test_permutation_of_archive_rows_and_missing_topics(self) -> None:
        words = text(PAIR,'B',1)[0]
        states = observations(words)
        ref = analyze(words,states,VOCAB,TITLES,np.arange(4))
        perm = np.array([3,0,1])
        actual = analyze(words,states,VOCAB,TITLES,perm)
        self.assertEqual(actual.names,ref.names)
        np.testing.assert_array_equal(actual.row,ref.row[perm])
        np.testing.assert_array_equal(actual.vectors,ref.vectors)

    def test_malformed_contexts_supports_and_vectors(self) -> None:
        words = text(PAIR,'A',2)[0]
        states = observations(words)
        for ids in (np.array([],dtype=int),np.array([2.,1.]),np.array([-1]),np.array([4]),
                    np.array([[1,3]]),np.array([2,2])):
            with self.assertRaises(ValueError):
                analyze(words,states,VOCAB,TITLES,ids)
        for malformed in ('Bison Mango Satin.', 'Bison Mango Satin Bison.',
                          'a b c Bison a b c Mango a b c Satin a b c Pencil'):
            with self.assertRaises(ValueError):
                analyze(malformed,observations(malformed),VOCAB,TITLES,np.arange(4))
        with self.assertRaises(ValueError):
            analyze(words,states,VOCAB,[set(VOCAB)],np.array([0]))
        with self.assertRaises(ValueError):
            analyze(words,states[:-1],VOCAB,TITLES,np.arange(4))
        states[0,0,0] = np.nan
        with self.assertRaises(ValueError):
            analyze(words,states,VOCAB,TITLES,np.arange(4))

    def test_passive_evaluations_are_read_only_and_reordered_labels_are_rejected(self) -> None:
        r, item = RoleReader('warm'), lesson()
        r.begin(item)
        np.testing.assert_array_equal(r.scores(item),np.zeros(4))
        self.assertEqual((r.paid,len(r.slots),len(r.signs),len(r.prototypes)),(0,0,0,0))
        r.offer(item,cases(),np.arange(32))
        r.settle(True)
        with self.assertRaises(ValueError):
            r.scores(replace(item,names=item.names[::-1]))
        self.assertEqual(r.paid,1)

    def test_independent_monitor_does_not_fit_votes_when_correct(self) -> None:
        r, item = RoleReader('cold'),lesson()
        for n in (1,2):
            pick,row,phase = r.offer(item,cases(),np.arange(32))
            self.assertEqual((pick,row,phase),(0,0,'teach'))
            self.assertEqual(r.settle(True),'update')
            np.testing.assert_array_equal(r.slots[item.key].votes,[n,-n,-n,-n])
        _,row,phase = r.offer(item,cases(),np.arange(31,-1,-1))
        self.assertEqual((row,phase),(31,'monitor'))
        self.assertEqual(r.settle(True),'publish')
        slot = r.slots[item.key]
        np.testing.assert_array_equal(slot.votes,[2,-2,-2,-2])
        self.assertEqual((slot.count,r.paid,len(r.prototypes)),(3,3,1))
        self.assertEqual([r.signs[k] for k in item.names],[1,-1,-1,-1])
        self.assertEqual(r.offer(item,cases(),np.arange(32)),(0,None,'wake'))
        self.assertEqual(r.paid,3)

    def test_bad_monitor_charges_and_resumes_teaching(self) -> None:
        r,item = RoleReader('cold'),lesson()
        for _ in range(2):
            r.offer(item,cases(),np.arange(32))
            r.settle(True)
        self.assertEqual(r.offer(item,cases(),np.arange(32))[2],'monitor')
        self.assertEqual(r.settle(False),'failed')
        self.assertEqual((len(r.signs),len(r.prototypes),r.paid),(0,0,3))
        self.assertIsNone(r.slots[item.key].choice)
        np.testing.assert_array_equal(r.slots[item.key].votes,[1,-1,-1,-1])
        self.assertEqual(r.offer(item,cases(),np.arange(32))[2],'teach')

    def test_unavailable_leader_cannot_publish_or_buy_after_registration(self) -> None:
        r,item = RoleReader('cold'),lesson()
        absent = replace(item,row=np.array([1,2,3]))
        for _ in range(2):
            r.offer(item,cases(),np.arange(32))
            r.settle(True)
        self.assertEqual(r.offer(absent,cases(3),np.arange(32))[2],'teach')
        r.settle(True)
        self.assertEqual(r.slots[item.key].votes[0],2)
        self.assertEqual(r.offer(item,cases(),np.arange(32))[2],'monitor')
        self.assertEqual(r.settle(True),'publish')
        self.assertEqual(r.offer(absent,cases(3),np.arange(32))[1:],(None,'unavailable'))
        self.assertEqual(r.paid,4)

    def test_priors_only_on_first_observation_and_published_addresses_immutable(self) -> None:
        r = RoleReader('warm')
        a,b,c = [lesson(name) for name in 'abc']
        r.offer(b,cases(),np.arange(32))
        r.settle(False)
        before = r.scores(b).copy()
        publish(r,a)
        np.testing.assert_array_equal(r.scores(b),before)
        np.testing.assert_array_equal(r.scores(a),[1,0,0,0])
        np.testing.assert_allclose(r.scores(c),[4,-2,-2,-2],atol=1.e-12)
        self.assertEqual(r.offer(c,cases(),np.arange(32))[2],'teach')
        r.settle(False)
        r.signs.clear()
        r.prototypes.clear()
        np.testing.assert_array_equal(r.scores(a),[1,0,0,0])
        np.testing.assert_allclose(r.scores(c),[3,-1,-1,-1],atol=1.e-12)

    def test_role_transfer_ablations_use_only_permitted_inputs(self) -> None:
        expected = {'warm':[4,-2,-2,-2],'no_loop':[4,-2,-2,-2],
                    'lexical':[2,-2,-2,-2],'neural':[2,0,0,0]}
        for mode in MODES:
            r = RoleReader(mode)
            publish(r,lesson())
            self.assertEqual(r.prototypes[0].shape,(4096 if mode=='no_loop' else 5120,))
            np.testing.assert_allclose(r.scores(lesson('new')),expected.get(mode,[0]*4))
        with self.assertRaises(ValueError):
            RoleReader('unknown')

    def test_malformed_inputs_do_not_start_a_learning_slot(self) -> None:
        r,item = RoleReader('warm'),lesson()
        for p in (np.arange(32,dtype=float),np.arange(32).reshape(1,-1),
                  np.arange(1,33),np.arange(31),np.zeros(32,dtype=int)):
            with self.assertRaises(ValueError):
                r.offer(item,cases(),p)
        for a in (cases(2),np.zeros((4,32)),cases()[:,:31]):
            with self.assertRaises(ValueError):
                r.offer(item,a,np.arange(32))
        self.assertFalse(r.slots)
        self.assertIsNone(r.pending)
        self.assertEqual(r.paid,0)

    def test_no_contrast_no_purchase_and_repeated_verdict_rejected(self) -> None:
        r,item = RoleReader('cold'),lesson()
        self.assertEqual(r.offer(item,np.ones((4,32)),np.arange(32)),(0,None,'same'))
        with self.assertRaises(ValueError):
            r.settle(True)
        r.offer(item,cases(),np.arange(32))
        with self.assertRaises(RuntimeError):
            r.offer(lesson('new'),cases(),np.arange(32))
        for invalid in (0,1,None,np.bool_(True),[False]):
            with self.assertRaises(ValueError):
                r.settle(invalid)
        self.assertEqual(r.paid,0)
        r.settle(False)
        self.assertEqual(r.paid,1)
        with self.assertRaises(ValueError):
            r.settle(True)

    def test_legal_teaching_window_pays_only_after_game_end(self) -> None:
        item = lesson()
        for mode,expected in [('cold',7),('random',2)]:
            r = RoleReader(mode)
            ep = draw(34471,18)
            a = np.ones((4,32),dtype=int)
            a[1,2] = -1
            a[2:,7] = -1
            pick,row,phase = r.offer(item,a,np.arange(32))
            self.assertEqual((row,phase),(expected,'teach'))
            mask = np.arange(32)==row
            ep.play(a[pick])
            with self.assertRaises(RuntimeError):
                ep.feedback(a[1],mask)
            ep.reply()
            ep.finish(a[2])
            bit, = ep.feedback(a[1],mask)
            self.assertEqual(bit,bool(a[1,row]==a[pick,row]))
            self.assertEqual((ep.complete,ep.paid,r.paid),(32,1,0))
            r.settle(bit)
            self.assertEqual(ep.paid,r.paid)


if __name__ == '__main__':
    unittest.main()
