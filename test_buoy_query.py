"""Offline E14 tests with synthetic word states, archive titles and complete legal transactions."""
from __future__ import annotations

from collections import Counter
from itertools import combinations
import unittest

import numpy as np

from experiments.buoy_online import evaluate, transact
from experiments.buoy_text import EXAMS, HAN, NAMES, TASKS, design, instruction
from experiments.stride_arena import draw
from mqr.studies.buoy_query import DIM, WIDTH, Library, Query, Reader, recent, tokenize, view

PAIR = ((0, 1, 2), (0, 1, 3))


def hidden(text: str) -> np.ndarray:
    """One synthetic vector per word and layer. No semantic or teacher input."""
    x = np.zeros((len(tokenize(text)), 2, DIM), dtype=np.float32)
    for j, word in enumerate(tokenize(text)):
        slot = sum((i+1)*ord(c) for i,c in enumerate(word)) % (DIM//2)
        x[j,0,slot] = 1.
        x[j,1,DIM//2+slot] = -1.
    return x


def archive(names: tuple) -> Library:
    """All twenty triples of six visible words, including irrelevant documents."""
    titles = ['Test '+' and '.join(names[i] for i in key)+' now.'
              for key in combinations(range(6),3)]
    return Library(titles, [hidden(t) for t in titles])


def synthetic_query(col: int = 0) -> Query:
    states = np.zeros((4,WIDTH))
    states[:,col:col+4] = np.eye(4)
    return Query(np.array([5,8,11,20]),states,False,8)


class BuoyQueryTests(unittest.TestCase):
    def test_causal_layers_and_four_word_history(self) -> None:
        x = hidden('One two three four five six.')
        h = view(x)
        np.testing.assert_allclose(np.linalg.norm(h,axis=1),1.,atol=1.e-13)
        x[:,0,DIM//2:] = 100.
        x[:,1,:DIM//2] = -100.
        np.testing.assert_array_equal(view(x),h)
        trace = recent(h)
        for t in range(len(h)):
            for age in range(4):
                expect = h[t-age] if age <= t else np.zeros(DIM)
                np.testing.assert_array_equal(trace[t,age],expect)
        np.testing.assert_array_equal(recent(h[:4]),trace[:4])

    def test_malformed_archive_and_alignment(self) -> None:
        with self.assertRaises(ValueError):
            Library(['abc','abc'],[hidden('abc')]*2)
        with self.assertRaises(ValueError):
            Library(['a b','b a'],[hidden('a b')]*2)
        with self.assertRaises(ValueError):
            Library(['a','b'],[hidden('a b'),hidden('b')])
        lib = archive(NAMES)
        with self.assertRaises(ValueError):
            lib.match('Equal length',hidden('Equal'))
        bad = hidden('A')
        bad[0,0,0] = np.nan
        with self.assertRaises(ValueError):
            lib.match('A',bad)
        with self.assertRaises(ValueError):
            view(np.zeros((3,DIM)))

    def test_four_same_bag_queries_do_not_reveal_the_correct_pair(self) -> None:
        lib = archive(NAMES)
        keys = list(combinations(range(6),3))
        expected = [i for i,k in enumerate(keys) if max(k)<4]
        for family in EXAMS.replace('Z',''):
            observations = []
            for cell in range(4):
                text,target = instruction(PAIR,family,cell)
                observations.append(Counter(tokenize(text)))
                self.assertEqual(target,cell//2)
                q = lib.match(text,hidden(text))
                self.assertFalse(q.fallback)
                self.assertEqual(q.indices.tolist(),expected)
                self.assertEqual(q.features.shape,(4,WIDTH))
                self.assertEqual({keys[i] for i in q.indices}-set(PAIR),{(0,2,3),(1,2,3)})
                np.testing.assert_allclose(q.features.sum(0),0.,atol=1.e-12)
            self.assertTrue(all(b == observations[0] for b in observations))

    def test_relabeling_and_exact_singleton(self) -> None:
        original = archive(NAMES)
        aliases = ('Taro','Peach','Nut','Lime','Tea','Barley')
        alternate = archive(aliases)
        self.assertEqual(set(alternate.vocab),{v.lower() for v in aliases})
        left, right = 'Use Mango Pencil Bison Satin.', 'USE PEACH, LIME, TARO, NUT!'
        q = original.match(left,hidden(left))
        r = alternate.match(right,hidden(left))
        np.testing.assert_array_equal(q.indices,r.indices)
        np.testing.assert_array_equal(q.features,r.features)
        alone = 'Pick Taro, Peach and Nut.'
        single = alternate.match(alone,hidden(alone))
        np.testing.assert_array_equal(single.indices,[0])
        np.testing.assert_array_equal(single.features,np.zeros((1,WIDTH)))

    def test_indirect_colors_and_no_chinese_dictionary(self) -> None:
        lib = archive(NAMES)
        for cell in range(4):
            text,keep = instruction(PAIR,'R',cell)
            blue = NAMES[2+cell%2]
            red = NAMES[3-cell%2]
            self.assertIn(blue+' is blue and '+red+' is red', text)
            desired = 'blue' if blue == NAMES[2+keep] else 'red'
            self.assertIn('keep the '+desired+' rule',text)
            chinese,keep_zh = instruction(PAIR,'Z',cell)
            self.assertIn('keep '+HAN[2+keep_zh]+'.',chinese)
            self.assertTrue(set(tokenize(chinese)).isdisjoint(lib.vocab))
            q = lib.match(chinese,hidden(chinese))
            self.assertTrue(q.fallback)
            self.assertEqual(len(set(q.indices)),4)
            self.assertTrue(np.isfinite(q.features).all())

    def test_design_disjoint_questions_balanced_per_stage(self) -> None:
        titles = list(combinations(range(10),3))
        train,test = design(710,titles)
        self.assertEqual((len(train),len(test)),(96,8))
        self.assertEqual((train,test),design(710,titles))
        sets = [frozenset(a+b) for (a,b),_,_ in train+test]
        self.assertTrue(all(len(x)==4 for x in sets))
        self.assertEqual(len(set(sets)),104)
        for j,task in enumerate(TASKS):
            rows = [q for _,_,qs in train[24*j:24*(j+1)] for q in qs]
            self.assertEqual(Counter((t,c) for t,c,_,_ in rows),{(task,c):6 for c in range(4)})
        for _,_,qs in test:
            self.assertEqual([(t,c) for t,c,_,_ in qs],[(t,c) for t in EXAMS for c in range(4)])
        with self.assertRaises(ValueError):
            design(710,titles[:2])

    def test_payment_requires_exactly_one_boolean_per_offer(self) -> None:
        r = Reader()
        actions = np.ones((4,32),dtype=int)
        with self.assertRaises(ValueError):
            r.settle(True)
        with self.assertRaises(ValueError):
            r.offer(synthetic_query(),actions[:3],0)
        self.assertIsNone(r.pending)
        r.offer(synthetic_query(),actions,0)
        with self.assertRaises(RuntimeError):
            r.offer(synthetic_query(),actions,0)
        for bad in (0,1,[True],np.bool_(True),None):
            with self.assertRaises(ValueError):
                r.settle(bad)
            self.assertIsNotNone(r.pending)
            self.assertEqual(r.clock,0)
        result = r.settle(False)
        self.assertEqual(r.clock,1)
        self.assertEqual(result['compatible'],0)
        self.assertFalse(result['information'])
        self.assertEqual(result['step'],0.)
        with self.assertRaises(ValueError):
            r.settle(False)
        self.assertEqual(r.clock,1)

    def test_offer_freezes_only_purchased_observation(self) -> None:
        q = synthetic_query()
        r = Reader()
        actions = np.ones((4,32),dtype=int)
        actions[2:,7] = -1
        chosen,output,row = r.offer(q,actions,0)
        self.assertEqual((chosen,row),(5,7))
        actions[:] = 1
        output[:] = -1
        q.features[:] = 0.
        result = r.settle(False)
        self.assertEqual(result['compatible'],2)
        self.assertGreater(result['step'],0.)
        self.assertGreater(r.w[2],r.w[0])
        self.assertIsNone(r.pending)

    def test_anchor_cadence_cache_limit_and_ablation_state(self) -> None:
        actions = -np.ones((4,32),dtype=int)
        actions[0] = 1
        for mode,kept,saved in [('full',3,16),('free',0,16),
                                 ('isotropic',3,0),('both_off',0,0)]:
            r = Reader(mode)
            for i in range(24):
                r.offer(synthetic_query(4*i),actions,i)
                change = r.settle(True)
                self.assertEqual(len(r.anchors),i//8+1 if kept else 0)
                self.assertLessEqual(change['drift'],1.e-12)
            self.assertEqual((len(r.anchors),len(r.memory),r.clock),(kept,saved,24))
            if saved:
                self.assertEqual(np.flatnonzero(r.memory[0])[0],32)
            if kept:
                anchor = r.values[0]
                r.offer(synthetic_query(),actions,1)
                r.settle(False)
                self.assertAlmostEqual(float(r.anchors[0] @ r.w),anchor,places=11)

    def test_linear_ablation_excludes_only_the_product_coordinates(self) -> None:
        commands = np.ones((4,32),dtype=int)
        commands[1:] = -1
        q = synthetic_query(WIDTH-4)
        full,linear = Reader(),Reader('linear')
        for student in (linear,full):
            student.offer(q,commands,1)
            student.settle(True)
        self.assertGreater(np.linalg.norm(full.w),0.)
        np.testing.assert_array_equal(linear.w,np.zeros(WIDTH))
        linear.offer(synthetic_query(),commands,1)
        self.assertGreater(linear.settle(True)['step'],0.)

    def test_legal_settlement_does_not_leak_unbought_truth_or_target(self) -> None:
        arena = draw(87011,10)
        q = synthetic_query()
        programs = np.ones((4,32),dtype=int)
        programs[1] = -1
        programs[2] = arena.truth[:,0,0]
        programs[3] = -programs[2]
        follow = np.column_stack((np.ones(32,dtype=int),-np.ones(32,dtype=int)))
        a,b = Reader(),Reader()
        truth = programs[0].copy()
        changed = -truth
        changed[3] = truth[3]
        first = transact(a,(q,programs,3,arena,follow,truth,5,'text'))
        other = transact(b,(q,programs,3,arena,follow,changed,11,'text'))
        self.assertEqual((a.clock,b.clock,arena.complete,arena.paid),(1,1,0,0))
        self.assertEqual((first['hits'],other['hits']),(32,1))
        self.assertEqual(first['row'],3)
        self.assertNotEqual(first['target'],other['target'])
        self.assertEqual({k:v for k,v in first.items() if k not in ('hits','target')},
                         {k:v for k,v in other.items() if k not in ('hits','target')})
        np.testing.assert_array_equal(a.w,b.w)
        np.testing.assert_array_equal(a.memory,b.memory)

    def test_evaluation_separates_correct_skill_from_correct_action(self) -> None:
        q = synthetic_query()
        actions = np.ones((4,32),dtype=int)
        actions[1] *= -1
        target = np.ones(32,dtype=int)
        items = [(q,8,actions,target,actions[1],'question',actions[1]) for _ in range(32)]
        w = np.eye(2,WIDTH)
        results = evaluate(items,w)
        self.assertEqual(results['route'],[0.,1.])
        self.assertEqual(results['four'],[0.,1.])
        self.assertEqual(results['action'],[1.,0.])
        self.assertEqual(results['regret'],[-1.,0.])
        self.assertEqual(results['oracle'],0.)
        self.assertEqual(results['recall'],1.)
        with self.assertRaises(ValueError):
            evaluate(items[:-1],w)


if __name__ == '__main__':
    unittest.main()
