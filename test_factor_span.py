"""E8 offline checks for ordered representations, updates and external teaching logs."""
from __future__ import annotations

from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from experiments.factor_pairs import Control, schedule
from mqr.studies.factor_span import Augmented, Spans, REG
from mqr.studies.relay_student import Query
from test_compose_student import QUERIES as Q, trained


class SpanTests(unittest.TestCase):
    def test_only_pairs_see_reversal(self) -> None:
        spans = Spans(7)
        x = np.random.default_rng(8410).normal(size=(9, 7))
        np.testing.assert_allclose(spans.cue(x, singles=True), spans.cue(x[::-1], singles=True),
                                   rtol=0, atol=1e-14)
        self.assertGreater(np.linalg.norm(spans.cue(x)-spans.cue(x[::-1])), .5)
        for seq in [x[:1], x, x[::-1]]:
            self.assertAlmostEqual(np.linalg.norm(spans.cue(seq)), 1.)
        with self.assertRaises(ValueError):
            spans.cue(x[:0])

    def test_augmented_steps_protect_close_keys_and_equal_batch_ridge(self) -> None:
        student = Augmented(trained())
        for k, code in enumerate([9, 6, 10]):
            old_w = student.w.copy()
            old_private = np.pad(student.private, ((0, 0), (0, 2)))
            rows = tuple(Query((Q[4].cue+.002*q.cue)/np.hypot(1., .002), 0., 1.)
                         for q in Q[5+2*k:7+2*k])
            op, step = student.register(rows, code)
            self.assertEqual(op, 'add')
            self.assertAlmostEqual(step, np.hypot(np.linalg.norm(student.w-old_w),
                                                  np.linalg.norm(student.private-old_private)))
            self.assertLess(student.check(), 1e-10)
            self.assertLess(student.cost()['ridge_error'], 1e-9)
            full = np.column_stack((student.c, np.sqrt(REG)*np.eye(len(student.c))))
            direct = np.linalg.lstsq(full, student.f[student.ids], rcond=None)[0].T
            np.testing.assert_allclose(direct, np.column_stack((student.w, student.private)),
                                       rtol=0, atol=1e-10)
            probe = np.r_[1., Q[4].cue]
            np.testing.assert_allclose(student.score_vector(probe), direct[:, :13] @ probe,
                                       atol=1e-10, rtol=0)
        saved = student.private.copy(), student.w.copy(), student.last_norm
        with patch.object(student, 'check', side_effect=ArithmeticError):
            with self.assertRaises(ArithmeticError):
                student.register(Q[10:12], 8)
        np.testing.assert_array_equal(saved[0], student.private)
        np.testing.assert_array_equal(saved[1], student.w)
        self.assertEqual(saved[2], student.last_norm)

    def test_protected_control_and_whole_pair_split(self) -> None:
        for arm in ('local', 'atoms'):
            student = Control(trained(), arm)
            student.register(Q[4:6], 9)
            student.register(Q[6:8], 6)
            self.assertEqual(student.check() < 1e-10, arm == 'atoms')
        held = Counter()
        for seed in range(8201, 8225):
            tasks, unseen = schedule(seed)
            self.assertEqual(len(set(tasks+unseen)), 24)
            self.assertEqual(len({t[:2] for t in unseen}), 1)
            self.assertTrue({t[:2] for t in unseen}.isdisjoint(t[:2] for t in tasks))
            held[unseen[0][:2]] += 1
        self.assertEqual(held, Counter({ij: 4 for ij in combinations(range(4), 2)}))


class LiveReceiptTests(unittest.TestCase):
    def test_only_requested_moves_paid_and_old_actions_unchanged(self) -> None:
        path = Path(__file__).resolve().parent/'analysis/results/factor_live.json'
        data = json.loads(path.read_text())

        def answers(histories, spec):
            x, y, code = spec
            out = []
            for black, white, *_ in histories:
                bits = (black >= 50, white >= 50, black % 10 >= 5, white % 10 >= 5)
                out.append(bool(code & (1 << (2*bits[x]+bits[y]))))
            return np.array(out)

        total = data['start']['total']
        for lesson, item in zip(data['records'], data['after'][-4::2], strict=True):
            self.assertEqual(len(lesson['windows']), 4)
            initial = total
            for w in lesson['windows']:
                action, receipt = w['action'], w['receipt']
                ids = action['requested']
                self.assertEqual(sorted(set(ids)), ids)
                truth = answers(w['histories'], item['spec'])
                rewards = (np.array(action['answer']) == 'A') == truth
                self.assertEqual(w['reward'], rewards[ids].tolist())
                total += len(ids)
                self.assertEqual((receipt['paid'], receipt['correct'], receipt['total']),
                                 (len(ids), sum(w['reward']), total))
            self.assertEqual(lesson['release']['labels'], total-initial)
            self.assertEqual(lesson['release']['operation'], 'add')
            self.assertEqual(len(w['reward']), 8)
            self.assertGreaterEqual(sum(w['reward']), 7)
        self.assertEqual(data['end']['total'], total)
        exams = [h for batch in data['exams'] for h in batch]
        for i, (pre, post) in enumerate(zip(data['before'], data['after'], strict=True)):
            self.assertEqual(pre['question'], post['question'])
            if i < data['old_prompts']:
                self.assertEqual(pre, post)
            for result in (pre, post):
                goal = answers(exams, result['spec'])
                ab = np.unpackbits(np.frombuffer(bytes.fromhex(result['actions']), np.uint8))
                native = np.array(result['top']) == np.where(goal, 362, 425)
                self.assertEqual(result['hits'], [int((ab == goal).sum()), int(native.sum())])
            if i >= data['old_prompts']:
                self.assertEqual(post['hits'], [len(exams)]*2)


if __name__ == '__main__':
    unittest.main()
