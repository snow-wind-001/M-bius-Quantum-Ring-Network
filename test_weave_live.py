"""Regrade the two-process interaction from actually billed action rows."""
from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np


def grade(histories: list, table: list) -> np.ndarray:
    out = []
    for black, white, *_ in histories:
        k = 8*(black>=50)+4*(white>=50)+2*(black%10>=5)+(white%10>=5)
        out.append(table[k])
    return np.array(out)


class ExternalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(__file__).resolve().parent
        cls.data = json.loads((cls.root/'analysis/results/weave_live.json').read_text())

    def test_payment_restart_and_actions(self) -> None:
        d = self.data
        start, second, end = d['stages']
        paid = start['total']
        self.assertEqual(len(d['teaching']),32)
        self.assertEqual(len(set(d['names'])),32)
        for i, (t, course) in enumerate(zip(d['tables'], d['teaching'],strict=True)):
            if i==20:
                self.assertEqual(paid,second['total'])
            begin = paid
            self.assertEqual(len(course['trace']),6)
            for row in course['trace']:
                truth=grade(row['histories'],t)
                take = row['rows']
                self.assertEqual(take,sorted(set(take)))
                self.assertEqual((truth==row['a'])[take].tolist(),row['feedback'])
                self.assertEqual(row['paid'],len(take))
                paid+=len(take)
            self.assertEqual(row['paid'],8)
            dec = course['decision']
            self.assertEqual(dec['total'],paid)
            self.assertEqual(dec['labels'],paid-begin)
            if dec['operation']=='add':
                self.assertGreaterEqual(sum(row['feedback']),7)
                self.assertLessEqual(8*dec['fit_errors'],dec['labels']-8)
        self.assertEqual(paid,end['total'])
        self.assertEqual(paid-start['total'],end['primary'])
        self.assertEqual(d['former'],d['after'])
        self.assertEqual(d['restart'],d['answers'][0][0])

    def test_growth_uses_new_capacity_and_keeps_the_previous_student(self) -> None:
        d=json.loads((self.root/'analysis/results/weave_extend.json').read_text())
        self.assertEqual(d['source'],self.data['digest'])
        self.assertEqual(d['start']['pairs'],d['start']['capacity_before'])
        self.assertEqual(d['end']['pairs'],d['start']['pairs']+1)
        self.assertEqual(d['end']['capacity'],48)
        self.assertLess(d['drift'],1e-8)
        self.assertFalse(np.any(np.abs(np.array(self.data['tables']) @ d['table'])==16))
        n=0
        for row in d['history']:
            truth=grade(row['history'],d['table'])
            self.assertEqual(row['correct'],(truth==row['actions'])[row['indices']].tolist())
            n+=len(row['indices'])
        self.assertEqual(d['start']['total']+n,d['end']['total'])
        exam=grade([h for block in d['tests'] for h in block],d['table'])
        for r in d['before']+d['after']:
            self.assertEqual(int(np.sum(exam==r['actions'])),r['correct'])
            self.assertEqual(int(np.sum(np.where(exam==1,362,425)==r['top'])),r['native'])

    def test_native_terminal_scores(self) -> None:
        d=self.data
        exam=[h for block in d['exams'] for h in block]
        for i, t in enumerate(d['tables']):
            y=grade(exam,t)
            self.assertEqual((len(y),int(y.sum())),(128,0))
            for j,rows in enumerate(d['answers'][i]):
                action,top=np.asarray(rows).T
                self.assertEqual(np.mean(action==y),d['hits'][i][j])
                self.assertEqual(np.mean(top==np.where(y==1,362,425)),d['native'][i][j])


if __name__=='__main__':
    unittest.main()
