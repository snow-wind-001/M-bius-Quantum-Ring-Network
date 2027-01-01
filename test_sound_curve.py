"""Synthetic tests for the E18 prefix masks and absolute game clock."""
import random
import unittest

import numpy as np

from experiments.sound_curve import Check, Exam, Forks, PLAIN, curve, permute, run, summarize, tape
from mqr.studies.keel_agent import LanguageRow


class TestQuantityCurve(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seed = 18698
        cls.plan = permute(cls.seed, 'affine', PLAIN)
        cls.exam = Exam(cls.seed)
        cls.lang = {q.key[0]: LanguageRow.build(1., np.arange(32))
                    for b in cls.plan[0] for q in b}
        cls.features = dict(zip(PLAIN, range(8)))
        cls.root = Forks(cls.lang.__getitem__, cls.features)
        cls.original = run(cls.seed, 'affine', 'oracle', cls.features, cls.lang,
                           cls.exam, cls.root, schedule=cls.plan)
        cls.forks = [curve(cls.root.snapshots[h], cls.seed, cls.plan, cls.exam,
                           cls.root.snapshots[0].paid) for h in range(5)]

    def test_pure_observer(self):
        baseline = Check(self.lang.__getitem__, self.features, 'checked')
        row = run(self.seed, 'affine', 'oracle', self.features, self.lang, self.exam, baseline,
                  schedule=self.plan)
        self.assertEqual(row['trace'], self.original['trace'])

    def test_absolute_noise(self):
        rng = random.Random(self.seed+360101)
        for _ in range(768):
            rng.random()
        self.assertEqual(tape(self.seed), [rng.random() < .06 for _ in range(512)])

    def test_no_skipped_terms(self):
        for h in range(5):
            p = self.root.snapshots[h]
            self.assertEqual(p.moves, (2+h)*128)
            self.assertEqual(p.paid, self.forks[h]['prefix'])
            self.assertEqual(set(p.book), {q.key for b in self.plan[0][:2+h] for q in b})
            self.assertFalse(p.pending or p.history or p.measure)

    def test_same_full_clock(self):
        f = self.forks[-1]
        self.assertEqual(f['margins'], self.original['games'][24:40])
        self.assertEqual(f['start'], np.mean(self.original['joint_entry']))
        self.assertEqual(f['by_term'], [[r['hits'], r['cost']]
                                       for r in self.original['stages'][6:10]])

    def test_cost_and_windows(self):
        for row in self.forks:
            self.assertEqual(len(row['margins']), 16)
            self.assertEqual(row['paid'][0], 0)
            self.assertEqual(row['paid'][-1], row['new'])
            self.assertEqual(row['addressed']+row['old_terms']+row['new'], row['total'])
            self.assertEqual(len(row['paid']), 17)
            self.assertEqual(row['n80'], next((c for c, a in zip(row['paid'], row['accuracy'])
                                              if a >= .8), 513))

    def test_censored_pair(self):
        sample = [dict(row, n80=513, missed=1) for row in self.forks]
        report = summarize({1: sample, 2: sample})
        self.assertEqual(report['missed']['sum'], [2]*5)
        self.assertEqual(report['n80']['paired']['4-0'], [0., 0., 0.])


if __name__ == '__main__':
    unittest.main()
