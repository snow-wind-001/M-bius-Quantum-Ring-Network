"""E18 same-course forks. All tests use a synthetic language function."""
import unittest

import numpy as np

from experiments.sound_probe import (
    ARMS, HISTORY, NEW, SEEDS, Exam, Navigator, course, make_tasks, probe, signature, stage, summarize,
)
from experiments.sound_probe_matched import matched
from mqr.studies.keel_agent import LanguageRow


def encoding(text: str) -> LanguageRow:
    return LanguageRow.build(2., np.arange(32)+len(text))


class TestForks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seed = 18551
        cls.tasks, cls.order, cls.noise = make_tasks(cls.seed, 'cyclic')
        cls.stages, _, _ = course(cls.seed, 'cyclic')
        cls.panel = Exam(cls.seed)

    def fork(self, p, arm='shared', task='held'):
        return probe(p, arm, self.tasks[task], self.order, self.noise,
                     self.seed, self.panel, self.stages[0])

    def test_roles(self):
        for seed in SEEDS:
            cyclic, order, tape = make_tasks(seed, 'cyclic')
            irregular, extra, tape2 = make_tasks(seed, 'irregular')
            self.assertEqual(order, extra)
            self.assertEqual(tape, tape2)
            self.assertEqual(len(order), 128)
            self.assertEqual([order.count(j) for j in range(8)], [16]*8)
            steps, _, test = course(seed, 'cyclic')
            roots = {t.key[1]: t.lag for t in steps[0]}
            self.assertEqual(cyclic['held'], test)
            for a, b, c in zip(test, cyclic['novel'], irregular['novel']):
                self.assertEqual(a.key[:2], b.key[:2])
                self.assertEqual(b.key, c.key)
                self.assertEqual(a.sign, b.sign)
            for mod in NEW:
                shifts = [(t.lag-roots[t.key[1]])%8 for t in cyclic['novel'] if t.key[2] == mod]
                self.assertEqual(len(shifts), 2)
                self.assertEqual(shifts[0], shifts[1])

    def test_fork_isolation(self):
        parent = Navigator(encoding)
        stage(parent, self.stages[0], self.order, self.noise, self.seed, 0, self.panel)
        snapshot = signature(parent)
        for arm in ARMS:
            out = self.fork(parent, arm)
            self.assertEqual(snapshot, signature(parent))
            self.assertEqual(out['prior'], parent.paid)
            self.assertEqual(out['total'], parent.paid+out['new'])
            self.assertEqual(len(out['games']), 4)
            self.assertEqual(len(out['hits']), 128)
            self.assertEqual(out['wrong'], sum(y and b == '1' for y, b in
                                              zip(self.noise, out['buys'])))
            self.assertEqual(out['new'], out['buys'].count('1'))

    def test_hard_cap(self):
        p = Navigator(encoding)
        original = self.fork(p)
        limited = self.fork(p, 'shared64')
        self.assertEqual(limited['new'], 64)
        stop = next(i for i in range(1, 129) if limited['buys'][:i].count('1') == 64)
        self.assertEqual(limited['buys'][:stop], original['buys'][:stop])
        self.assertEqual(limited['hits'][:stop], original['hits'][:stop])
        self.assertNotIn('1', limited['buys'][stop:])
        self.assertGreater(limited['declined'], 0)

    def test_no_teacher_no_learning(self):
        p = Navigator(encoding)
        denied = stage(p, self.tasks['held'], self.order, self.noise, self.seed, 0,
                       self.panel, cap=0)
        self.assertEqual(p.moves, 128)
        self.assertFalse(p.paid or p.changes or p.address or p.shifts or p.polarity)
        self.assertEqual(denied['start'], denied['end'])
        self.assertEqual(denied['declined'], 128)
        self.assertEqual(denied['n80'], 1)
        self.assertEqual(denied['reached'], 0)

    def test_strict_payment(self):
        p = Navigator(encoding)
        rows = matched(self.seed, 'cyclic', p, self.panel)
        self.assertEqual(p.moves, 0)
        for task in rows.values():
            for row in task.values():
                self.assertEqual(row['new'], 48)
                self.assertEqual(row['buys'].count('1'), 48)
                self.assertEqual(len(row['games']), 4)

    def test_deterministic_receipts(self):
        first = self.fork(Navigator(encoding))
        second = self.fork(Navigator(encoding))
        self.assertEqual(first, second)
        for j, paid in enumerate(first['after']):
            self.assertEqual(paid, first['buys'][:32*j].count('1'))

    def test_identical_history_bootstrap(self):
        d = self.fork(Navigator(encoding))
        one = {h: {arm: d for arm in ARMS} for h in HISTORY}
        report = summarize([one, one])
        for contrast in report['comparisons'].values():
            for score in contrast.values():
                self.assertEqual(score, [0., 0., 0.])


if __name__ == '__main__':
    unittest.main()
