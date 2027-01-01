"""Offline E19 prefix tests. No Qwen checkpoint or data downloads."""
import pickle
import unittest

import numpy as np

from experiments.shore_matched import ARMS, Check, fork, prefix, stable, summarize
from experiments.shore_text import PAIRS, WORDS


class TestSharedPrefix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seed = 19081
        keys = dict(zip(WORDS, np.random.default_rng(190).normal(size=(len(WORDS), 64))))
        margins = {s: 1.-2*i for p in PAIRS for i, s in enumerate(p)}
        cls.check = Check(cls.seed, dict(keys=keys, margins=margins))
        models, rows = prefix(cls.check, cls.seed, 'compose')
        cls.p = models[-1]
        cls.original = pickle.dumps(cls.p)
        cls.before = sum(v['paid'] for v in rows)
        cls.limited = {arm: fork(cls.p, cls.check, cls.seed, 'compose', arm, 'each16')
                       for arm in ARMS}

    def test_exact_caps(self):
        self.assertEqual(self.p.paid, self.before)
        self.assertEqual(pickle.dumps(self.p), self.original)
        for rec in self.limited.values():
            self.assertEqual(rec['prior'], self.before)
            self.assertEqual(rec['costs'], [16, 16, 16, 16])
            self.assertEqual(rec['total'], self.before+64)
            self.assertEqual(rec['unused'], 0)
            self.assertEqual(len(rec['margins']), 16)

    def test_recall(self):
        for arm in ARMS:
            row = self.limited[arm]
            self.assertEqual(row['old'], [row['old_start']]*17)
            self.assertLess(row['drift'], 1.e-9)

    def test_first_paid(self):
        for row in self.limited.values():
            first = next((n for n, value in row['exams'] if value >= .8), None)
            self.assertEqual(row['n80'], 65 if first is None else first)
            self.assertEqual(row['missed'], int(first is None))

    def test_full_budget(self):
        natural = fork(self.p, self.check, self.seed, 'fresh', 'compose', 'native')
        pooled = fork(self.p, self.check, self.seed, 'fresh', 'compose', 'pool80')
        self.assertEqual(pooled['paid'], min(natural['paid'], 80))
        self.assertEqual(pooled['traces'][0], natural['traces'][0])
        self.assertEqual(pickle.dumps(self.p), self.original)

    def test_trace_guard(self):
        self.assertEqual(stable(dict(ms=1, v=[dict(ms=4, trace='x')])), dict(v=[dict(trace='x')]))
        with self.assertRaises(ArithmeticError):
            fork(self.p, self.check, self.seed, 'fresh', 'compose', 'native', {})

    def test_pairing(self):
        same = {k: self.limited['compose'] for k in ARMS}
        result = summarize([same, same])
        self.assertEqual(result['local']['compose_minus']['online'], [0., 0., 0.])


if __name__ == '__main__':
    unittest.main()
