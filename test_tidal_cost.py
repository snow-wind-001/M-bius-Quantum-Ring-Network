"""Reliability checks for the closed-loop feedback-cost experiment."""
import itertools
import random
import unittest

import numpy as np

from analysis.tidal_cost_check import replay
from experiments.tidal_cost import prior, schedule
from mqr.studies.dune_agent import FULL
from mqr.studies.tidal_cost import Pupil, excess


class TestTidalCost(unittest.TestCase):
    def test_binary_cost(self):
        p = np.zeros(32)
        p[:4] = [.5, .25, .125, .125]
        self.assertEqual(excess(15, 1, 1, p), (0, .5))
        self.assertEqual(excess(15, 3, 0, p), (.25, .75))
        np.testing.assert_allclose(excess(15, 3, 0, p*.67), (.25, .75))
        for bad in (0, 15, 17):
            with self.assertRaises(ValueError):
                excess(15, bad, 0, p)

    def test_symmetry_and_nonnegative(self):
        p = np.random.default_rng(30600).dirichlet(np.ones(32))
        for n in range(2, 7):
            mask = (1 << n)-1
            for one in range(1, mask):
                a = excess(mask, one, 1, p)
                self.assertGreaterEqual(a[0], -1e-12)
                np.testing.assert_allclose(a, excess(mask, mask ^ one, 0, p), atol=1e-12)

    def test_new_tasks(self):
        tasks, exams = schedule(310001)
        used = set()
        for j in range(3):
            rows = [t for t, _, _ in tasks[91*j:91*(j+1)] if t.repeat < 0]
            names = {k for t in rows for k in (t.u, t.v)}
            self.assertEqual((len(rows), len(names)), (81, 18))
            self.assertFalse(names & used)
            used |= names
            self.assertEqual(len({t.text for t in rows}), 81)
            self.assertTrue(all((t.u, t.v) == (x.u, x.v) and t.code//8 != x.code//8
                                for t, x in zip(rows, exams[j], strict=True)))

    def test_no_ticket_no_change(self):
        s = Pupil()
        t = schedule(310003)[0][0][0]
        s.begin(t.u, t.v, prior.cues()[t.text])
        s.open()
        for p in range(32):
            s.push(p)
        for pair in itertools.islice(itertools.combinations(range(32, 100), 2), 8):
            s.offer(pair)
            s.settle(None)
        self.assertEqual(s.mask, FULL)
        s.finish()
        self.assertFalse(s.receipts or s.words or s.maps or s.memory.path)

    def test_causal_receipt(self):
        t = schedule(310004)[0][0][0]
        traces = []
        for arm in ('depth', 'queue'):
            s = Pupil(arm)
            s.begin(t.u, t.v, prior.cues()[t.text])
            trace, events = [s.guess.best], []
            hits = sum(prior.study.game(s, t, random.Random(100+i), trace, events) for i in range(2))
            record = [FULL, s.mask, hits, trace, list(s.receipts), 'x'*64, 0]
            replay(record, t.code)
            traces.append(events)
            s.receipts[0] = (*s.receipts[0][:3], 1-s.receipts[0][3])
            with self.assertRaises(AssertionError):
                replay([*record[:4], s.receipts, *record[5:]], t.code)
        self.assertEqual(*traces)


if __name__ == '__main__':
    unittest.main()
