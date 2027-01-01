"""Single-query certificate checks with no language weight or network access."""
import random
import unittest

import numpy as np

from experiments.tidal_cost_isolate import base, game, trial
from mqr.studies.dune_agent import FULL
from mqr.studies.tidal_cost_isolate import Examiner, isolate, table, votes


class TestTidalIsolate(unittest.TestCase):
    def test_all_geometry_against_teacher(self):
        a, b, packed = table()
        self.assertEqual(packed.shape, (100, 4950))
        # Independent integer coordinates and tie rule, inside the teacher.
        for ref in range(100):
            expected = np.zeros(4950, np.uint8)
            for i in range(8):
                p = base.image(ref, i)
                d = np.array([(p//10-r//10)**2+(p%10-r%10)**2 for r in range(100)])
                expected |= (d[b] < d[a]).astype(np.uint8) << i
            np.testing.assert_array_equal(expected, packed[ref])
            for j in (0, 4949, 1277):
                q = int(a[j]), int(b[j])
                self.assertEqual(votes(ref, q), int(expected[j]))
                self.assertEqual(votes(ref, q[::-1]), int(expected[j]) ^ 255)

    def test_legal_certificate_or_impossibility(self):
        rng = random.Random(3016001)
        board = base.prefix(rng)
        candidate = tuple(base.menu(board, rng, 2))
        a, b, packed = table()
        legal = np.array([board.is_legal(i) for i in range(100)])
        for ref in range(100):
            best = rng.randrange(8)
            mask = rng.randrange(256) | 7 | 1 << best
            q = isolate(board, ref, candidate, mask, best)
            options = np.isin(packed[ref] & mask, (1 << best, mask ^ (1 << best)))
            self.assertEqual(q is not None, bool(np.any(options & legal[a] & legal[b])))
            if q is not None:
                self.assertIn(votes(ref, q) & mask, (1 << best, mask ^ (1 << best)))
                self.assertTrue(all(board.is_legal(p) for p in q))

    def test_unasked_point_never_learns(self):
        rows, _ = trial.schedule(309007)
        t = rows[0][0]
        s = Examiner()
        s.begin(t.u, t.v, trial.prior.cues()[t.text])
        rng = random.Random(33)
        board = base.prefix(rng)
        s.open()
        for p in board.move_history:
            s.push(p)
        s.request(board, tuple(base.menu(board, rng, 2)), rng, base.menu)
        s.settle(None)
        self.assertEqual(s.mask, FULL)
        self.assertEqual(s.paid, 0)
        self.assertFalse(s.receipts)

    def test_archived_world_untouched(self):
        rows, _ = trial.schedule(309000)
        worlds = {p: i//91 for i, (t, _, _) in enumerate(rows) for p in (t.u, t.v)}
        s = Examiner('reset', worlds)
        old = rows[0][0]
        key = trial.prior.cues()[old.text]
        s.begin(old.u, old.v, key)
        for j in range(2):
            game(s, old, random.Random(53+j), [], [])
        s.finish()
        self.assertEqual(s.mask, 1 << old.code)
        u = rows[91][0].u
        s.activate(u)
        other = s.memory
        self.assertEqual(len(s.words), 0)
        self.assertEqual(s.infer(old.u, old.v, key), old.code)
        self.assertIs(other, s.memory)
        self.assertEqual(len(s.words), 0)


if __name__ == '__main__':
    unittest.main()
