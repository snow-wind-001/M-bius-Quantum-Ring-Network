"""Causal challenge selection tests without checkpoints or models."""
import unittest

import numpy as np

from experiments.harbor_cover import course
from mqr.studies.harbor_cover import counts, fill, Coverage
from mqr.studies.harbor_checkpoint import dump, load
from mqr.studies.harbor_rule import TRI, FIRST, SECOND
from test_harbor_checkpoint import offer, student, KEY, ROOT, settle


class CoverTests(unittest.TestCase):
    def test_cover_objective_and_tie_order(self) -> None:
        rng = np.random.default_rng(15323)
        for _ in range(30):
            bits = rng.choice([-1,1],(32,5,4))
            missing = rng.random(4)>.5
            ids = np.sort(rng.choice(32,2,replace=False))
            code = int(rng.integers(1,len(TRI)*7))
            k = counts(bits,code)
            absent = set(np.flatnonzero(missing))
            pair = fill(bits,-code,missing,ids)
            def score(p):
                return len(absent & set(k[list(p)])),len(set(p) & set(ids))
            best = max(zip(FIRST,SECOND),key=score)
            np.testing.assert_array_equal(pair,best)

    def test_own_paid_rows_only(self) -> None:
        source = student().parent
        a, b = [Coverage(source,'cover') for _ in range(2)]
        for j in range(12):
            args = offer(a,j)
            text,q,bits,draw,action,ids,correct = args
            scores,req = b.offer(bits,text,q,draw)
            np.testing.assert_array_equal(req,ids)
            np.testing.assert_array_equal(action,np.where(scores>=0,1,-1))
            bits.fill(0)
            self.assertEqual(a.feedback(correct), b.feedback(correct))
            if j<7:
                self.assertEqual(a.trial.n,len(np.vstack(a.purchases)))
                if a.trial.stop:
                    self.assertEqual(len(set(counts(np.vstack(a.purchases),a.trial.code))),4)
            else:
                self.assertFalse(a.purchases)
        self.assertEqual(a.ledger[KEY],b.ledger[KEY])

    def test_counterbalanced_stream(self) -> None:
        for seed in range(17301,17333):
            ids,rules,sw = course(seed)
            self.assertEqual(len(set(ids)),64)
            self.assertEqual(sorted(map(len,sw.values())),[3,4])
            self.assertEqual([j for j in range(1,64) if rules[j][3]!=rules[j-1][3]],sw['law'])
            self.assertEqual(set(sw['law']) & set(sw['place']),set())

    def test_enable_after_completed_topic_and_recover_each_window(self) -> None:
        original = student()
        rows = [settle(original,j) for j in range(12)]
        migrated = Coverage.extend(original)
        replay, _ = load(dump(migrated,ROOT,rows),original.parent,ROOT)
        self.assertEqual(replay.start,1)
        self.assertEqual(replay.ledger,original.ledger)
        np.testing.assert_array_equal(replay.w,original.w)
        s, rows = Coverage.extend(student()), []
        for j in range(12):
            rows.append(settle(s,j))
            replay, _ = load(dump(s,ROOT,rows),s.parent,ROOT)
            self.assertEqual(replay.start,0)
            self.assertEqual(replay.blocked,s.blocked)
            self.assertEqual(replay.interventions,s.interventions)
            np.testing.assert_array_equal(replay.missing,s.missing)
            np.testing.assert_array_equal(replay.purchases,s.purchases)
        other = student()
        settle(other,0)
        with self.assertRaises(ValueError):
            Coverage.extend(other)


if __name__ == '__main__':
    unittest.main()
