"""Compare compressed and explicit updates, including key growth and journal restart."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.reef_live import Journal, WORDS
from experiments.reef_stream import cues
from mqr.studies.reef_agent import base_scores
from mqr.studies.reef_stream import D, Explicit, Moments, Stream


class Stub:
    def reply(self, board):
        return min(board.legal_moves(include_pass=False))


class StreamTest(unittest.TestCase):
    def test_stats_match_private_updates_under_rank_deficiency(self):
        rng = np.random.default_rng(29401)
        s,r = Moments(),Explicit()
        for i in range(110):
            x = rng.normal(size=D)
            x[8:] = 0
            x /= np.linalg.norm(x)
            s.prior = r.prior = base_scores(rng.dirichlet(np.ones(4)))
            y = int(rng.integers(4))
            s.commit(s.prepare(x,y))
            r.commit(r.prepare(x,y))
            self.assertEqual(s.size(),2792)
            np.testing.assert_allclose(s.shared,r.shared,atol=1e-12,rtol=0)
            self.assertAlmostEqual(s.last,r.last,places=11)
            implicit = (np.eye(4)[r.labels]-r.base-r.keys @ s.shared)/np.sqrt(s.rho)
            np.testing.assert_allclose(implicit,r.private,atol=1e-12,rtol=0)

    def test_inconsistent_input_fails_closed(self):
        s = Moments()
        with self.assertRaises(ValueError):
            s.prepare(np.ones(D),0)
        s.prior = np.zeros(4)
        with self.assertRaises(ArithmeticError):
            s.commit(s.prepare(np.full(D,np.nan),0))
        self.assertFalse(s.counts.any() or s.shared.any())

    def test_no_gradients_on_abstention(self):
        s = Stream()
        cue = next(iter(cues().values()))
        s.begin('A','B',cue)
        s.open()
        for p in range(32):
            s.push(p)
        s.offer((12,43))
        s.settle(None)
        s.finish()
        self.assertFalse(s.words or s.memory.sums.any() or s.memory.shared.any())

    def test_deployment_log_roundtrip_and_blind(self):
        with TemporaryDirectory() as d:
            path = Path(d)/'student.dat'
            j = Journal(path,39001,Stub())

            def send(op, **kw):
                return j.handle(dict(version=j.version,op=op,**kw))

            text = ['A','B',WORDS[2][0]]
            for board in (0,1):
                if board:
                    send('next')
                for _ in range(16):
                    a = send('play',signal='teach',text=text)
                    if a['pending']:
                        send('mark',correct=True)
            r = send('accept')
            self.assertEqual(r['learned'],1)
            before = j.tutor.school.memory.shared.copy()
            for _ in range(16):
                self.assertFalse(send('play',signal='test',text=['A','B',WORDS[2][1]])['pending'])
            end = send('discard')
            self.assertEqual(end['paid'],r['paid'])
            restored = Journal(path,39001,None)
            self.assertEqual(restored.view(),end)
            np.testing.assert_array_equal(before,restored.tutor.school.memory.shared)
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                Journal(path,39001,None)


if __name__=='__main__':
    unittest.main()
