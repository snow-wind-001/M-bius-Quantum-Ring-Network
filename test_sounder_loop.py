"""Offline E26 tests. No model download, new interaction or network access."""

from __future__ import annotations

from hashlib import sha256
import json
import unittest

import torch

from experiments.sounder_loop_adapt import OUT as FIT, SEEDS, bank, features, interventions, keys, ridge
from experiments.sounder_loop_decay import OUT as DECAY, eliminate_middle
from experiments.sounder_loop_raw import OUT as RAW
from experiments.sounder_loop_teaching import OUT as TEACH, general, reschedule
from experiments.sounder_loop_trace import OUT as TRACE
from experiments.sounder_loop_train import OUT as TRAIN
from mqr.studies.sounder_loop import (
    NATURAL,
    GROUPS,
    Evidence,
    gates,
    initial,
    predict,
    simulator,
    step,
    summary,
)
from mqr.studies.sounder_loop_fresh import CACHE, WORDS, FRESH
from mqr.studies.sounder_loop_text import MESSAGES, OUT, texts


class TestSounder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x = keys()
        cls.exam = simulator(False, WORDS, SEEDS, 26407)
        cls.first = interventions()
        cls.fit = json.loads(FIT.read_bytes())

    def test_disjoint_utterances(self):
        self.assertFalse(set(texts()) & {s for row in FRESH for s in row})
        for words in (MESSAGES, WORDS):
            a = simulator(True, words)
            b = simulator(False, words)

            def used(t):
                ix = torch.arange(8) < t.length[..., None]
                return set(t.message[ix].tolist())

            self.assertEqual(len(used(a)), 32)
            self.assertFalse(used(a) & used(b))

    def test_quartets(self):
        sl = slice(4 * NATURAL, None)
        q = self.exam
        a = q.start[:, sl].reshape(-1, 4)
        self.assertTrue((a == a[:, :1]).all())
        t = q.target[:, sl].reshape(-1, 4)
        self.assertEqual(len(t), 3 * GROUPS)
        self.assertTrue((t[:, 0] != t[:, 1]).all())
        self.assertTrue((t[:, 2] != t[:, 3]).all())
        self.assertTrue((t[:, :2] != t[:, 2:]).all())
        p = q.proposal[:, sl].reshape(-1, 4, 8)
        self.assertTrue((p == p[:, :1]).all())
        short = eliminate_middle(q)
        self.assertTrue((short.length[:, sl] == 2).all())
        torch.testing.assert_close(short.target, q.target)

    def test_ring_and_direct_probability(self):
        data = Evidence.load()
        w = initial(1).requires_grad_()
        x = gates(data, w, 'live')
        q = self.exam.subset(slice(0, 64))
        y = predict(x, q, record=True)
        z = predict(x, q, record=True, ring=False)
        torch.testing.assert_close(y, z, rtol=0, atol=1e-12)
        torch.testing.assert_close(y.sum(-1), torch.ones_like(y[..., 0]), rtol=0, atol=1e-12)
        self.assertTrue((y >= -1.0e-12).all())
        y[:, :, -1, 0].sum().backward()
        self.assertTrue((w.grad[:, 4:68].abs() > 0).any())
        self.assertTrue((w.grad[:, 68:132].abs() > 0).any())
        self.assertTrue((w.grad[:, 132:].abs() > 0).any())
        # Commitment cannot depend on the yet-unseen label.
        q.target.fill_(2)
        torch.testing.assert_close(predict(x, q), y[:, :, -1], rtol=0, atol=1e-12)

    def test_cut_is_structurally_limited(self):
        # Any state-independent gate is unable to pass all four interventions.
        g = torch.rand(
            (3, 64, 3, 1), generator=torch.Generator().manual_seed(16), dtype=torch.double
        ).expand(-1, -1, -1, 3)
        pred = predict(g, self.exam)
        self.assertEqual(summary(pred, self.exam)['quartet'].sum().item(), 0.0)
        p = torch.tensor([[[0.1, 0.4, 0.5]]])
        proposal = torch.tensor([[1]])
        torch.testing.assert_close(step(p, torch.zeros_like(p), proposal), p)
        torch.testing.assert_close(
            step(p, torch.ones_like(p), proposal), torch.tensor([[[0.0, 1.0, 0.0]]])
        )

    def test_paired_solver_and_assignment(self):
        for kind in ('live', 'static', 'end', 'cut'):
            x = features(self.x, kind)
            first = self.first.subset(slice(0, 16))
            torch.testing.assert_close(ridge(x, first), general(x, first), rtol=0, atol=1e-11)
        rng = reschedule(self.first)
        torch.testing.assert_close(self.first.message, rng.message)
        self.assertTrue((rng.proposal[:, :, 0] != rng.start).all())
        self.assertTrue((rng.start[:, ::2] == rng.start[:, 1::2]).any())

    def test_generated_record_digests(self):
        main = json.loads(TRAIN.read_bytes())
        self.assertEqual(main['sources'][OUT.name], sha256(OUT.read_bytes()).hexdigest())
        self.assertEqual(main['runs']['ordinary']['max_delta'], 0.0)
        self.assertEqual(self.fit['source'], sha256(CACHE.read_bytes()).hexdigest())
        for path in (TEACH, TRACE, DECAY, RAW):
            self.assertEqual(
                json.loads(path.read_bytes())['source'], sha256(FIT.read_bytes()).hexdigest()
            )
        self.assertEqual(self.fit['seeds'], list(SEEDS))

    def test_exact_reconstruction_and_gpu_audit(self):
        fit = self.fit['runs']['live']
        w = torch.tensor(fit['sample_weights'], dtype=torch.double)[None]
        g = bank(features(self.x, 'live'), w)
        pred = predict(g, self.exam, record=True)
        for k, v in summary(pred[:, :, -1], self.exam).items():
            self.assertAlmostEqual(v.item(), fit['final']['students'][k][0], places=12)
        audit = json.loads(TRACE.read_bytes())
        self.assertEqual(sum(len(r['turns']) for r in audit['records']), 23)
        self.assertLess(audit['peak_error'], 0.002)
        for run in audit['records']:
            self.assertEqual(run['choice'], run['reference'])
            for j, turn in enumerate(run['turns']):
                torch.testing.assert_close(
                    pred[0, run['item'], j + 1],
                    torch.tensor(turn['after'], dtype=torch.double),
                    atol=0.002,
                    rtol=0,
                )


if __name__ == '__main__':
    unittest.main()
