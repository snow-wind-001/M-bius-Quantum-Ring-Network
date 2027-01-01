"""Offline E28 causal, numerical protection and replay checks."""

from __future__ import annotations

from hashlib import sha256
import json
import unittest

import numpy as np
import torch

from experiments.dune_loop_score import OUT as SCORE
from experiments.dune_loop_trace import OUT as TRACE
from experiments.dune_loop_train import METHODS, fit, logits, project, stats
from experiments.dune_loop_intent_score import OUT as SECOND
from mqr.studies.dune_loop import OUT, PLAN, LEXICON, TEXTS, SEEDS, exams, run, teaching, word, digest
from mqr.studies.dune_loop_intent import OUT as MORE, PLAN as NEXT, replace_test, signature


class TestDune(unittest.TestCase):
    def test_locked_streams(self):
        self.assertIn(signature(), NEXT.read_text())
        self.assertIn(digest(), PLAN.read_text())
        self.assertEqual(len(set(TEXTS) & set(replace_test())), 64)
        test = {word(2, i, j) for i in range(4) for j in range(8)}
        for seed in SEEDS:
            first, later = teaching(seed)
            seen = set(later.msg[later.offer >= 0].tolist()) | set(first.msg[:, 0].tolist())
            self.assertEqual(len(seen), 64)
            self.assertFalse(test & seen)
            self.assertEqual(later.initial.shape, (64,))
        for key, x in exams().items():
            if key.startswith(('n', 'fresh')):
                self.assertTrue(set(x.msg.flatten().tolist()) <= test)

    def test_oracle_and_ring(self):
        g = torch.zeros(96, 2, dtype=torch.double)
        for i, row in enumerate(LEXICON):
            g[[TEXTS.index(s) for s in row]] = torch.tensor(
                [(0.0, 0.0), (1.0, 1.0), (0.0, 1.0), (1.0, 0.0)][i % 4], dtype=g.dtype
            )
        for task in [*teaching(28042), *exams().values()]:
            torch.testing.assert_close(run(g, task).argmax(-1), task.target)
            soft = g * 0.8 + 0.1
            p = run(soft, task, trace=True)
            torch.testing.assert_close(p, run(soft, task, ring=False, trace=True), atol=1e-12, rtol=0)
            torch.testing.assert_close(p.sum(-1), torch.ones_like(p[..., 0]), atol=1e-12, rtol=0)

    def test_earlier_write_trains_from_later_label(self):
        q = exams()['fresh2']
        i = int(torch.where(q.target != 1)[0][0])
        task = q.subset(slice(i, i + 1))
        g = torch.full((96, 2), 0.3, dtype=torch.double, requires_grad=True)
        p = run(g, task)
        answer = task.target.item()
        p[0, answer].backward()
        self.assertGreater(g.grad[task.msg[0, 0]].norm().item(), 0)
        self.assertGreater(g.grad[task.msg[0, 1]].norm().item(), 0)
        task.target.fill_(0)
        torch.testing.assert_close(run(g, task), p)

    def test_protection_projection(self):
        gen = torch.Generator().manual_seed(3)
        x = torch.randn(2, 10, 30, dtype=torch.double, generator=gen)
        old = torch.randn(2, 10, dtype=torch.double, generator=gen)
        w = torch.randn(2, 30, dtype=torch.double, generator=gen)
        fixed, error = project(x, w, old)
        self.assertLess(error, 1e-11)
        torch.testing.assert_close(
            fixed - w, fit(x, old - (x * w[:, None]).sum(-1), 0), atol=1e-12, rtol=0
        )
        torch.testing.assert_close(logits(x, fixed), logits(x, fit(x, old, 0)), atol=1e-11, rtol=0)

    def test_paid_and_measured_scores(self):
        cases = exams()
        first = teaching(SEEDS[0])[0]
        for raw, score in ((OUT, SCORE), (MORE, SECOND)):
            model = json.loads(raw.read_bytes())
            data = json.loads(score.read_bytes())
            self.assertEqual(data['source'], sha256(raw.read_bytes()).hexdigest())
            self.assertEqual(tuple(model['arms']), METHODS)
            for method, students in model['arms'].items():
                self.assertEqual([s['seed'] for s in students], list(SEEDS))
                draws = []
                for item in students:
                    self.assertEqual(len(item['online']), 64)
                    self.assertEqual(len(item['log']), 24)
                    self.assertTrue(all(l['drift'] < 1e-5 for l in item['log'] if l['ok']))
                    if method == 'live':
                        self.assertGreater(item['displacement'][1], 0)
                    g = torch.tensor(item['probabilities'])
                    torch.testing.assert_close(run(g, first, True).argmax(-1), first.target)
                    draws.append(
                        float(
                            (run(g, cases['fresh32'], True).argmax(-1) == cases['fresh32'].target)
                            .reshape(-1, 4)
                            .all(1)
                            .double()
                            .mean()
                        )
                    )
                self.assertAlmostEqual(np.mean(draws), data['summary'][method]['fresh32'][0])
            self.assertEqual(data['summary']['no_order']['quartets'][0], 0.0)

    def test_real_rollout(self):
        replay = json.loads(TRACE.read_bytes())
        self.assertEqual(replay['source'], sha256(OUT.read_bytes()).hexdigest())
        self.assertEqual((replay['match'], replay['rows']), (160, 160))
        self.assertLess(replay['max_error'], 0.001)
        for trial in replay['episodes']:
            events = trial['events']
            for before, after in zip(events, events[1:]):
                self.assertEqual(before['choice'], after['prior'])
            for e in events:
                self.assertEqual(e['sign'], 1 if e['p'] >= e['prior'] else -1)


if __name__ == '__main__':
    unittest.main()
