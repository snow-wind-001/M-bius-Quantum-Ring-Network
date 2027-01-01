"""Offline checks of E27 labels, intervention, LoRA rank and cut-ring evaluation."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json
import unittest

import numpy as np
import torch

from experiments.buoyant_loop_corrections import ARMS as LATER, compact, free_run, teaching_record
from experiments.buoyant_loop_lora import Delta
from experiments.buoyant_loop_diagnose import OUT as DIAG, diagnose
from experiments.buoyant_loop_slot import OUT as LOCAL, local
from experiments.buoyant_loop_native import OUT as NATIVE
from experiments.buoyant_loop_train import ARMS, SETUP, admit, describe, source
from mqr.studies.buoyant_loop import (
    OUT,
    PLAN,
    TEACHER,
    paid,
    cards,
    synthetic,
    challenges,
    signature,
    simulator,
    WORDS,
    paired_policy,
)
from mqr.studies.buoyant_loop_corrections import (
    OUT as FOLLOW,
    PLAN as EXTRA,
    curriculum,
    more,
    signature as fresh_digest,
)


class MockEngine:
    """Always generate the first answer except a bad first intermediate token."""

    answers = (65, 66, 67)

    def __init__(self):
        self.rows = []

    def token(self, text: str) -> list[int]:
        return [ord(c) for c in text]

    def final(self, rows: list, full: bool = False) -> torch.Tensor:
        if not full:
            raise AssertionError('A native-stack evaluation is required')
        result = torch.zeros(len(rows), 128)
        result[:, (65 if self.rows else 33)] = 1.0
        self.rows.extend([r.ids.copy() for r in rows])
        return result


class TestBuoyant(unittest.TestCase):
    def test_rank_and_zero_state(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(27045)
            base = torch.nn.Linear(13, 17, bias=False).requires_grad_(False)
            model = Delta(base, rank=4)
            x = torch.randn(16, 13)
            torch.testing.assert_close(model(x), base(x), rtol=0, atol=0)
            model(x).square().mean().backward()
            self.assertIsNone(base.weight.grad)
            self.assertGreater(float(model.b.grad.norm()), 0)
            with torch.no_grad():
                model.b.normal_()
            self.assertEqual(int(torch.linalg.matrix_rank(model.b @ model.a)), 4)

    def test_paid_and_unlabeled_card_separation(self):
        self.assertIn(signature(), PLAN.read_text())
        self.assertIn(fresh_digest(), EXTRA.read_text())
        paid_rows = cards(paid())
        self.assertEqual(len(paid_rows), 128)
        vocabulary = {s for row in paid_rows for _, s in row.events}
        self.assertEqual(len(vocabulary), 32)
        for group, count in ((synthetic(), 480), (curriculum(), 704)):
            self.assertEqual(int(group.length.sum()), count)
            self.assertTrue((group.target == -1).all())
            self.assertTrue({s for row in cards(group) for _, s in row.events} <= vocabulary)
            old = paired_policy(paid(), group)
            group.target.fill_(1)
            torch.testing.assert_close(old, paired_policy(paid(), group))
        for rows in (more(), challenges(False)):
            self.assertFalse(vocabulary & {s for row in rows for _, s in row.events})

    def test_no_target_or_future_in_prompt(self):
        row = more()[-1]
        self.assertEqual(row.chunks(), replace(row, label=(row.label + 1) % 3).chunks())
        model = MockEngine()
        y = torch.eye(3)[[0, 1, 2, 0, 1, 2, 0, 1]]
        altered = y.clone()
        altered[3:] = y[3:].roll(1, -1)
        a = teaching_record(model, row, y)
        b = teaching_record(model, row, altered)
        self.assertEqual(a.ids[: a.ends[3] + 1], b.ids[: b.ends[3] + 1])
        self.assertNotEqual(a.ids, b.ids)
        outcome = free_run(model, [row], True)
        self.assertEqual(outcome['calls'], 8)
        self.assertEqual(outcome['valid'], 0)
        self.assertEqual(model.rows[1][len(model.rows[0])], 33)
        self.assertEqual(model.rows[2][len(model.rows[1])], 65)

    def test_teacher_alignment(self):
        _, info = source()
        saved = json.loads(OUT.read_bytes())
        self.assertEqual(info, saved['targets'])
        self.assertEqual(saved['teacher'], sha256(TEACHER.read_bytes()).hexdigest())
        self.assertEqual(saved['plan'], sha256(PLAN.read_bytes()).hexdigest())
        self.assertEqual(saved['setup'], sha256(SETUP.read_bytes()).hexdigest())

    def test_score_replay(self):
        all_rows = dict(
            paid=cards(paid()),
            old=challenges(True),
            fresh=challenges(False),
            exam=cards(simulator(False, WORDS, (), 26407)),
        )
        for path in (OUT, NATIVE):
            saved = json.loads(path.read_bytes())
            self.assertEqual(tuple(saved['runs']), ('base',) + ARMS)
            self.assertEqual(saved['config']['parameters'], 163840)
            token = np.array(saved['config']['answers'])
            for arm, run in saved['runs'].items():
                self.assertEqual(set(run['mix']), {'ids'})
                self.assertEqual(admit(run, saved['targets']['external']['live']), run['admission'])
                for key, rows in all_rows.items():
                    labels = np.array([r.label for r in rows])
                    ids = np.array(run[key]['ids'])
                    self.assertEqual(describe(ids[:, 0] == token[labels], key), run[key]['native'])
                    self.assertEqual(describe(ids[:, 1] == labels, key), run[key]['forced'])
            if path == NATIVE:
                self.assertEqual(saved['cache_reference'], sha256(OUT.read_bytes()).hexdigest())

    def test_corrective_traces(self):
        data = json.loads(FOLLOW.read_bytes())
        self.assertEqual(data['plan'], sha256(EXTRA.read_bytes()).hexdigest())
        self.assertEqual(tuple(data['runs']), LATER)
        rows = cards(simulator(False, WORDS, (), 26407))
        indices = [256 * i + j for i in range(4) for j in range(32)]
        indices.extend(1024 + i * 512 + j for i in range(3) for j in range(64))
        cases = dict(
            paid=cards(paid()),
            old=challenges(True),
            fresh=challenges(False),
            sealed=more(),
            exam=[rows[i] for i in indices],
        )
        for name, run in data['runs'].items():
            for key, group in cases.items():
                values = run[key]
                self.assertEqual(
                    [len(pred) for pred in values['output']],
                    [len(r.events) if name.endswith('_trace') else 1 for r in group],
                )
                hits = np.array(
                    [
                        out[-1] == data['answers'][r.label]
                        for out, r in zip(values['output'], group, strict=True)
                    ]
                )
                self.assertEqual(hits.tolist(), values['hits'])
                metric = compact(hits) if key == 'exam' else describe(hits, key)
                self.assertEqual(metric, values['metrics'])

    def test_local_and_diagnostics(self):
        x = local()
        self.assertEqual(x.length.sum().item(), 288)
        self.assertTrue((x.target == -1).all())
        report = json.loads(LOCAL.read_bytes())
        self.assertEqual(len(report['losses']), 216)
        self.assertEqual(report['labels'], 288)
        self.assertEqual(diagnose(), json.loads(DIAG.read_bytes()))
        for key in ('old', 'fresh', 'sealed', 'exam'):
            hits = np.array(report[key]['hits'])
            self.assertEqual(
                compact(hits) if key == 'exam' else describe(hits, key), report[key]['metrics']
            )


if __name__ == '__main__':
    unittest.main()
