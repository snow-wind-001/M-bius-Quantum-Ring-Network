"""Evaluate already learned policies without LM access, with all failures counted."""

from __future__ import annotations

from hashlib import sha256
import json

import numpy as np
import torch

from mqr.studies.dune_loop import OUT as RAW, PLAN, digest, exams, SEEDS, run
from experiments.dune_loop_train import stats

OUT = RAW.with_name('dune_loop_score.json')


def interval(v: np.ndarray) -> list:
    index = np.random.default_rng(28101).integers(len(v), size=(10000, len(v)))
    return [float(v.mean()), *np.quantile(v[index].mean(1), [0.025, 0.975]).tolist()]


def evaluate() -> dict:
    raw = json.loads(RAW.read_bytes())
    assert raw['plan'] == sha256(PLAN.read_bytes()).hexdigest() and raw['corpus'] == digest()
    suite = exams()
    values = {}
    for kind, students in raw['arms'].items():
        for entry in students:
            g = torch.tensor(entry['probabilities'], dtype=torch.double)
            ms = stats(g, suite)
            ms.update(old64=entry['old_ok'] / 64, online=np.mean(entry['online']))
            values.setdefault(kind, []).append(ms)
            if kind == 'live':
                assert stats(g, suite, ring=False) == stats(g, suite)
                for other, bank in entry['controls'].items():
                    values.setdefault(other, []).append(
                        stats(torch.tensor(bank, dtype=torch.double), suite)
                    )
                for label, measure in (
                    ('prior', stats(torch.tensor(entry['prior'], dtype=torch.double), suite)),
                    ('reset', stats(g, suite, reset=True)),
                    ('soft', stats(g, suite, hard=False)),
                ):
                    values.setdefault(label, []).append(measure)
    summary = {
        k: {m: interval(np.array([s[m] for s in rows])) for m in rows[0]} for k, rows in values.items()
    }
    paired = {
        k: {
            m: interval(np.array([a[m] - b[m] for a, b in zip(values['live'], rows, strict=True)]))
            for m in rows[0]
        }
        for k, rows in values.items()
        if k != 'live'
    }
    return dict(source=sha256(RAW.read_bytes()).hexdigest(), rows=values, summary=summary, delta=paired)


if __name__ == '__main__':
    torch.set_num_threads(1)
    result = evaluate()
    OUT.write_text(json.dumps(result, allow_nan=False) + '\n')
    for k, v in result['summary'].items():
        print(
            k,
            *(
                round(v[m][0] * 100, 2)
                for m in (
                    'natural',
                    'fresh2',
                    'fresh8',
                    'fresh32',
                    'mixed32',
                    'second32',
                    'old32',
                    'quartets',
                )
            ),
        )
