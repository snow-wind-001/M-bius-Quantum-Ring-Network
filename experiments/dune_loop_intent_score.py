"""E28B fixed thresholds, old decisions and all held-out outcomes."""

from __future__ import annotations

from hashlib import sha256
import json

import numpy as np
import torch

from experiments.dune_loop_score import interval
from experiments.dune_loop_train import stats
from mqr.studies.dune_loop import exams, teaching, run, word
from mqr.studies.dune_loop_intent import OUT as RAW, PLAN, signature

OUT = RAW.with_name('dune_loop_intent_score.json')


def metrics(g: torch.Tensor, old, items: dict) -> dict:
    s = stats(g, items)
    s['preserved'] = float((run(g, old, True).argmax(-1) == old.target).float().mean())
    s['keep'] = float((g[[word(2, 0, j) for j in range(8)]] <= 0.5).double().mean())
    return s


def evaluate() -> dict:
    raw = json.loads(RAW.read_bytes())
    assert raw['plan'] == sha256(PLAN.read_bytes()).hexdigest() and raw['signature'] == signature()
    cases = exams()
    old = teaching(28041)[0]
    results = {}
    for method, rows in raw['arms'].items():
        for item in rows:
            for key, p in dict(
                [(method, item['probabilities']), *item.get('controls', {}).items()]
            ).items():
                g = torch.tensor(p, dtype=torch.double)
                results.setdefault(key, []).append(metrics(g, old, cases))
                if key == method:
                    results.setdefault(key + '_80', []).append(metrics((g > 0.80).double(), old, cases))
                if key == 'live':
                    results.setdefault('prior', []).append(
                        metrics(torch.tensor(item['prior']), old, cases)
                    )
    summary = {
        k: {m: interval(np.array([s[m] for s in rows])) for m in rows[0]} for k, rows in results.items()
    }
    contrast = {
        k: {
            m: interval(np.array([a[m] - b[m] for a, b in zip(results['live'], rows, strict=True)]))
            for m in rows[0]
        }
        for k, rows in results.items()
        if k != 'live'
    }
    return dict(
        source=sha256(RAW.read_bytes()).hexdigest(), scores=results, summary=summary, delta=contrast
    )


if __name__ == '__main__':
    torch.set_num_threads(1)
    result = evaluate()
    OUT.write_text(json.dumps(result, allow_nan=False) + '\n')
    for name, row in result['summary'].items():
        print(
            name,
            *(
                round(row[k][0] * 100, 2)
                for k in ('natural', 'fresh2', 'fresh8', 'fresh32', 'mixed32', 'preserved', 'keep')
            ),
        )
