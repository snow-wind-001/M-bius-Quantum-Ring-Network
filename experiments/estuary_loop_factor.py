"""Post hoc 2-by-2 title feature and quantization control. No new labels."""

from __future__ import annotations

import json
from multiprocessing import Pool
from time import perf_counter

import numpy as np
import torch

from experiments.delta_loop import SEEDS, ROOT, digest
from experiments.estuary_loop import layouts, exam, OUT as PRIMARY, TEXT
from experiments.estuary_loop_pressure import TABLES
from experiments.jetty_stream import prepare
from mqr.studies.estuary_loop import Context

PLAN = ROOT / 'analysis/estuary_loop_factor_plan.md'
OUT = ROOT / 'analysis/results/estuary_loop_factor.json'


def features(data: dict, seed: int) -> dict:
    """All control scores agree on the two training titles."""
    cos = np.array(data['hidden']['header_cos'])
    logit = np.array(data['tables']['title']['native'])
    norm = np.clip(logit / np.where(logit >= 0, logit[0], -logit[1]), -1, 1)
    shuffled = np.sign(logit)
    shuffled[4:] = np.random.default_rng([seed, 2111]).permutation(shuffled[4:])
    result = dict(
        hidden=cos,
        hidden_sign=np.sign(cos),
        native_scaled=norm,
        native_sign=np.sign(norm),
        shuffled=shuffled,
    )
    if any(v[:2].tolist() != [1.0, -1.0] for v in result.values()):
        raise ArithmeticError('Controls changed the familiar titles')
    return result


def run(seed: int) -> dict:
    _, test, _ = prepare(seed)
    decks = layouts(seed)
    weight = np.array(
        json.loads(PRIMARY.read_text())['rows'][SEEDS.index(seed)]['train']['live']['weight']
    )
    tables = json.loads(TABLES.read_text())
    tables['primary'] = json.loads(TEXT.read_text())
    results = {}
    for panel, data in tables.items():
        c = Context(data, 'hidden')
        a = results[panel] = {}
        for key, row in features(data, seed).items():
            c.cos = row
            a[key] = {}
            for name in ('mixed', 'tied'):
                scores = exam(c, decks[name], test, weight, range(20, 32))
                a[key][name] = [scores[k] for k in ('route', 'pair', 'hit')]
    return dict(seed=seed, results=results)


def main() -> None:
    torch.set_num_threads(1)
    start = perf_counter()
    with Pool(3) as pool:
        rows = list(pool.map(run, SEEDS, chunksize=1))
    means = {}
    for panel, data in rows[0]['results'].items():
        means[panel] = {
            k: {
                name: np.mean([r['results'][panel][k][name] for r in rows], 0).tolist()
                for name in ('mixed', 'tied')
            }
            for k in data
        }
        print(panel, np.round([np.r_[x['mixed'], x['tied']] for x in means[panel].values()], 4))
    OUT.write_text(
        json.dumps(
            dict(
                rows=rows,
                means=means,
                seconds=perf_counter() - start,
                plan=digest(PLAN.read_bytes()),
                source=digest(PRIMARY.read_bytes()),
                tables=digest(TABLES.read_bytes()),
            ),
            allow_nan=False,
        )
        + '\n'
    )


if __name__ == '__main__':
    main()
