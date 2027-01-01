"""Second vocabulary and one metadata-only prompt change, after seeing the primary result."""

from __future__ import annotations

import gc
import json
import sys
from multiprocessing import Pool
from time import perf_counter

import numpy as np
import torch

from experiments.delta_loop import SEEDS, ROOT, digest
from experiments.estuary_loop import layouts, exam, OUT as PRIMARY
from experiments.estuary_loop_text import Codec, PLAN, OUT as TEXT
from experiments.jetty_stream import prepare
from mqr.studies.estuary_loop import Context

STRESS = ROOT / 'analysis/estuary_loop_pressure_plan.md'
TABLES = ROOT / 'analysis/results/estuary_loop_pressure_text.json'
OUT = ROOT / 'analysis/results/estuary_loop_pressure.json'


def measure() -> None:
    torch.cuda.set_per_process_memory_fraction(0.85)
    outputs = {}
    for name, plan, extra in (
        ('stress', STRESS, False),
        ('stress_extra', STRESS, True),
        ('primary_extra', PLAN, True),
    ):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        outputs[name] = Codec(plan, extra).record()
        print(name, outputs[name]['peak'], flush=True)
    TABLES.write_text(json.dumps(outputs, allow_nan=False) + '\n')


def analyze(seed: int) -> dict:
    _, test, _ = prepare(seed)
    decks = layouts(seed)
    weight = json.loads(PRIMARY.read_text())['rows'][SEEDS.index(seed)]['train']['live']['weight']
    values = json.loads(TABLES.read_text())
    values['primary'] = json.loads(TEXT.read_text())
    result = {}
    for base in ('primary', 'stress'):
        raw = values[base]
        alt = values[base + '_extra']
        for prompt in ('plain', 'title', 'query', 'both'):
            table = {k: (alt if prompt in (k, 'both') else raw)['tables'][k] for k in ('title', 'query')}
            entry = result[f'{base}_{prompt}'] = {}
            for mode in ('direct', 'live', 'fixed'):
                c = Context({**raw, 'tables': table}, mode)
                entry[mode] = {
                    name: exam(c, decks[name], test, np.array(weight), range(20, 32))
                    for name in ['old', 'mixed', 'tied']
                }
    return dict(seed=seed, conditions=result)


def semantic(table: dict) -> dict:
    """Score hard texts only after extraction. Per-prompt diagnostics are not used for routing."""
    report = {}
    for field, rows in table['tables'].items():
        n = 12 if field == 'title' else 24
        sign = np.repeat([1, -1] * 6, n // 12)
        if field == 'query':
            sign *= np.tile([1, -1], 12)
        outputs = np.vstack([rows['native'], rows['pulses']])[:, -n:]
        report[field] = [np.flatnonzero(t * sign <= 0).tolist() for t in outputs]
    return report


def main() -> None:
    torch.set_num_threads(1)
    if '--measure' in sys.argv:
        measure()
        return
    t = perf_counter()
    with Pool(3) as pool:
        rows = list(pool.map(analyze, SEEDS, chunksize=1))
    tables = json.loads(TABLES.read_text())
    tables['primary'] = json.loads(TEXT.read_text())
    diagnostics = {k: semantic(v) for k, v in tables.items()}
    means = {}
    for condition, arms in rows[0]['conditions'].items():
        means[condition] = {}
        for mode in arms:
            means[condition][mode] = {}
            for key in ('old', 'mixed', 'tied'):
                a = [
                    [r['conditions'][condition][mode][key][v] for v in ('route', 'pair', 'hit')]
                    for r in rows
                ]
                means[condition][mode][key] = np.mean(a, 0).tolist()
        print(condition, np.array([means[condition][m]['mixed'] for m in arms]).round(4))
    d = dict(
        plan=digest(STRESS.read_bytes()),
        tables=digest(TABLES.read_bytes()),
        primary=digest(PRIMARY.read_bytes()),
        means=means,
        semantic=diagnostics,
        seconds=perf_counter() - t,
        rows=rows,
    )
    OUT.write_text(json.dumps(d, allow_nan=False) + '\n')
    print(diagnostics)


if __name__ == '__main__':
    main()
