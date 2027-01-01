"""Post hoc domain check on independent streams and lossless anchor compaction."""
from __future__ import annotations

import json
from time import perf_counter

import numpy as np

from experiments import reef_engine as sim, reef_engine_score as scores
from experiments.reef_engine_dev import training
from mqr.studies.reef_engine import require
from mqr.studies.reef_engine_compact import Compact
from mqr.studies.reef_engine_online import Online, one, seed_state

PLAN = sim.ROOT / 'analysis/reef_engine_probe_plan.md'
OUT = sim.DATA / 'reef_engine_probe.json'
PROFILES = ('shared', 'frozen', 'matched', 'shape', 'fixed', 'free')


def profiles(row: dict, state: tuple) -> tuple:
    prior = row['source']
    compact = Compact(state, prior)
    dense = Online('shared', state, prior)
    others = {name: Online(name, state, prior) for name in ('matched', 'free')}
    dense_time = compact_time = 0.
    points, profiles = [], {}
    n = 0
    for g in row['games']['common'] + row['games']['shared']:
        for turn, event in zip(sim.AT, g['events'], strict=True):
            history = g['history'][:turn]
            pair, code = event['pair'], event['code']
            obs, _, old = scores.observe(history, pair)
            outcome = event['ok'] if event['buy'] else None
            if n == 48:
                profiles['frozen'] = dense.w.copy()
                profiles['shape'] = Online('shape', state, prior).w.copy()
            start = perf_counter()
            verdict = dense.offer(obs, code, n >= 96)
            step = dense.settle(outcome)
            dense_time += perf_counter() - start
            start = perf_counter()
            mini = compact.observe(history, pair, obs, code, n >= 96)
            small = compact.settle(outcome)
            compact_time += perf_counter() - start
            require(verdict == mini == (event['move'], event['buy'], event['score']), 'decision')
            require(step == small == event['step'] and np.array_equal(dense.w, compact.w)
                    and np.array_equal(dense.p, compact.p), 'update')
            require(np.array_equal(dense.targets, compact.targets), 'targets')
            for model in others.values():
                a, buy, _ = model.offer(obs, code, n >= 96, event['buy'])
                require(buy == event['buy'], 'matched')
                model.settle(None if not buy else
                             (outcome if a == event['move'] else -outcome))
            if n == 71:
                profiles['shared'] = dense.w.copy()
                for k, model in others.items():
                    profiles[k] = model.w.copy()
            if 48 <= n < 96:
                canonical = event['ok'] * (2 * event['move'] - 1) * (1 - 2 * (code % 2))
                points.append((obs, old, canonical, turn))
            n += 1
    require(n == 104 and len(points) == 48 and dense.checks == compact.checks, 'coverage')
    return profiles, points, dict(dense_peak=dense.peak, compact_peak=compact.persisted,
                                  dense_end=dense.size(), compact_end=compact.size(),
                                  dense_time=dense_time, compact_time=compact_time,
                                  steps=n, queries=compact.buys)


def rates(rows: list, target: int) -> dict:
    group = {}
    for name in PROFILES:
        scores_out = []
        for i, (p, _, _) in enumerate(rows):
            paired = []
            for j, (_, items, _) in enumerate(rows):
                if j == i:
                    continue
                hits = []
                for obs, base, y, t in items:
                    v = base if name == 'fixed' else one(p[name], obs, target)[0]
                    if v == 0:
                        v = obs.fallback
                    hits.append((t, int(np.sign(v)) * y))
                paired.append(hits)
            scores_out.append(paired)
        a = np.array(scores_out)
        values = a[:, :, :, 1]
        strict = (values == 1).sum(2) / (values != 0).sum(2)
        group[name] = dict(mean=float(strict.mean()), half=float(.5 + .5 * values.mean()),
                           by_student=strict.mean(1).tolist(),
                           depth=[float((values[:, :, i::8] == 1).sum() /
                                        (values[:, :, i::8] != 0).sum()) for i in range(8)])
    return group


def main() -> None:
    archive = json.loads(sim.OUT.read_text())
    report = json.loads(scores.OUT.read_text())
    require(sim.digest(sim.OUT) == report['archive'], 'archive')
    states = [seed_state(g, i) for i, g in enumerate(training()[0])]
    students = [[], []]
    costs = {}
    for seed in sim.SEEDS:
        stream = archive['streams'][str(seed)]
        result = profiles(stream, states[stream['source']])
        students[1 - stream['source']].append(result)
        costs[str(seed)] = result[2]
    split = [rates(r, f) for f, r in enumerate(students)]
    mean = {k: np.mean([x[k] for x in costs.values()]).item() for k in costs[str(sim.SEEDS[0])]}
    combined = {k:float(np.mean([g[k]['mean'] for g in split])) for k in PROFILES}
    data = dict(archive=sim.digest(sim.OUT), report=sim.digest(scores.OUT), plan=sim.digest(PLAN),
                costs=costs, mean=mean, by_target=split, combined=combined)
    print(mean, combined)
    if OUT.exists():
        previous = json.loads(OUT.read_text())
        for record in (data, previous):
            for cost in [record['mean'], *record['costs'].values()]:
                cost.pop('dense_time')
                cost.pop('compact_time')
        require(data == previous, 'reproduction')
    else:
        OUT.write_text(json.dumps(data, allow_nan=False, indent=2) + '\n')


if __name__ == '__main__':
    main()

