"""Engine B wall-clock measurements on already observed actual actions and purchases."""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from analysis.cove_engine_latency import profile
from analysis.pier_engine_check import AT, BASE, digest
from experiments import cove_engine_query as sim
from mqr.studies.cove_engine import Student
from mqr.studies.harbor_engine import proposal
from mqr.studies.pier_engine import inputs
from mqr.studies.reef_engine import Delay, GoBoard


def main() -> None:
    out = BASE / 'cove_engine_query_latency.json'
    if out.exists():
        raise FileExistsError(out)
    raw = json.loads(sim.OUT.read_text())
    timings = {k: dict(infer=[], decide=[], learn=[], total=[]) for k in sim.LIVE}
    for i, seed in enumerate(sim.SEEDS):
        session = raw['streams'][str(seed)]['paths']
        source = Student()
        for g in session['common']:
            b, d = GoBoard(10), Delay(8)
            for j, action in enumerate(g['history'][:49]):
                if j in AT:
                    e = g['events'][AT.index(j)]
                    if e['buy']:
                        source.learn(inputs(b, d, e['choices'])[g['task'] - 1], e['ranks'])
                b.play(action)
                d.push(action)
        offset = i % len(sim.LIVE)
        for name in (*sim.LIVE[offset:], *sim.LIVE[:offset]):
            row = timings[name]
            start = perf_counter_ns()
            model, query = sim.make(source, seed, name)
            total = perf_counter_ns() - start
            for g in session[name]:
                b, d = GoBoard(10), Delay(8)
                for j, action in enumerate(g['history'][:49]):
                    if j in AT:
                        e = g['events'][AT.index(j)]
                        points = e['choices']
                        t0 = perf_counter_ns()
                        obs = inputs(b, d, points)
                        x, w = sim.old.inference(model, obs, g['task'], g['j'] == 21)
                        pick, margin = proposal(x, w, points)
                        elapsed = perf_counter_ns() - t0
                        row['infer'].append(elapsed)
                        total += elapsed
                        assert pick == e['pick'] and margin == e['margin']
                        if e['gain'] is not None:
                            t0 = perf_counter_ns()
                            gain = query.score(x)
                            elapsed = perf_counter_ns() - t0
                            row['decide'].append(elapsed)
                            total += elapsed
                            assert gain == e['gain'] and (gain >= raw['price']) == e['buy']
                        if e['buy']:
                            t0 = perf_counter_ns()
                            step = model.learn(x, e['ranks'])
                            if query is not None:
                                query.refresh()
                            elapsed = perf_counter_ns() - t0
                            row['learn'].append(elapsed)
                            total += elapsed
                            assert step == e['step']
                    b.play(action)
                    d.push(action)
            row['total'].append(total)
    summaries = {name: {k: dict(n=len(v), ms=profile(v), mean_ms=float(np.mean(v)) / 1.e6)
                        for k, v in branch.items() if v} for name, branch in timings.items()}
    result = dict(code=digest(Path(__file__)), raw=digest(sim.OUT), quantiles=[.50, .95],
                  profiles=summaries)
    with out.open('x') as f:
        f.write(json.dumps(result, separators=(',', ':'), allow_nan=False) + '\n')
    print(result)


if __name__ == '__main__':
    main()
