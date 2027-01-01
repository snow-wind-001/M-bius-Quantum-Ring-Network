"""Single-thread E36 timing with observations at every decision and actual paid updates."""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from analysis.pier_engine_check import AT, BASE, digest
from experiments import cove_engine as sim
from mqr.studies.cove_engine import LIVE, Student
from mqr.studies.harbor_engine import proposal
from mqr.studies.pier_engine import inputs
from mqr.studies.reef_engine import Delay, GoBoard


def profile(values: list) -> list:
    return np.quantile(np.asarray(values) / 1.e6, [.5, .95]).tolist()


def main() -> None:
    out = BASE / 'cove_engine_latency.json'
    if out.exists():
        raise FileExistsError(out)
    raw = json.loads(sim.OUT.read_text())
    timings = {k: dict(switch=[], infer=[], learn=[]) for k in ('common', *LIVE)}
    for i, seed in enumerate(sim.SEEDS):
        session = raw['streams'][str(seed)]['paths']
        source = Student()
        for name in ('common', *LIVE[i % len(LIVE):], *LIVE[:i % len(LIVE)]):
            row = timings[name]
            if name == 'common':
                model = source
            else:
                start = perf_counter_ns()
                model = source.branch(name, seed)
                row['switch'].append(perf_counter_ns() - start)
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
                        t1 = perf_counter_ns()
                        row['infer'].append(t1 - t0)
                        assert pick == e['pick'] and margin == e['margin']
                        if e['buy']:
                            t2 = perf_counter_ns()
                            step = model.learn(x, e['ranks'])
                            row['learn'].append(perf_counter_ns() - t2)
                            assert step == e['step']
                    b.play(action)
                    d.push(action)
    summaries = {name: {k: dict(n=len(v), ms=profile(v)) for k, v in branch.items() if v}
                 for name, branch in timings.items()}
    result = dict(code=digest(Path(__file__)), raw=digest(sim.OUT), quantiles=[.50, .95],
                  profiles=summaries)
    with out.open('x') as f:
        f.write(json.dumps(result, separators=(',', ':'), allow_nan=False) + '\n')
    print(result)


if __name__ == '__main__':
    main()
