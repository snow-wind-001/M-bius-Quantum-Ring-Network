"""E35 single-thread timing. Compare actual per-card replay paths without charging teacher twice."""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from analysis.pier_engine_check import AT, BASE, digest
from experiments import pier_engine as sim
from mqr.studies.harbor_engine import features, operator, proposal
from mqr.studies.pier_engine import inputs
from mqr.studies.reef_engine import Delay, GoBoard


def main() -> None:
    data = json.loads(sim.OUT.read_text())
    delays = {k:[] for k in ('common','earlier','main','legacy','full')}
    for key in sorted(data['streams']):
        stream = data['streams'][key]['paths']
        source = {}
        for name in delays:
            legacy = name in ('earlier','legacy')
            pupil = sim.start(name,source.get('earlier'),source.get('common'))
            for g in stream[name]:
                if g['review']:
                    continue
                board,memory = GoBoard(10),Delay(8)
                for j,action in enumerate(g['history'][:49]):
                    if j in AT:
                        e = g['events'][AT.index(j)]
                        if e['buy']:
                            points,task = e['choices'],g['task']
                            t0 = perf_counter_ns()
                            if legacy:
                                public = operator(features(board,memory),task)[points]
                                x,w = public,pupil.w
                            else:
                                obs = inputs(board,memory,points)
                                x,w = sim.inference(pupil,obs,task,False)
                            pick,margin = proposal(x,w,points)
                            t1 = perf_counter_ns()
                            step = pupil.learn(x,e['ranks'])
                            t2 = perf_counter_ns()
                            assert pick==e['pick'] and abs(margin-e['margin'])<1.e-10
                            assert abs(step-e['step'])<1.e-9
                            delays[name].append((t1-t0,t2-t1))
                    board.play(action)
                    memory.push(action)
            if name in sim.SOURCE:
                source[name] = pupil
    quantiles = {}
    for mode,v in delays.items():
        quantiles[mode] = dict(n=len(v),ms=np.quantile(np.array(v)/1.e6,[.5,.95],axis=0).tolist())
    report = dict(script=digest(Path(__file__)),raw=digest(sim.OUT),order=['infer','learn'],
                  quantiles=[.50,.95],profiles=quantiles)
    print(report)
    with (BASE/'pier_engine_latency.json').open('x') as f:
        json.dump(report,f)
        f.write('\n')


if __name__=='__main__':
    main()
