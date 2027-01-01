"""Single-thread post-hoc timing of active paid turns, excluding Go simulation and GTP."""
from __future__ import annotations

import json
from time import perf_counter_ns
from pathlib import Path

import numpy as np

from analysis.harbor_engine_check import AT, BASE, digest
from mqr.studies.harbor_engine import Field, features, operator, proposal, select
from mqr.studies.tidal_engine import GoBoard, Delay


def main() -> None:
    path = BASE/'harbor_engine_games.json'
    saved = json.loads(path.read_text())
    timings = []
    for seed in sorted(saved['streams']):
        student = saved['streams'][seed]
        source,_,target = student['order']
        m = Field()
        for name in ('common','active'):
            if name=='active':
                snapshot = m.w.copy()
                m.transition('active')
            for g in student['paths'][name]:
                t = g['task']
                if t==0 or g['review']:
                    continue
                board,memory = GoBoard(10),Delay(8)
                for j,a in enumerate(g['history'][:49]):
                    if j in AT:
                        e = g['events'][AT.index(j)]
                        if e['buy']:
                            pool = e['pool']
                            t0 = perf_counter_ns()
                            x = features(board,memory)
                            z = operator(x,t)[pool]
                            pick,margin = proposal(z,m.w,pool)
                            t1 = perf_counter_ns()
                            ix = (select(operator(x,source)[pool]@snapshot,z@m.w)
                                  if t==target else list(range(16)))
                            t2 = perf_counter_ns()
                            step = m.learn(z[ix],e['ranks'])
                            t3 = perf_counter_ns()
                            assert (pick,margin,ix,step)==(e['pick'],e['margin'],e['ix'],e['step'])
                            if t==target:
                                timings.append([t1-t0,t2-t1,t3-t2])
                    board.play(a)
                    memory.push(a)
    assert len(timings)==144
    report = dict(raw=digest(path),script=digest(Path(__file__)),
                  units='microseconds',n=len(timings),columns=['features_and_action','select','learn'],
                  quantiles=[.5,.95],latency=np.quantile(np.array(timings)/1000.,[.5,.95],axis=0).tolist())
    print(report)
    with (BASE/'harbor_engine_latency.json').open('x') as f:
        json.dump(report,f)
        f.write('\n')


if __name__=='__main__':
    main()
