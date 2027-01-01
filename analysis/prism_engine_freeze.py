"""Post hoc E33 contrasts against keeping the public task prior unchanged."""
import json

import numpy as np

from experiments import prism_engine as sim
from experiments import prism_engine_score as score
from experiments.arc_engine_score import interval
from experiments.dune_engine import DATA,digest,require
from experiments.loom_engine_score import draw
from experiments.reef_engine_dev import save


def main() -> None:
    raw = json.loads(sim.OUT.read_text())
    summary = json.loads(score.OUT.read_text())
    order = np.array(summary['orders'])
    users,panels = draw(order)
    exam = score.Exams(raw['tests'],panels)
    totals = {label:np.zeros((len(users),2)) for label in ('all','P','O','N')}
    for i,seed in enumerate(sim.SEEDS):
        stream = raw['streams'][str(seed)]
        path = score.prepare(seed,stream,set())
        w = score.replay(seed,'bridge',stream['order'],path)['w']
        for j in (1,2):
            t = order[i,j]
            rate = exam.rates(exam.picks(w[j]),t)
            require(np.allclose(rate[:,0],summary['trials']['bridge'][i][j]['curve']),'curve')
            paired = np.column_stack([rate[1:9].mean(0)-rate[0],rate[-1]-rate[0]])
            totals['all'] += users[:,i,None]*paired/2
            totals['PON'[t]] += users[:,i,None]*paired*1.5
    report = {k:[interval(a) for a in v.T] for k,v in totals.items()}
    save(DATA/'prism_engine_freeze.json',dict(raw=digest(sim.OUT),contrasts=report))
    print(report)


if __name__=='__main__':
    main()
