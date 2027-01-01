"""Post hoc student resampling without fixing the six observed curriculum frequencies."""
from __future__ import annotations

import json

import numpy as np

from experiments import loom_engine as sim
from experiments import loom_engine_score as score
from experiments.arc_engine_score import interval
from experiments.dune_engine import DATA, ROOT, digest, require
from experiments.reef_engine_dev import save

OUT = DATA/'loom_engine_robust.json'


def main() -> None:
    raw = json.loads(sim.OUT.read_text())
    primary = json.loads(score.OUT.read_text())
    require(primary['raw']==digest(sim.OUT),'wrong cohort')
    exams = [score.Exam([raw['tests'][str(j)][d] for j in range(sim.N)]) for d in range(3)]
    orders = np.array(primary['orders'])
    _,boards = score.draw(orders)
    rng = np.random.default_rng(328912)
    users = np.ones((score.B+1,12))
    users[1:] = rng.multinomial(12,np.full(12,1./12),score.B)
    users /= 12.
    total = {arm:np.zeros(score.B+1) for arm in sim.ARMS}
    for i,seed in enumerate(sim.SEEDS):
        paths = score.prepare(raw['streams'][str(seed)],set())
        for arm in total:
            student = score.replay(seed,arm,paths)
            for t in (1,2):
                exam = exams[orders[i,t]]
                hits,_ = exam.counts(student['w'][t,-1:])
                rate = (boards @ hits[0])/(boards @ exam.n)
                total[arm] += .5*rate*users[:,i]
    for arm,v in total.items():
        require(abs(v[0]-primary['estimates'][arm]['end'][0])<1.e-12,'mean')
    result = dict(raw=digest(sim.OUT),code=digest(ROOT/'analysis/loom_engine_robust.py'),
                  score=digest(score.OUT),mean={k:interval(v) for k,v in total.items()},
                  contrast={k:interval(total['active']-v) for k,v in total.items() if k!='active'})
    save(OUT,result)
    print(result['contrast'])


if __name__ == '__main__':
    main()
