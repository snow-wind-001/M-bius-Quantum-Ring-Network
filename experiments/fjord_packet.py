"""Interrupted online students under a smaller working set. Development and new seeds."""
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from analysis.sail_summary import paired
from experiments.fjord_matched import OUT as SMALL, measures
from experiments.fjord_interrupt import OUT as LARGE, ROOT, DATA, SEEDS, digest, sequence, setup
from mqr.studies.fjord_packet import Compact, Learner

PLAN = ROOT/'analysis/fjord_packet_plan.md'
OUT = DATA/'fjord_packet.json'
FRESH = range(22501,22533)


def run(seed: int) -> tuple:
    args = setup(seed)
    arms = dict(compact=lambda:Compact(budget=8192))
    if seed in SEEDS:
        arms['ordered'] = lambda:Compact(budget=8192,priority=False)
    else:
        arms.update(small=lambda:Learner(budget=8192),large=Learner)
    group = {arm:sequence(seed,arm,*args,factory=agent) for arm,agent in arms.items()}
    print(seed,flush=True)
    return seed,group


def compare(trials: list) -> dict:
    data = {}
    for arm in trials[0]:
        group = [measures(g[arm]) for g in trials]
        data[arm] = {k:np.array([r[k] for r in group]) for k in group[0]}
    means = {a:{k:v.mean() for k,v in d.items()} for a,d in data.items()}
    delta = {a:{k:paired(data['compact'][k]-v) for k,v in d.items()}
             for a,d in data.items() if a!='compact'}
    return dict(mean=means,delta=delta)


def main() -> None:
    with ProcessPoolExecutor(max_workers=5) as pool:
        rows = dict(pool.map(run,[*SEEDS,*FRESH]))
    small,large = [json.loads(p.read_text())['rows'] for p in (SMALL,LARGE)]
    dev = [rows[i] | dict(small=small[str(i)]['small'],large=large[str(i)]['joint']) for i in SEEDS]
    data = dict(plan=digest(PLAN),small=digest(SMALL),large=digest(LARGE),
                dev=compare(dev),fresh=compare([rows[i] for i in FRESH]),rows=rows)
    OUT.write_text(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    main()
