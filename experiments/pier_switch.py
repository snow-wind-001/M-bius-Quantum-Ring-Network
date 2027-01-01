"""E35D. Compare action-only, inquiry-only and joint delegation to a cold explanation."""
from __future__ import annotations

import numpy as np

from experiments import pier_trial as core
from experiments.pier_confirm import build
from mqr.studies.pier_switch import Relay

SEEDS = tuple(range(35451,35483))
EXAM = 350024
ARMS = ('relay','spread','fresh','act','ask')
FILE = core.q.OUT/'pier_switch.npz'


def one(seed: int) -> dict:
    lessons = core.b.tasks(seed,'mixed')
    out = dict(block=np.array([r[4] for r in lessons if not r[2]],'i1'))
    for name in ARMS:
        c = core.q.a.FEATURE[0]
        s = build(name,c) if name in ('spread','fresh') else Relay(c,{},name)
        out.update({name+'_'+k:v for k,v in core.play(seed,lessons,s).items()})
    return out


def lock() -> dict:
    return core.lock('analysis/pier_switch_plan.md','experiments/pier_confirm.py',
                     'experiments/pier_switch.py','mqr/studies/pier_switch.py')


if __name__=='__main__':
    core.run(FILE,lock(),SEEDS,EXAM,one,2)
