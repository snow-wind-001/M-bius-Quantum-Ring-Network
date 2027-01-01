"""E35A. Independent streams for evidence retained under a fully expired prior."""
from __future__ import annotations

import numpy as np

from experiments import pier_trial as core
from mqr.studies.pier_student import Pier, Policy
from mqr.studies.prism_model import Direction
from mqr.studies.quay_student import Belief

SEEDS = tuple(range(35101,35149))
EXAM = 350021
ARMS = ('floor','spread','aim','cold','fresh','strict','challenge','public','shift')
FILE = core.q.OUT/'pier_confirm.npz'


class Ablation(Pier):
    """Keep language fixed. Mask learned axes or read the wrong address from the same table."""
    def __init__(self, channels, addresses: dict, kind: str):
        if kind not in ('public','shift'):
            raise ValueError('Unknown address control')
        super().__init__(channels,addresses,'floor')
        self.kind = kind

    def listen(self, key: tuple) -> bool:
        same = key==self.key
        fresh = super().listen(key)
        if same or not fresh:
            return fresh
        anchors = []
        for j,k in enumerate(key):
            ix = int(self.channels[k])
            index = ix if self.kind=='public' else (ix+1)%6
            direction = self.axes.get((j,index),Direction())
            v,alpha = direction.estimate(ix)
            anchors.append((np.eye(6)[ix] if self.kind=='public' else v,alpha))
        b = Belief(anchors,'packed')
        b.pi[:] = self.belief.pi
        self.belief = b
        return True


def build(arm: str, channels) -> Pier:
    if arm in ('public','shift'):
        return Ablation(channels,{},arm)
    settings = {'fresh':Policy(floor=1.,cold=True),'strict':Policy(floor=1.),'spread':Policy()}
    return Pier(channels,{},arm,config=settings.get(arm))


def one(seed: int) -> dict:
    out = {}
    lessons = core.b.tasks(seed,'mixed')
    out['block'] = np.array([row[4] for row in lessons if not row[2]],'i1')
    for arm in ARMS:
        result = core.play(seed,lessons,build(arm,core.q.a.FEATURE[0]))
        out.update({arm+'_'+k:v for k,v in result.items()})
    return out


def lock() -> dict:
    return core.lock('analysis/pier_plan.md','experiments/pier_confirm.py')


if __name__=='__main__':
    core.run(FILE,lock(),SEEDS,EXAM,one,4)
