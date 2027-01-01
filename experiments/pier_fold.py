"""E35B. Check signed half-space updates only after finishing each independent stream."""
from __future__ import annotations

import numpy as np

from experiments import pier_trial as core
from mqr.studies.pier_student import Pier
from mqr.studies.pier_fold import Fold

FILE = core.q.OUT/'pier_fold.npz'
SEEDS = tuple(range(35201,35233))
ARMS = ('fold','aim','project','center','cold','cold_fold')
EXAM = 350022


def score_log(student: Fold, data: dict, lessons: list) -> np.ndarray:
    """Calculate geometry only after the student has finished every course."""
    count = 0
    stats = np.full((36,32,8),np.nan)
    for j,y in enumerate([target for _,target,old,*_ in lessons if not old]):
        for step in range(int(data['rows'][j,0])):
            *info,start,end = student.log[count]
            delta = end-start
            gain = float(2*y@delta-info[3])
            cosine = float(y@(core.q.unit(end)-core.q.unit(start)))
            if gain < -1.e-10:
                raise ArithmeticError('Noiseless distance increased')
            stats[j,step] = [*info,gain,cosine]
            count += 1
    assert count==len(student.log)==student.paid
    return stats


def one(seed: int) -> dict:
    lessons = core.b.tasks(seed,'mixed')
    out = dict(block=np.array([r[4] for r in lessons if not r[2]],'i1'))
    for name in ARMS:
        cls = Pier if name in ('cold','aim') else Fold
        student = cls(core.q.a.FEATURE[0],{},name)
        data = core.play(seed,lessons,student)
        if isinstance(student,Fold):
            data['geometry'] = score_log(student,data,lessons)
        out.update({name+'_'+k:v for k,v in data.items()})
    return out


def lock() -> dict:
    return core.lock('analysis/pier_fold_plan.md','experiments/pier_fold.py','mqr/studies/pier_fold.py')


if __name__=='__main__':
    core.run(FILE,lock(),SEEDS,EXAM,one,3)
