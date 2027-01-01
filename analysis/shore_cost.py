"""Compute learner-paired transfer and separately time the guarded model, using no new data."""
from time import perf_counter_ns
import json

import numpy as np

from analysis.sail_summary import paired
from experiments.shore_study import (Check, DATA, DOMAINS, OUT as SOURCE, SEEDS, TEXT, Student,
                                     digest, school, teach)

OUT = DATA/'shore_cost.json'


class Timed(Student):
    """Clock the real calls, with numerical guards included, excluding Go and scoring."""
    def __init__(self):
        super().__init__()
        self.times = {'infer':[],'update':[],'no_label':[]}

    def offer(self,*args,**kwargs):
        start = perf_counter_ns()
        result = super().offer(*args,**kwargs)
        self.times['infer'].append(perf_counter_ns()-start)
        return result

    def settle(self,correct,**kwargs):
        start = perf_counter_ns()
        super().settle(correct,**kwargs)
        self.times['no_label' if correct is None else 'update'].append(perf_counter_ns()-start)


def main() -> None:
    records = json.loads(SOURCE.read_text())['students']
    inputs = json.loads(TEXT.read_text())
    stats,times,per_user = {},{},{}
    for d in DOMAINS:
        gain = []
        for obj in records.values():
            a,b = (obj['forks'][d]['compose_'+str(i)] for i in (0,4))
            if not (a['missed'] or b['missed']) and a['n80']>0:
                gain.append(1-b['n80']/a['n80'])
        stats[d] = dict(eligible=len(gain),mean=paired(gain) if gain else None)
    for seed in SEEDS:
        student = Timed()
        check = Check(seed,inputs)
        words,maps,_ = school(seed,'compose')
        old = records[str(seed)]['forks']['compose']['compose_4']
        for i,w in enumerate(words):
            if i==4:
                student.times = {k:[] for k in student.times}
                paid,updated,distance = student.paid,student.writes,student.step
            v = teach(student,check,seed,i,w,maps[i])
            if i>=4 and v['trace']!=old['course'][i-4]['trace']:
                raise AssertionError('different action trace')
        for k,v in student.times.items():
            times.setdefault(k,[]).extend(v)
        per_user[seed] = dict(bills=student.paid-paid,assignments=student.writes-updated,
                              path=student.step-distance,mean_step=(student.step-distance)/(student.writes-updated),
                              size=student.payload(),observations=512)
    summary = {k:np.mean([v[k] for v in per_user.values()]) for k in ('bills','assignments','path','mean_step')}
    clock = {k:dict(n=len(v),us=np.percentile(np.asarray(v)/1000,[50,95]).tolist()) for k,v in times.items()}
    result = dict(source=digest(SOURCE),gain=stats,summary=summary,clock=clock,details=per_user)
    OUT.write_text(json.dumps(result,allow_nan=False,indent=1)+'\n')
    print(stats,summary,clock)


if __name__=='__main__':
    main()
