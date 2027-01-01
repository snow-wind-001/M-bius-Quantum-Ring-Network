"""Reproduce dense routing, then test every dormant skill under renewed feedback."""
from concurrent.futures import ProcessPoolExecutor
import json
import random

import numpy as np

from experiments.shore_route import (Check, DATA, FRESH, KEYS, OUT as SOURCE, ROOT,
                                     SWITCH, TEXT, Routed, digest, schedule, teach)
from mqr.studies.shore_sleep import Reversible

PLAN = ROOT/'analysis/shore_sleep_plan.md'
OUT = DATA/'shore_sleep.json'


def work(seed: int) -> tuple:
    data = json.loads(TEXT.read_text())
    data['keys'].update(json.loads(KEYS.read_text())['keys'])
    check = Check(seed,data)
    order = random.Random(seed+84).sample(range(20),20)
    result = {}
    for k in SWITCH:
        words,targets = schedule(seed,k)
        a,b = Routed('dense'),Reversible()
        runs,ms,trace = [],[0.,0.],[]
        for step,i in enumerate(list(range(20))+order):
            v = [teach(t,check,seed,step,words[i],targets[i]) for t in (a,b)]
            if v[0]['trace']!=v[1]['trace'] or not np.array_equal(a.weights,b.weights):
                raise ArithmeticError('Different trajectory')
            for j in range(2):
                ms[j] += v[j]['ms']
            trace.append(v[1]['trace'])
            if step in (19,39):
                runs.append(dict(paid=a.paid,wakes=b.wakes,sleeps=b.sleeps,trace=trace,
                                 size=[sum(t.payload().values()) for t in (a,b)],ms=ms))
                trace,ms = [],[0.,0.]
        result[k] = runs
    return seed,result


def main() -> None:
    baseline = json.loads(SOURCE.read_text())['rows']
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = dict(pool.map(work,FRESH))
    for seed,record in rows.items():
        for k,value in record.items():
            if value[0]['trace']!=baseline[str(seed)][k]['dense']['trace']:
                raise ArithmeticError('Dense archive mismatch')
    summary = {}
    for k in SWITCH:
        summary[k] = [{f:np.mean([x[k][i][f] for x in rows.values()],axis=0).tolist()
                       for f in ('paid','wakes','sleeps','size','ms')} for i in range(2)]
    OUT.write_text(json.dumps(dict(plan=digest(PLAN),source=digest(SOURCE),summary=summary,rows=rows),
                              allow_nan=False,separators=(',',':'))+'\n')
    print(summary)


if __name__=='__main__':
    main()
