"""Route candidate functions across repeated and changing dependency structures."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import random

import numpy as np

from analysis.sail_summary import paired
from experiments.shore_chain import (ROOT, DATA, SEEDS, KINDS, KEYS, TEXT, Check, Student, teach,
                                      digest, school, OUT as SOURCE)
from mqr.studies.shore_route import Routed

PLAN = ROOT/'analysis/shore_route_plan.md'
OUT = DATA/'shore_route.json'
FRESH = range(19501,19533)
SWITCH = ('to_chain','to_reuse')


def schedule(seed: int, kind: str) -> tuple:
    if kind in KINDS:
        return school(seed,kind)
    if kind not in SWITCH:
        raise ValueError('Bad change point')
    r = random.Random(seed+195901)
    names,table = school(seed,'reuse')
    maps = table[:4]
    for j in range(4):
        order = r.sample(range(4),4)
        pairs = list(zip(order,order[1:]+order[:1]))
        r.shuffle(pairs)
        for a,b in pairs:
            if (j<2)==(kind=='to_reuse'):
                maps.append(maps[4*j+b][maps[4*j+a]])
            else:
                maps.append(table[len(maps)])
    return names,maps


def journey(check: Check, seed: int, kind: str, rule: str) -> dict:
    p = Student() if rule=='uniform' else Routed(rule)
    words,maps = schedule(seed,kind)
    rows = [teach(p,check,seed,j,w,x) for j,(w,x) in enumerate(zip(words,maps))]
    exam = check.panel(p,words,maps)
    return dict(paid=p.paid-sum(x['paid'] for x in rows[:4]),total=p.paid,
                online=sum(t['correct'] for t in rows[4:])/2048,
                end=exam[4:].mean(),old=exam[:4].mean(),ms=sum(t['ms'] for t in rows),
                first=sum(t['paid'] for t in rows[4:12]),last=sum(t['paid'] for t in rows[12:]),
                size=sum(p.payload().values()),maps=p.payload()['maps'],trust=getattr(p,'trust',[]),
                trace=[x['trace'] for x in rows])


def work(seed: int) -> tuple:
    d = json.loads(TEXT.read_text())
    d['keys'].update(json.loads(KEYS.read_text())['keys'])
    check = Check(seed,d)
    names = KINDS if seed in SEEDS else SWITCH
    return seed,{k:{a:journey(check,seed,k,a) for a in ('uniform','sparse','dense','recent')} for k in names}


def main() -> None:
    original = json.loads(SOURCE.read_text())['rows']
    out = dict(plan=digest(PLAN),source=digest(SOURCE),rows={},summary={})
    with ProcessPoolExecutor(max_workers=4) as pool:
        for seed,row in pool.map(work,list(SEEDS)+list(FRESH)):
            if seed in SEEDS:
                for k in KINDS:
                    expected = [t['trace'] for t in original[str(seed)][k]['warm']['lessons']]
                    if expected!=row[k]['uniform']['trace']:
                        raise ValueError('Reproduction failed')
            out['rows'][seed] = row
            if seed%8==0:
                print(seed,flush=True)
    for k in KINDS+SWITCH:
        sample = [r[k] for r in out['rows'].values() if k in r]
        fields = ('total','paid','online','end','old','first','last','size','maps','ms')
        means = {a:{f:np.mean([r[a][f] for r in sample]) for f in fields} for a in sample[0]}
        delta = {a:{f:paired([r['sparse'][f]-r[a][f] for r in sample]) for f in fields}
                 for a in means if a!='sparse'}
        out['summary'][k] = dict(mean=means,sparse_minus=delta)
    OUT.write_text(json.dumps(out,separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    main()
