"""Unannounced task changes in completed Go games, with paired novelty controls."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
import random
from time import perf_counter

import numpy as np

from analysis.sail_summary import paired
from experiments.shore_chain import DATA, KEYS, NEW, ROOT, TEXT, WORDS, Check, digest, teach
from mqr.studies.delta_agent import Learner, RULES

PLAN = ROOT/'analysis/delta_plan.md'
OUT = DATA/'delta_study.json'
SEEDS = range(20001,20033)
KINDS = ('compose','exception','permutation','unstructured')
ARMS = RULES+('cold',)


def language(seed: int) -> Check:
    text = json.loads(TEXT.read_text())
    text['keys'].update(json.loads(KEYS.read_text())['keys'])
    return Check(seed,text)


def school(seed: int) -> tuple:
    rng = random.Random(510003+seed)
    names = rng.sample(WORDS+NEW,16)
    maps = [np.array(rng.sample(range(8),8)) for _ in range(4)]
    course = [KINDS[0]]*4+[KINDS[1]]*2+[KINDS[2]]*3+[KINDS[3]]*3
    rng.shuffle(course)
    pairs = rng.sample([(i,j) for i in range(4) for j in range(4) if i!=j],6)
    for k in course:
        if k=='permutation':
            t = np.array(rng.sample(range(8),8))
        elif k=='unstructured':
            t = np.array(rng.choices(range(8),k=8))
        else:
            i,j = pairs.pop()
            t = maps[j][maps[i]]
            if k=='exception':
                h = rng.randrange(8)
                t[h] = (t[h]+rng.randint(1,7))%8
        maps.append(t)
    return names,maps,course


def prepare(seed: int, panel: Check, words: list, maps: list) -> tuple:
    student = Learner('e19')
    lessons = [teach(student,panel,seed,j,words[j],maps[j]) for j in range(4)]
    return student,lessons


def stream(parent: Learner, arm: str, seed: int, panel: Check, words: list, maps: list,
           kinds: list, budget: int | None) -> dict:
    p = Learner() if arm=='cold' else deepcopy(parent)
    if arm!='cold':
        p.rule = arm
    prior = p.paid
    old = []
    def retention():
        if prior:
            old.append(float(panel.panel(p,words[:4],maps[:4]).mean()))
    retention()
    records = []
    for j,kind in enumerate(kinds,4):
        name = words[j]
        current = []
        def audit():
            score = panel.panel(p,[name],[maps[j]]).mean()
            current.append([p.paid-before,float(score)])
            retention()
        before = p.paid
        distance,changes = p.step,p.writes
        start = perf_counter()
        p.activate(name,panel.keys[name])
        init_ms = 1000*(perf_counter()-start)
        audit()
        t = teach(p,panel,seed,j,name,maps[j],audit,budget=budget)
        if len(current)!=5 or (budget and t['paid']!=budget):
            raise ArithmeticError('Invalid observations')
        ratio = p.book[name].estimate()[2]
        hit = next((n for n,v in current if v>=.8),None)
        records.append(dict(kind=kind,exam=current,trace=t['trace'],paid=t['paid'],online=t['correct']/128,
                            end=current[-1][1],missing=int(hit is None),n80=hit if hit is not None else (budget or 128)+1,
                            gate=int(name in p.admitted),at=p.admitted.get(name),peak=p.max_ratio.get(name,0.),
                            final=ratio,active=int(ratio>=20),writes=p.writes-changes,step=p.step-distance,
                            ms=init_ms+t['ms'],black=sum(g>0 for g in t['games'])/4,score=t['games']))
    if p.paid!=prior+sum(t['paid'] for t in records):
        raise ArithmeticError('Billing error')
    return dict(prior=prior,total=p.paid,paid=p.paid-prior,lessons=records,old=old,
                drop=old[0]-min(old) if old else None,size=sum(p.payload().values()))


def run(seed: int) -> tuple:
    panel = language(seed)
    words,maps,kinds = school(seed)
    parent,initial = prepare(seed,panel,words,maps)
    trials = {k:{a:stream(parent,a,seed,panel,words,maps,kinds,b) for a in ARMS}
              for k,b in [('fixed',16),('auto',None)]}
    return seed,dict(initial=initial,**trials)


def report(rows: dict) -> dict:
    report = {}
    for k in ('fixed','auto'):
        summary = {}
        for d in KINDS+('all',):
            v = {}
            for a in ARMS:
                histories = [r[k][a] for r in rows.values()]
                subset = [[x for x in h['lessons'] if d=='all' or x['kind']==d] for h in histories]
                v[a] = {f:[np.mean([x[f] for x in seq]) for seq in subset]
                        for f in ('online','end','missing','paid','n80','gate','active','step','writes','ms','black')}
                if d=='all':
                    for f in ('total','prior','size'):
                        v[a][f] = [h[f] for h in histories]
                    if a!='cold':
                        v[a]['drop'] = [h['drop'] for h in histories]
                        v[a]['old'] = [h['old'][0] for h in histories]
            avg = {a:{f:np.mean(t) for f,t in scores.items()} for a,scores in v.items()}
            diff = {a:{f:paired(np.subtract(v['guard'][f],x)) for f,x in entry.items()}
                    for a,entry in v.items() if a!='guard'}
            summary[d] = dict(mean=avg,delta=diff)
        report[k] = summary
    return report


def main() -> None:
    rows = {}
    with ProcessPoolExecutor(max_workers=5) as pool:
        for s,t in pool.map(run,SEEDS):
            print(s,flush=True)
            rows[s] = t
    result = dict(plan=digest(PLAN),inputs=[digest(TEXT),digest(KEYS)],rows=rows,summary=report(rows))
    OUT.write_text(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    main()
