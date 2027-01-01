"""Audit E21 simulation bills, actual engine decisions, and queue equivalence."""
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from analysis.sail_summary import paired
from experiments import estuary_study, estuary_confirm, estuary_grain, estuary_price, estuary_engine
from experiments.estuary_study import DATA, digest, TEXT, KEYS, sequence, setup
from mqr.studies.estuary_agent import Diagnostic

OUT = DATA/'estuary_replay.json'


def require(x: bool) -> None:
    if not x:
        raise ArithmeticError('Archive mismatch')


def same(x: dict, y: dict) -> bool:
    def stable(rows):
        return [{k:v for k,v in row.items() if k!='ms'} for row in rows]
    return stable(x['lessons'])==stable(y['lessons']) and x['paid']==y['paid']


def check(job: tuple) -> int:
    m,seed,old = job
    if m=='confirm':
        args = setup(seed)
        for a in old:
            r = sequence(seed,a,*args,factory=Diagnostic,fifo=True)
            require(same(r,old[a]))
    else:
        _,results = {'study':estuary_study,'price':estuary_price,'grain':estuary_grain}[m].run(seed)
        for a in old:
            require(same(results[a],old[a]))
    return seed


def audit_engine() -> dict:
    src = json.loads(estuary_engine.OUT.read_text())
    require(src['plan']==digest(estuary_engine.PLAN) and src['language']==digest(TEXT))
    panel = estuary_engine.panels(src['exams'])
    for k,r in src['rows'].items():
        require(estuary_engine.learn(int(k),None,panel,r['history'])==r)
    require(src['summary']==estuary_engine.report(src['rows']))
    return dict(people=len(src['rows']),calls=sum(len(r['history']) for r in src['rows'].values()),
                test=sum(map(len,src['exams'])),archive=digest(estuary_engine.OUT))


def main() -> None:
    result = dict(engine=audit_engine())
    jobs = []
    for mod in (estuary_study,estuary_price,estuary_grain,estuary_confirm):
        name = mod.__name__.split('_')[-1]
        data = json.loads(mod.OUT.read_text())
        require(data['plan']==digest(mod.PLAN) and data['keys']==digest(KEYS) and data['text']==digest(TEXT))
        require(list(map(int,data['rows']))==list(mod.SEEDS))
        paid,games,moves = 0,0,0
        for seed,results in data['rows'].items():
            for a,r in results.items():
                lessons = r['lessons']
                require(len(lessons)==(80 if a.startswith('cold') else 88))
                require(r['paid']==sum(l['paid'] for l in lessons)==r['trial_steps']+r['updates'])
                for t in lessons:
                    require(len(t['margins'])==(1 if t['role']=='return' else 2))
                    if t['role']!='noise':
                        require(len(t['exam'])==t['paid']+1)
                        require(t['n80']==next((j for j,v in enumerate(t['exam']) if v>=.8),33))
                played = sum(len(t['margins']) for t in lessons)
                require(r['moves']==32*played)
                games += played
                moves += r['moves']
                paid += r['paid']
        number = 4 if name=='confirm' else 2
        for i in list(mod.SEEDS)[:number]:
            jobs.append((name,i,data['rows'][str(i)]))
        result[name] = dict(archive=digest(mod.OUT),checked=len(data['rows']),replayed=number,
                            games=games,moves=moves,paid=paid)
        if name=='confirm':
            require(json.loads(json.dumps(mod.analysis(data['rows'])))==data['summary'])
            net = []
            for u in data['rows'].values():
                def costs(a):
                    bills = u[a]['lessons'][:-8]
                    return np.cumsum([sum(r['paid'] for r in bills if r['phase']==j) for j in range(-1,4)])
                net.append(costs('cold')-costs('joint'))
            result['net'] = [paired(x) for x in np.array(net).T]
    with ProcessPoolExecutor(max_workers=4) as pool:
        result['verified'] = list(pool.map(check,jobs))
    OUT.write_text(json.dumps(result,indent=1)+'\n')


if __name__=='__main__':
    main()
