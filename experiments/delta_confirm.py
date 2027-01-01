"""Locked users and on-demand reinstatement of the previous task evidence matrices."""
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np

from analysis.sail_summary import paired
from experiments.delta_discover import (ARMS, DATA, ROOT, PEOPLE, RESTORED, WORDS, OUT as PILOT,
                                         run, digest, school)
from experiments.delta_scale import OUT as SOURCE, SEEDS, lesson
from mqr.studies.delta_discover import Transient
from mqr.studies.delta_scale import Learner

PLAN = ROOT/'analysis/delta_confirm_plan.md'
OUT = DATA/'delta_confirm.json'


def previous(seed: int) -> tuple:
    orig = json.loads(SOURCE.read_text())['rows'][str(seed)]
    keys,targets = school(seed)
    students = [Learner(),Learner(resident=True)]
    for shift,stage,count in ((0,'rows',3),(200,'returning',1)):
        for j,old in enumerate(orig[stage]):
            k = old['name']
            v = lesson(students,k,np.asarray(keys[k]),targets.get(k),count,seed*1000+shift+j)
            if any(x!=v[f] for f,x in old.items() if f!='ms'):
                raise AssertionError('Invalid original lesson')
    bank = students[0].bank
    library = {}
    for k in bank.locations:
        bank.wake(k)
        library[k] = dict(slot=bank.slot,estimated=bank.read().round(10).argmax(1).tolist())
    return library,students[0].paid


def compare(i: int) -> dict:
    old = json.loads(PILOT.read_text())['rows'][str(i)]
    _,new = run(i,None,Transient)
    before,after = [],[]
    for d in old:
        for arm in ARMS:
            l,r = old[d][arm],new[d][arm]
            if l['paid']!=r['paid']:
                raise AssertionError('Changed bill')
            for a,b in zip(l['rows'],r['rows'],strict=True):
                if any(v!=b[f] for f,v in a.items() if f not in ('ms','extra_ms')):
                    raise AssertionError('Different reactivation')
            if arm=='search':
                before.append(l['size'])
                after.append(r['size'])
    return dict(before=before,after=after)


def work(i: int) -> tuple:
    library,paid = previous(i)
    _,res = run(i,library,Transient)
    return i,dict(source=library,prior=paid,live=res)


def summary(rows: dict) -> dict:
    report = {}
    for d in ('reuse','fresh'):
        fields = ['online','end','paid','ms','extra_ms','gate']+(['hit','recall'] if d=='reuse' else [])
        data = {}
        for a in ARMS:
            people = [x['live'][d][a] for x in rows.values()]
            data[a] = {k:[np.mean([t[k] for t in p['rows']]) for p in people] for k in fields}
            data[a].update(total=[p['paid'] for p in people],size=[p['size'] for p in people])
            for head,group in [('early',slice(8)),('middle',slice(8,16)),('late',slice(16,24))]:
                for k in fields:
                    data[a][head+'_'+k] = [np.mean([t[k] for t in p['rows'][group]]) for p in people]
        means = {a:{k:np.mean(v) for k,v in g.items()} for a,g in data.items()}
        delta = {a:{k:paired(np.subtract(data['search'][k],v)) for k,v in g.items()}
                 for a,g in data.items() if a!='search'}
        report[d] = dict(mean=means,delta=delta)
    return report


def main() -> None:
    rows = {}
    with ProcessPoolExecutor(max_workers=6) as pool:
        check = list(pool.map(compare,PEOPLE))
        print('pilot agrees',flush=True)
        for i,x in pool.map(work,[v for v in SEEDS if v not in PEOPLE]):
            rows[i] = x
            print(i,flush=True)
    result = dict(plan=digest(PLAN),original=digest(SOURCE),keys=digest(WORDS),pilot=digest(PILOT),
                  memory=check,rows=rows,summary=summary(rows))
    OUT.write_text(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    main()
