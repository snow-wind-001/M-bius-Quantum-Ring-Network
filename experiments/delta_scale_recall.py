"""Recover the first four learners' complete libraries, with no external shortlist."""
from __future__ import annotations

import argparse
import json
import random
from time import perf_counter

import numpy as np

from experiments.delta_scale import KEYS, OUT as SOURCE, SEEDS, lesson
from experiments.delta_scale_transfer import CACHE, EXTRA, Reader, OUT as PRIOR
from experiments.shore_study import Check, DATA, ROOT, TEXT, digest, teach
from mqr.studies.delta_agent import new_task
from mqr.studies.delta_scale import Learner as Storage

PLAN = ROOT/'analysis/delta_scale_recall_plan.md'
RESTORED = DATA/'delta_scale_all.json'
OUT = DATA/'delta_scale_recall.json'
PEOPLE = list(SEEDS)[:4]


def school(seed: int) -> tuple:
    keys = json.loads(KEYS.read_text())['keys']
    rng = random.Random(seed)
    known = rng.sample(list(keys)[:128],128)
    targets = {k:np.asarray(rng.sample(range(8),8)) for k in known}
    return keys,targets


def recover() -> None:
    old = json.loads(SOURCE.read_text())['rows']
    small = json.loads(CACHE.read_text())['rows']
    rows = {}
    for i in PEOPLE:
        seed = str(i)
        keys,targets = school(i)
        students = [Storage(),Storage(resident=True)]
        for shift,stage,games in ((0,'rows',3),(200,'returning',1)):
            for j,item in enumerate(old[seed][stage]):
                k = item['name']
                observed = lesson(students,k,np.asarray(keys[k]),targets.get(k),games,i*1000+shift+j)
                if any(v!=observed[f] for f,v in item.items() if f!='ms'):
                    raise ArithmeticError('Prior classroom changed')
        bank = students[0].bank
        data = {}
        before = bank.wakes
        start = perf_counter()
        for k in list(bank.locations):
            bank.wake(k)
            values = bank.read().round(10).argmax(1)
            data[k] = dict(slot=bank.slot,estimated=values.tolist())
        if any(data[k]!=v for k,v in small[seed]['extracted'].items()):
            raise ArithmeticError('Original eight teachers changed')
        rows[seed] = dict(extracted=data,wakes=bank.wakes-before,
                          ms=1000*(perf_counter()-start),payload=bank.payload())
        print(seed,len(data),flush=True)
    RESTORED.write_text(json.dumps(dict(plan=digest(PLAN),source=digest(SOURCE),rows=rows),
                                   allow_nan=False,indent=1)+'\n')

def resident_bytes(root: object) -> int:
    """Deep Python size estimate, including source paths, excluding imported modules."""
    import sys
    seen = set()
    def size(value):
        if id(value) in seen:
            return 0
        seen.add(id(value))
        n = sys.getsizeof(value)
        if isinstance(value,dict):
            return n+sum(size(k)+size(v) for k,v in value.items())
        if isinstance(value,(list,tuple,set)):
            return n+sum(size(x) for x in value)
        if isinstance(value,np.ndarray):
            return n+(size(value.base) if value.base is not None else 0)
        if hasattr(value,'__dict__'):
            return n+size(vars(value))
        return n
    return size(root)


class Recorded(Reader):
    """Save only observed votes and paid sufficient statistics for a same-path shadow."""
    def settle(self,correct,*,skip=False):
        k,row,votes,choice,buy = self.pending
        super().settle(correct,skip=skip)
        self.events.append((row,votes,choice,self.book[k].wins.copy() if buy and not skip else None))


def shadow(events: list, archive: list, target: np.ndarray) -> dict:
    start = perf_counter()
    skill = new_task(archive,2,'guard')
    m,w,ratio,_ = skill.estimate()
    n,paid = 0,0
    for row,votes,_,counts in events:
        n += int(int(round(float(m[row]@votes),10)>.5)==votes[target[row]])
        if counts is not None:
            skill.wins = counts
            paid += 1
            m,w,ratio,_ = skill.estimate()
    picked = int(w.argmax())
    return dict(hits=n,paid=paid,ms=1000*(perf_counter()-start),
                path=[] if picked==len(skill.maps) else list(skill.source[picked]),
                maps=len(skill.maps),prob=float(w[picked]),ratio=float(ratio))


def follow(seed: int, small: dict, large: dict, reference: dict) -> dict:
    _,targets = school(seed)
    roots = [targets[k] for k in small['selected']]
    values = json.loads(TEXT.read_text())
    extra = json.loads(EXTRA.read_text())['keys']
    values['keys'].update(extra)
    r = random.Random(seed+2088100)
    links = [(a,b+4) for a,b in zip(r.sample(range(4),4),r.sample(range(4),4))]
    links += [(a+4,b) for a,b in zip(r.sample(range(4),4),r.sample(range(4),4))]
    r.shuffle(links)
    words = r.sample(list(extra),8)
    check = Check(seed+40222,values)
    result = {}
    expected = [[small['selected'][a],small['selected'][b]] for a,b in links]
    for domain in ('cross','random'):
        maps = [roots[b][roots[a]] if domain=='cross' else np.asarray(r.sample(range(8),8))
                for a,b in links]
        for mode in ('eight','all'):
            p = Recorded('guard',small['extracted'] if mode=='eight' else large['extracted'])
            results,evaluations = [],[]
            full = [(k,np.asarray(t['estimated'])) for k,t in large['extracted'].items()]
            for i,k in enumerate(words):
                p.events = []
                v = teach(p,check,seed+40222,i,k,maps[i])
                results.append(v)
                if mode=='eight':
                    if reference[domain]['guard']['traces'][i]!=v['trace']:
                        raise ArithmeticError('Altered shortlist deployment')
                    other = shadow(p.events,full,maps[i])
                    if other['paid']!=v['paid'] or sum(int(votes[maps[i][j]]==c) for j,votes,c,_ in p.events)!=v['correct']:
                        raise ArithmeticError('Wrong counterfactual trajectory')
                    evaluations.append(other)
                p.events = []
            if evaluations:
                result[domain] = dict(shadow=dict(online=sum(t['hits'] for t in evaluations)/1024,
                                           paths=sum(t['path']==h for t,h in zip(evaluations,expected)),
                                           ms=sum(t['ms'] for t in evaluations),rows=evaluations))
            result[domain][mode] = dict(paid=p.paid,total=p.paid+small['paid'],
                          online=sum(q['correct'] for q in results)/1024,
                          end=check.panel(p,words,maps).mean(),
                          paths=sum(t['likely']==h for t,h in zip(results,expected)),
                          maps=len(p.book[words[0]].maps),calls=len(p.admitted),
                          ms=sum(v['ms'] for v in results),numeric=sum(p.payload().values()),
                          deep=resident_bytes(p),records=results)
            print(seed,domain,mode,p.paid,result[domain][mode]['ms'],flush=True)
    return result


def main() -> None:
    all_names = json.loads(RESTORED.read_text())
    if all_names['plan']!=digest(PLAN) or all_names['source']!=digest(SOURCE):
        raise ValueError('Plan or source changed')
    small = json.loads(CACHE.read_text())['rows']
    prior = json.loads(PRIOR.read_text())
    if prior['learner']!=digest(ROOT/'mqr/studies/delta_agent.py'):
        raise ValueError('Changed policy')
    rows = {s:follow(s,small[str(s)],all_names['rows'][str(s)],prior['rows'][str(s)]) for s in PEOPLE}
    summary = {}
    for d in ('cross','random'):
        means = {}
        for arm in ('eight','shadow','all'):
            group = [r[d][arm] for r in rows.values()]
            means[arm] = {k:np.mean([t[k] for t in group]) for k in group[0] if k not in ('rows','records')}
        summary[d] = means
    data = dict(plan=digest(PLAN),cache=digest(RESTORED),reference=digest(PRIOR),summary=summary,rows=rows)
    OUT.write_text(json.dumps(data,allow_nan=False,separators=(',',':'))+'\n')
    print(json.dumps(summary))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('step',choices=('recover','run'))
    {'recover':recover,'run':main}[parser.parse_args().step]()
