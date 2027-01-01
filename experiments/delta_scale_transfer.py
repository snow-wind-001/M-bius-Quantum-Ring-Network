"""Read across reactivated E20 blocks, then teach a fresh protected head."""
from __future__ import annotations

import argparse
import json
import random

import numpy as np

from analysis.sail_summary import paired
from experiments.delta_scale import KEYS, OUT as SOURCE, SEEDS, lesson
from experiments.shore_study import Check, DATA, ROOT, TEXT, digest, teach
from experiments.shore_text import Language
from mqr.studies.delta_agent import Learner, new_task
from mqr.studies.delta_scale import Learner as Storage

PLAN = ROOT/'analysis/delta_scale_transfer_plan.md'
OUT = DATA/'delta_scale_transfer.json'
EXTRA = DATA/'delta_scale_extra.json'
CACHE = DATA/'delta_scale_recovered.json'
MODES = ('guard','internal','novel')


def encode() -> None:
    words = ['night '+v for v in 'fall lantern flower globe rainbow frost moon branch'.split()]
    values = Language('cpu').keys(words)
    EXTRA.write_text(json.dumps(dict(plan=digest(PLAN),keys=dict(zip(words,values))),indent=1)+'\n')


def recover(seed: int, source: dict) -> dict:
    keys = json.loads(KEYS.read_text())['keys']
    rng = random.Random(seed)
    known = rng.sample(list(keys)[:128],128)
    targets = {k:np.asarray(rng.sample(range(8),8)) for k in known}
    students = [Storage(),Storage(resident=True)]
    for shift,stage,games in ((0,'rows',3),(200,'returning',1)):
        for j,item in enumerate(source[stage]):
            k = item['name']
            observed = lesson(students,k,np.asarray(keys[k]),targets.get(k),games,seed*1000+shift+j)
            if any(v!=observed[f] for f,v in item.items() if f!='ms'):
                raise ArithmeticError('Changed prior classroom')
    bank = students[0].bank
    selected = known[:4]+known[80:84]
    data = {}
    before = bank.wakes
    for k in selected:
        if k not in bank.locations:
            continue
        bank.wake(k)
        values = bank.read().round(10).argmax(1)
        data[k] = dict(slot=bank.slot,estimated=values.tolist())
    return dict(selected=selected,extracted=data,paid=students[0].paid,wakes=bank.wakes-before)


def rebuild() -> None:
    source = json.loads(SOURCE.read_text())
    rows = {}
    for seed in SEEDS:
        rows[seed] = recover(seed,source['rows'][str(seed)])
        print(seed,flush=True)
    cache = dict(plan=digest(PLAN),source=digest(SOURCE),rows=rows)
    CACHE.write_text(json.dumps(cache,allow_nan=False,indent=1)+'\n')


class Reader(Learner):
    def __init__(self, mode: str, archive: dict):
        if mode not in MODES:
            raise ValueError('Unknown cross-block ablation')
        super().__init__('novel' if mode=='novel' else 'guard')
        self.family = mode
        self.skills = archive

    def archive(self) -> list:
        return [(k,np.asarray(v['estimated'])) for k,v in self.skills.items()]

    def new_skill(self, archive: list, depth: int):
        skill = new_task(archive,depth,self.rule)
        if self.family=='internal':
            paths = {}
            # Equal maps may also have a cross-block derivation. Keep an internal
            # representative whenever one exists, independent of insertion order.
            for slot in sorted({v['slot'] for v in self.skills.values()}):
                group = [(k,y) for k,y in archive if self.skills[k]['slot']==slot]
                subset = new_task(group,depth,self.rule)
                for y,path in zip(subset.maps,subset.source):
                    paths.setdefault(tuple(y),path)
            indices = [j for j,y in enumerate(skill.maps) if tuple(y) in paths]
            skill.maps = skill.maps[indices]
            skill.source = [paths[tuple(y)] for y in skill.maps]
        return skill


def run(seed: int, d: dict) -> dict:
    keys = json.loads(KEYS.read_text())['keys']
    rng = random.Random(seed)
    known = rng.sample(list(keys)[:128],128)
    targets = {k:np.asarray(rng.sample(range(8),8)) for k in known}
    if d['selected']!=known[:4]+known[80:84]:
        raise AssertionError('Changed cue names')
    roots = [targets[k] for k in d['selected']]
    values = json.loads(TEXT.read_text())
    extra = json.loads(EXTRA.read_text())['keys']
    values['keys'].update(extra)
    r = random.Random(seed+2088100)
    links = [(a,b+4) for a,b in zip(r.sample(range(4),4),r.sample(range(4),4))]
    links += [(a+4,b) for a,b in zip(r.sample(range(4),4),r.sample(range(4),4))]
    r.shuffle(links)
    words = r.sample(list(extra),8)
    check = Check(seed+40222,values)
    rows = {}
    for domain in ('cross','random'):
        maps = [roots[b][roots[a]] if domain=='cross' else np.asarray(r.sample(range(8),8))
                for a,b in links]
        rows[domain] = {}
        for method in MODES:
            p = Reader(method,d['extracted'])
            results = [teach(p,check,seed+40222,i,k,maps[i]) for i,k in enumerate(words)]
            rows[domain][method] = dict(paid=p.paid,total=d['paid']+p.paid,
                                         online=sum(q['correct'] for q in results)/1024,
                                         end=check.panel(p,words,maps).mean(),
                                         calls=len(p.admitted),payload=sum(p.payload().values()),
                                         traces=[q['trace'] for q in results])
    return rows


def main() -> None:
    v = json.loads(CACHE.read_text())
    if v['plan']!=digest(PLAN) or v['source']!=digest(SOURCE):
        raise ValueError('Recovered skills no longer match the protocol')
    if json.loads(EXTRA.read_text())['plan']!=digest(PLAN):
        raise ValueError('Language cache belongs to a different protocol')
    rows = {s:run(s,v['rows'][str(s)]) for s in SEEDS}
    summary = {}
    for d in ('cross','random'):
        fields = ('paid','total','online','end','calls','payload')
        means = {m:{k:np.mean([r[d][m][k] for r in rows.values()]) for k in fields}
                 for m in MODES}
        delta = {m:{k:paired([r[d]['guard'][k]-r[d][m][k] for r in rows.values()]) for k in fields}
                 for m in MODES[1:]}
        summary[d] = dict(means=means,guard_minus=delta)
    data = dict(plan=digest(PLAN),cache=digest(CACHE),keys=digest(EXTRA),
                learner=digest(ROOT/'mqr/studies/delta_agent.py'),rows=rows,summary=summary)
    OUT.write_text(json.dumps(data,allow_nan=False,separators=(',',':'))+'\n')
    print(json.dumps(summary))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('step',choices=('encode','rebuild','run'))
    {'encode':encode,'rebuild':rebuild,'run':main}[parser.parse_args().step]()
