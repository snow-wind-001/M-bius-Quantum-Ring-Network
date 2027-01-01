"""E19. Amortized label cost and multi-generation reuse with fresh language keys."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import random
from time import perf_counter

import numpy as np
import torch

from analysis.sail_summary import paired
from experiments.shore_text import Language, WORDS
from experiments.shore_study import ROOT, DATA, TEXT, Check, Student, digest, teach

NEW = ('ivory','ash','cedar','glow','halo','bay','fern','moss')
PLAN = ROOT/'analysis/shore_chain_plan.md'
KEYS = DATA/'shore_names.json'
OUT = DATA/'shore_chain.json'
SEEDS = range(19201,19233)
KINDS = ('reuse','chain','random')
ARMS = ('warm','cold','base','local')


def encode() -> None:
    torch.set_num_threads(2)
    model = Language('cpu')
    vals = dict(zip(NEW,model.keys(NEW)))
    KEYS.write_text(json.dumps(dict(plan=digest(PLAN),keys=vals),indent=1)+'\n')


def school(seed: int, kind: str) -> tuple:
    r = random.Random(seed+192222)
    words = r.sample(WORDS+NEW,20)
    maps = [np.array(r.sample(range(8),8)) for _ in range(4)]
    pairs = [(i,j) for i in range(4) for j in range(4)]
    r.shuffle(pairs)
    for j in range(4):
        order = r.sample(range(4),4)
        links = list(zip(order,order[1:]+order[:1]))
        r.shuffle(links)
        for k in range(4):
            a,b = pairs[4*j+k] if kind=='reuse' else [4*j+i for i in links[k]]
            f = np.array(r.sample(range(8),8))
            maps.append(f if kind=='random' else maps[b][maps[a]])
    if kind not in KINDS:
        raise ValueError('Unknown skill dependency')
    return words,maps


class InitialOnly(Student):
    """Allow the same early lessons and writing, but exclude later skills as reusable templates."""
    def archive(self) -> list:
        return super().archive()[:4]


def journey(seed: int, kind: str, check: Check, arm: str) -> dict:
    words,maps = school(seed,kind)
    p = InitialOnly() if arm=='base' else Student('local' if arm=='local' else 'compose')
    offset = 4 if arm=='cold' else 0
    rows,prior = [],0
    for j in range(offset,20):
        row = teach(p,check,seed,j,words[j],maps[j])
        if j<4:
            prior += row['paid']
        row['exam'] = check.panel(p,words[offset:j+1],maps[offset:j+1]).tolist()
        row['payload'] = sum(p.payload().values())
        rows.append(row)
    old = None if offset else rows[-1]['exam'][:4]
    new = rows[-16:]
    return dict(lessons=rows,old=None if old is None else float(np.mean(old)),
                prior=prior,total=p.paid,paid=p.paid-prior,ms=sum(v['ms'] for v in rows),
                online=sum(v['correct'] for v in new)/2048,
                end=float(np.mean(new[-1]['exam'][-16:])),payload=new[-1]['payload'],
                groups=[[sum(r['paid'] for r in new[j:j+4]),
                         sum(r['correct'] for r in new[j:j+4])/512,
                         sum(r['support'] for r in new[j:j+4])/4] for j in range(0,16,4)])


def user(seed: int) -> tuple:
    data = json.loads(TEXT.read_text())
    data['keys'].update(json.loads(KEYS.read_text())['keys'])
    check = Check(seed,data)
    out = {k:{a:journey(seed,k,check,a) for a in ARMS} for k in KINDS}
    for arm in ('warm','base','local'):
        if len({tuple(r['trace'] for r in d[arm]['lessons'][:4]) for d in out.values()})!=1:
            raise ValueError('Previous feedback differs')
    return seed,out


def main() -> None:
    if not KEYS.exists():
        encode()
    if json.loads(KEYS.read_text())['plan']!=digest(PLAN):
        raise ValueError('Study version mismatch')
    out = dict(plan=digest(PLAN),keys=digest(KEYS),text=digest(TEXT),rows={},summary={})
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=4) as pool:
        for seed,row in pool.map(user,SEEDS):
            out['rows'][seed] = row
            if seed%4==0:
                print(seed,round(perf_counter()-start,1),flush=True)
    for k in KINDS:
        fields = ('prior','paid','total','ms','online','end','payload','groups')
        raw = {a:{f:np.array([r[k][a][f] for r in out['rows'].values()]) for f in fields} for a in ARMS}
        means = {a:{f:x.mean(0).tolist() for f,x in v.items()} for a,v in raw.items()}
        for a in ARMS:
            if a!='cold':
                means[a]['old'] = np.mean([r[k][a]['old'] for r in out['rows'].values()])
        delta = {a:{f:paired(raw['warm'][f]-x) for f,x in v.items() if x.ndim==1}
                 for a,v in raw.items() if a!='warm'}
        out['summary'][k] = dict(mean=means,warm_minus=delta)
    out['seconds'] = perf_counter()-start
    OUT.write_text(json.dumps(out,separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    main()
