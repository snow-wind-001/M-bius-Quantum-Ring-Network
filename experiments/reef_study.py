"""E29A. Closed-loop language transfer, with dispersal of unexpected coordinate changes."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from experiments import dune_early
from mqr.studies.buoyant_agent import Cue
from mqr.studies.buoyant_words import OUT, ROOT
from mqr.studies.reef_agent import ARMS, Student
from mqr.studies.reef_words import TRAIN, EXAM, WORDS

protocol = dune_early.protocol
base = protocol.base
SEEDS = range(29101,29133)
CACHE = OUT/'reef_encode.json'
FILE = OUT/'reef_study.json'
PAPER = 2901000


def inputs() -> dict:
    cache = json.loads(CACHE.read_bytes())
    h = dict(dune_early.inputs(),**cache['inputs'])
    for p in (Path(__file__).resolve(),CACHE,ROOT/'mqr/studies/reef_agent.py'):
        h[str(p.relative_to(ROOT))] = sha256(p.read_bytes()).hexdigest()
    assert all(sha256((ROOT/f).read_bytes()).hexdigest()==s for f,s in h.items())
    return h


@lru_cache(maxsize=1)
def cues() -> dict:
    raw = json.loads(CACHE.read_bytes())['rows']
    assert sorted(raw)==list(WORDS)
    return {t:Cue(np.array(v),np.array(p)) for t,(v,p) in raw.items()}


def schedule(seed: int) -> tuple:
    rows,changed,connected = protocol.schedule(seed,'dispersed')
    rng = random.Random(2910000+seed)
    bag = [rng.sample(group,len(group)) for group in TRAIN]
    order = list(range(4))*20 + [rng.randrange(4)]
    rng.shuffle(order)
    for i,t in enumerate(rows):
        if t.repeat<0:
            h = order.pop()
            rows[i] = replace(t,text=bag[h].pop(),code=8*h+t.code%8,held=rng.choice(EXAM[h]))
        else:
            rows[i] = replace(rows[t.repeat],stage=t.stage,repeat=t.repeat)
    assert len({t.text for t in rows})==81 and not order
    return rows,changed,connected


def game(s: Student, row, rng: random.Random, trace: list, events: list) -> int:
    """Commit a move before scoring it. No feedback on unpurchased decisions."""
    b = base.prefix(rng)
    s.open()
    for p in b.move_history:
        s.push(p)
    events.extend(b.move_history)
    hits = 0
    for _ in range(16):
        pair = tuple(base.menu(b,rng,2))
        a,buy = s.offer(pair)
        b.play(pair[a])
        s.push(pair[a])
        white = base.menu(b,rng,1)[0]
        b.play(white)
        s.push(white)
        y = base.judge(b.move_history[:-2],pair,row.code)
        hits += a==y
        s.settle(a==y if buy else None)
        if buy:
            trace.append(s.guess.best)
        events.extend((*pair,a,int(buy),white,y))
    b.play(100)
    b.play(100)
    assert b.game_over
    return hits


def run_stream(seed: int, arm: str, s: Student, rows: list, changed: list, connected: set,
               keys: dict, exam: tuple) -> dict:
    start = perf_counter()
    log,held,snapshots = [],[],[]
    digest = sha256()
    infer_time = train_time = 0.
    for i,t in enumerate(rows):
        if arm.startswith('late') and i<10:
            continue
        tic = perf_counter()
        s.begin(t.u,t.v,keys[t.text])
        top = int(s.prior.reshape(4,8).sum(1).argmax())
        trace,events = [s.guess.best],[]
        hits = sum(game(s,t,random.Random(seed*1000+2*i+j),trace,events) for j in range(2))
        digest.update(bytes(events))
        infer_time += perf_counter()-tic
        assert s.mask & (1<<t.code)
        tic = perf_counter()
        s.finish()
        train_time += perf_counter()-tic
        if s.mask.bit_count()==1:
            held.append(t)
        log.append(dict(i=i,code=t.code,paid=s.paid,hits=hits,trace=trace,left=s.mask.bit_count(),
            repeat=t.repeat>=0,exception=i in changed,independent=t.u not in connected,
            active=s.audit[-1][1],proposed=trace[0]%8,lag=top,step=s.memory.last,
            after=s.infer(t.u,t.v,keys[t.text])))
        if i%10==9 or i==90:
            assert all(s.infer(c.u,c.v,keys[c.text])==c.code for c in held)
            snapshots.append(dict(i=i,checks=len(held),paid=s.count['paid'],memory=s.payload(),
                conflict=s.count['conflict'],held=[s.infer(c.u,c.v,keys[c.held]) for c in rows[:10]],
                probes=[int(s.memory.predict(keys[x]).argmax()) for group in exam for x in group]))
    assert s.count['paid']==sum(r['paid'] for r in log) and s.memory.drift<1e-8
    return dict(ledger=log,snapshots=snapshots,drift=s.memory.drift,digest=digest.hexdigest(),
                count=dict(s.count),registered=len(s.index),path=s.memory.path,
                clock=[perf_counter()-start,infer_time,train_time])


def run(job: tuple) -> tuple:
    seed,arm = job
    return seed,arm,run_stream(seed,arm,Student(arm),*schedule(seed),cues(),EXAM)


def collect(path: Path, h: dict, paper: int, seeds: range, arms: tuple, runner, verify,
            pairs: tuple=()) -> None:
    old = json.loads(path.read_bytes()) if path.exists() else None
    grid = base.paper(paper)
    assert np.array_equal(grid>=.8,np.eye(32,dtype=bool))
    data = {s:{} for s in seeds}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for s,a,v in pool.map(runner,[(s,a) for s in seeds for a in arms]):
            data[s][a] = v
            if old:
                prev = old['rows'][str(s)][a]
                assert prev.keys()==v.keys() and all(prev[k]==v[k] for k in v if k!='clock')
            if a==arms[-1]:
                for x,y in pairs:
                    assert data[s][x]['digest']==data[s][y]['digest']
                print(s,flush=True)
    assert h==verify()
    if old:
        assert old['scores']==grid.tolist() and old['inputs']==h
        print('All event digests and non-timing results reproduced')
    else:
        path.write_text(json.dumps(dict(inputs=h,scores=grid.tolist(),rows=data),
                                   allow_nan=False,separators=(',',':'))+'\n')


if __name__=='__main__':
    collect(FILE,inputs(),PAPER,SEEDS,ARMS,run,inputs,(('metric','queue'),('metric','table')))
