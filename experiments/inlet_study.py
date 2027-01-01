"""Online Qwen-MQR instruction following with a Go environment and sealed exams."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from analysis.sail_summary import paired
from experiments.estuary_scale import replay
from experiments.fjord_scale import cube
from experiments.keel_play import closest, menu
from experiments.shore_go import prefix
from mqr.sayuri import SayuriGTPClient, discover_sayuri_paths
from mqr.studies.fjord_scale import BANDS, code_for
from mqr.studies.inlet_agent import (ARMS, LIMIT, NAME_FILE, SHAPES, Student, features,
                                      readings)
from mqr.studies.inlet_loop import PAIRS, TABLE
from mqr.studies.shore_go import DIST

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT/'analysis/inlet_plan.md'
OUT = ROOT/'analysis/results'
SEEDS = range(23501,23533)
REAL = range(23601,23605)
TEXT = [s for pair in PAIRS for s in pair]
SPLIT = ('P','Q','bridge','back','atom','reuse','noise')


@dataclass(frozen=True)
class Task:
    """Only name and text are shown to the student."""
    name: str
    text: tuple[str,str]
    group: str
    lags: tuple[int,...]
    polarity: tuple[int,int]

    def label(self, moves: list[int], pair: tuple[int,int]) -> int:
        x = [closest(moves,pair,j) for j in self.lags]
        a = x[-1]^self.polarity[0]
        return x[a%len(x)]^self.polarity[1]


def school(seed: int, real: bool) -> list[Task]:
    rng = random.Random(seed*827)
    names = rng.sample(list(features()),48)
    axes = [rng.sample(b,6) for b in BANDS]
    left,right = [list(product(*(a[i:i+3] for a in axes))) for i in (0,3)]
    cross = sorted(set(product(*axes)).difference(left,right))
    rng.shuffle(left)
    rng.shuffle(right)
    rng.shuffle(cross)
    flipped = set(rng.sample(range(24),4))
    def item(kind,lags):
        i,j = rng.sample(range(24),2)
        return Task(names.pop(),(TEXT[i],TEXT[j]),kind,lags,
                    (i%2^int(i in flipped),j%2^int(j in flipped)))
    n,m,c = (4,3,1) if real else (12,12,4)
    result = [item(g,v) for g,ls in zip(SPLIT,(left[:n],right[:m],cross[:c],left[n:2*n]))
              for v in ls]
    if not real:
        result += [item('atom',(rng.choice(a),)) for a in axes]
        result += [item('reuse',t.lags) for t in rng.sample(result[:n],2)]
        result += [item('noise',()) for _ in range(2)]
    return result


def choice(board, rng: random.Random) -> tuple[int,int]:
    """Six legal pairs, prefer even geometric coverage. No task or history readout."""
    points = menu(board,rng,12)
    def gap(p):
        a,b = p
        return abs(sum(j[a]<j[b] or (j[a]==j[b] and a<b) for j in DIST)-50)
    return min(zip(points[::2], points[1::2]), key=gap)


def white(board, rng, client) -> int:
    if client is None:
        return menu(board,rng,1)[0]
    policy = client.raw_policy(board)
    return max(board.legal_moves(include_pass=False),key=lambda p:(policy[p],-p))


class Exam:
    """Eight held interventions, no model or training state. Pack each lag into one word."""
    def __init__(self, t: Task, seed: int):
        self.size = 1<<len(t.lags)
        self.gold = 0
        self.masks = [0]*32
        self.cache = {}
        self.count = 0
        digest = sha256()
        rng = random.Random(seed)
        for _ in range(8):
            histories,pair = cube(t,rng)
            common = None
            for h in histories:
                b = replay(h)
                key = b.position_key(),b.legal_moves()
                if common is None:
                    common = key
                if key!=common or not all(u in key[1] for u in pair):
                    raise AssertionError('Menu leak')
                y = t.label(h,pair)
                self.gold |= y<<self.count
                digest.update(bytes(h+list(pair)+[y]))
                for lag in range(32):
                    self.masks[lag] |= closest(h,pair,lag)<<self.count
                self.count += 1
        self.digest = digest.hexdigest()

    def score(self, s: Student, key: str) -> tuple[float,float]:
        q = s.shape(key)
        entry = s.saved.get(key)
        if entry and entry.compiled is not None:
            w = entry.compiled
        else:
            weights = s.table[key] if s.arm=='table' else s.W@s.keys[key]
            w = -1-int(weights[0]>0)-2*int(weights[1]>0)
        # Within one exam this cache is private to one arm.
        ix = s.arm,q,w
        if ix not in self.cache:
            a,b,c = [self.masks[i] for i in SHAPES[q]]
            ans = 0
            for i in range(8):
                if s._run(key,[i&1,(i>>1)&1,i>>2]):
                    ans |= (a if i&1 else ~a) & (b if i&2 else ~b) & (c if i&4 else ~c)
            error = (ans^self.gold)&((1<<self.count)-1)
            done = sum((error>>k)&((1<<self.size)-1)==0 for k in range(0,self.count,self.size))
            self.cache[ix] = done/8,1-error.bit_count()/self.count
        return self.cache[ix]


def play(s: Student, t: Task, seed: int, client, exam: Exam | None,
         *, trace=None, record=False, games=3) -> dict:
    """Only after Black and White have both committed is a purchased label generated."""
    paid = good = 0
    scores, logs = [],[]
    endgames = []
    t0 = perf_counter()
    for game in range(games):
        s.enter(t.name,t.text)
        if game==0 and exam:
            scores.append(exam.score(s,t.name))
        rng = random.Random(seed*10+game)
        errors = random.Random(seed*10+game+10**11)
        b = prefix(rng)
        for point in b.move_history:
            s.push(point)
        logbook = []
        for step in range(20):
            pair = choice(b,rng)
            d = {} if trace is not None else None
            y,buy = s.act(pair,trace=d)
            if d and step in (0,9,19):
                trace.append(d)
            b.play(pair[y])
            s.push(pair[y])
            z = white(b,rng,client)
            b.play(z)
            s.push(z)
            target = t.label(b.move_history[:-2],pair) if t.lags else errors.randrange(2)
            good += y==target
            flip = errors.random()<.06
            ok = bool((y==target)^flip) if buy else None
            s.receipt(ok)
            if buy:
                paid += 1
                if exam:
                    scores.append(exam.score(s,t.name))
            if record:
                logbook.append([*pair,y,z,target,ok])
        b.play(100)
        b.play(100)
        if not b.game_over:
            raise AssertionError('Incomplete game')
        endgames.append(b.score()['margin_black'])
        if record:
            logs.append(dict(prefix=b.move_history[:32],steps=logbook,margin=endgames[-1]))
    passing = [x>=.8 for x,y in scores]
    last = max((i for i,x in enumerate(passing) if not x),default=-1)
    strict = int(t.name in s.saved)
    row = dict(name=t.name,group=t.group,paid=paid,online=good/(20*games),
               approved=strict,q=s.shape(t.name),margin=endgames,
               elapsed=perf_counter()-t0)
    if scores:
        row.update(n80=next((i for i,x in enumerate(passing) if x),LIMIT+1),
                   sustained=last+1 if passing[-1] else LIMIT+1,final=scores[-1][0],
                   accuracy=scores[-1][1],never=int(not any(passing)),fail=int(not passing[-1]),
                   correct_shape=int(s.shape(t.name)==code_for(t.lags,0)//2),
                   curve=[int(x*8) for x,y in scores])
    if logs:
        row['games'] = logs
    return row


def run(seed: int, real: bool = False, trace=None, modes=None, factory=Student) -> dict:
    tasks = school(seed,real)
    panels = {t.name:Exam(t,seed*751+i) for i,t in enumerate(tasks) if t.lags}
    rows = {}
    for arm in (modes or (('joint','cold') if real else ARMS)):
        s = factory(arm)
        client = SayuriGTPClient(*discover_sayuri_paths(),board_size=10,playouts=1) if real else None
        ledger, old, cost = [],[],0
        try:
            for i,t in enumerate(tasks):
                if arm=='newcomer' and i<12:
                    continue
                entry = play(s,t,seed*100+i,client,panels.get(t.name),trace=trace,record=real)
                ledger.append(entry)
                cost += entry['paid']
                for j,prev in enumerate(tasks[i+1-len(ledger):i+1]):
                    if prev.lags:
                        now = panels[prev.name].score(s,prev.name)[0]
                        if j==len(ledger)-1:
                            ledger[j]['worst'] = 0.
                        ledger[j]['worst'] = max(ledger[j]['worst'],ledger[j]['final']-now)
                        ledger[j]['end'] = now
            for i,t in enumerate(tasks[:3]):
                old.append(play(s,t,seed*100+70+i,client,None,record=real,games=1))
        finally:
            if client:
                client.close()
        stable = [v for v in ledger if v['group']!='noise']
        stats = dict(total=cost,old=float(np.mean([x['online'] for x in old])),
                     review=sum(v['paid'] for v in old),seconds=sum(v['elapsed'] for v in ledger),
                     path=s.path,drift=s.peak_drift,peak_forget=max(r['worst'] for r in stable),
                     tv=s.tv+sum(r.path for r in s.learning.values()),active=len(s.learning),
                     stored=sum(r.mass.nbytes for r in s.learning.values()),approved=len(s.saved),
                     slots=s.meter['writes_bytes']/s.meter['stones'])
        for name,ls in [('all',stable)]+[(g,[r for r in stable if r['group']==g]) for g in SPLIT]+[
                ('change',[r for r in stable if r['group']=='Q'][:3]),
                ('first',stable[:3]),('last',[r for r in stable if r['group']=='back'][-3:])]:
            if ls:
                for k in ('paid','online','n80','sustained','never','fail','final','accuracy',
                          'correct_shape','worst','end'):
                    stats[name+'_'+k] = float(np.mean([r[k] for r in ls]))
        rows[arm] = dict(summary=stats,ledger=ledger,returning=old,meter=dict(s.meter))
    return dict(arms=rows,panels={k:p.digest for k,p in panels.items()})


def evaluate(arg: tuple) -> tuple:
    seed,real = arg
    return seed,run(seed,real)


def summarize(rows: dict) -> dict:
    methods = next(iter(rows.values()))['arms']
    stats = {m:[r['arms'][m]['summary'] for r in rows.values()] for m in methods}
    means = {m:{k:float(np.mean([v[k] for v in values])) for k in values[0]} for m,values in stats.items()}
    differences = {m:{k:paired([b[k]-a[k] for a,b in zip(stats['joint'],vals)])
                      for k in vals[0] if k in stats['joint'][0]} for m,vals in stats.items() if m!='joint'}
    return dict(inputs={f.name:sha256(f.read_bytes()).hexdigest() for f in (PLAN,TABLE,NAME_FILE)},
                means=means,minus_joint=differences,rows=rows)


def main(real: bool = False) -> None:
    name = 'inlet_gtp' if real else 'inlet_study'
    with ProcessPoolExecutor(max_workers=2 if real else 3) as pool:
        rows = {}
        for seed,row in pool.map(evaluate,[(k,real) for k in (REAL if real else SEEDS)]):
            rows[seed] = row
            print(seed,row['arms']['joint']['summary']['total'],flush=True)
    (OUT/f'{name}.json').write_text(json.dumps(summarize(rows),separators=(',',':'),
                                              allow_nan=False)+'\n')


if __name__=='__main__':
    import sys
    main('--gtp' in sys.argv)
