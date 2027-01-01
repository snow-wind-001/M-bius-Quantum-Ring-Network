"""E24. Continuous triplets, closed-loop choices and one paid bit at most per turn."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from analysis.sail_summary import paired
from experiments.keel_play import closest,menu
from experiments.shore_go import prefix
from experiments.inlet_study import white
from mqr.sayuri import SayuriGTPClient, discover_sayuri_paths
from mqr.studies.lagoon_agent import (ARMS,BANDS,Student,encode,embeddings)
from mqr.studies.lagoon_loop import TEXTS,TABLE

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'analysis/results'
PLAN = ROOT/'analysis/lagoon_plan.md'
SEEDS = range(24501,24533)
REAL = range(24601,24604)


@dataclass(frozen=True)
class Task:
    text: tuple[str,...]
    lags: tuple[int,...]
    variant: tuple[int,...]
    exception: bool

    def answer(self, history: list[int], pair: tuple[int,int]) -> int:
        j = closest(history,pair,self.lags[2])
        return closest(history,pair,self.lags[j])


def courses(seed: int, noisy: bool = False, rotated: bool = False) -> tuple:
    """Private renderer. Only independently encoded texts are supplied to a learner."""
    rng = random.Random(seed*170243)
    addresses = [rng.sample(range(i,i+8),8) for i in BANDS]
    variants = [[rng.sample(range(2,8),6)+rng.sample([8,9],2) for _ in range(8)]
                for _ in range(3)]
    order,used = [],set()
    for wave in range(8):
        while True:
            group = list(zip(*(rng.sample(range(8),8) for _ in range(3))))
            if not set(group).intersection(used):
                break
        used.update(group)
        order.extend(group)
    if rotated:
        split = random.Random(63719*seed)
        for topic in range(8):
            held = [split.choice(range(2,10,2)),split.choice(range(3,10,2))]
            rest = sorted(set(range(2,10))-set(held))
            for band in variants:
                band[topic] = split.sample(rest,6)+split.sample(held,2)
    changed = random.Random(20481*seed)
    errors = set(changed.sample(range(8,24),6)+changed.sample(range(24,40),6))
    steps = []
    for i,topics in enumerate(order):
        v = tuple(variants[k][j][i//8] for k,j in enumerate(topics))
        text = tuple(TEXTS[j][n] for j,n in zip(topics,v))
        lags = [addresses[k][j] for k,j in enumerate(topics)]
        if noisy and i in errors:
            role = changed.randrange(3)
            lags[role] = changed.choice(sorted(set(addresses[role])-{lags[role]}))
        steps.append(Task(text,tuple(lags),v,noisy and i in errors))
    return steps[:48],steps[48:]


def menus(board,rng: random.Random) -> list:
    """One random action pair and five alternatives, sampled without replacement."""
    moves = menu(board,rng,12)
    return list(zip(moves[::2],moves[1::2]))


def game(s: Student, t: Task, seed: int, client=None, saved=None) -> tuple:
    rng,noise = random.Random(seed),random.Random(seed+10**10)
    s.open_game()
    b = prefix(rng)
    for z in b.move_history:
        s.push(z)
    events,track = [],[]
    hit = 0
    for i in range(16):
        choices = menus(b,rng)
        offer = s.act(choices)
        action = offer.action
        play = choices[0][action]
        b.play(play)
        s.push(play)
        w = saved['log'][i][1] if saved else white(b,rng,client)
        b.play(w)
        s.push(w)
        origin = b.move_history[:-2]
        target = t.answer(origin,choices[0])
        hit += int(action==target)
        flip = noise.random()<.06
        correct = None
        if offer.ask is not None:
            y = t.answer(origin,choices[offer.ask])
            correct = bool((y==offer.prediction)^flip)
        s.receipt(correct)
        if correct is not None:
            track.append(s.q==t.lags)
        events.append([play,w,offer.ask,offer.prediction,correct,target])
    b.play(100)
    b.play(100)
    assert b.game_over
    item = dict(prefix=b.move_history[:32],log=events,margin=b.score()['margin_black'])
    if saved is not None and item!=saved:
        raise AssertionError('A recorded decision did not reproduce')
    return item,hit,track


def inputs(seed: int, arm: str, tasks: list[Task]) -> np.ndarray:
    if arm=='scramble':
        words = sorted(embeddings())
        perm = dict(zip(words,random.Random(seed*109).sample(words,len(words))))
        return np.stack([encode(tuple(perm[x] for x in t.text)) for t in tasks])
    return np.stack([encode(t.text,arm) for t in tasks])


def evaluate_arm(seed: int, arm: str, tasks: list, test: list, real: bool, replay=None,
                 factory=Student) -> dict:
    s = factory(arm)
    X = inputs(seed,arm,tasks+test)
    gold = np.array([t.lags for t in tasks+test])
    n = len(tasks)
    begin = 8 if arm=='late' else 0
    ledger,blind = [],[]
    start = perf_counter()
    engine = (SayuriGTPClient(*discover_sayuri_paths(),board_size=10,playouts=1)
              if real and replay is None else nullcontext())
    with engine as client:
        for i in range(begin,n):
            t = tasks[i]
            s.begin(X[i])
            observed = [s.q==t.lags]
            hit = 0
            games = []
            for j in range(3):
                rec = replay['ledger'][i-begin]['games'][j] if replay else None
                g,h,progress = game(s,t,seed*500+i*3+j,client,saved=rec)
                observed.extend(progress)
                hit += h
                games.append(g)
            s.finish()
            initial = int(observed[0])
            first = observed.index(True) if any(observed) else 49
            sustained = (len(observed)-observed[::-1].index(False) if observed[-1] and not all(observed)
                         else 0 if all(observed) else 49)
            passed = int(s.q==t.lags)
            if not passed:
                sustained = 49
            summary = dict(index=i,paid=s.n,online=hit/48,first=initial,n80=first,
                           sustained=sustained,accepted=int(s.accepted),final=passed,
                           incorrect=int(s.accepted and not passed),miss=int(first==49),
                           curve=''.join('1' if a else '0' for a in observed),q=list(s.q),
                           target=list(t.lags),exception=t.exception,margin=[g['margin'] for g in games],
                           old=passed,loss=0)
            if real:
                summary['games'] = games
            ledger.append(summary)
            # Evaluation never triggers enrollment, write, feedback or stopping.
            if (i+1)%8==0 or i+1==n or getattr(s,"audit_all",False):
                stored = s.stored(X[begin:])
                right = (stored==gold[begin:])
                for h,row in enumerate(ledger):
                    row['old'] = int(right[h].all())
                    row['loss'] = max(row['loss'],row['final']-row['old'])
                if (i+1)%8 and i+1!=n:
                    continue
                novel = right[n-begin:]
                blind.append(dict(after=i+1,correct=int(novel.all(1).sum()),parts=int(novel.sum()),
                                  trial_hits=novel.astype(int).tolist(),
                                  weights=[c.weights.tolist() for c in s.channels]))
    total = perf_counter()-start
    stats = dict(total=sum(r['paid'] for r in ledger),seconds=total,
                 transfer=blind[-1]['correct']/len(test),parts=blind[-1]['parts']/(len(test)*3),
                 max_drop=max(r['loss'] for r in ledger),storage=s.size(),
                 path=sum(c.path for c in s.channels),variation=s.path,
                 residual=min(c.min_residual for c in s.channels),
                 basis_leak=max(c.cross for c in s.channels),blocks=sum(len(c.blocks) for c in s.channels))
    pieces = [('all',ledger),('early',ledger[:8]),('last',ledger[-8:]),
              ('common',[r for r in ledger if r['index']>=8]),
              ('exception',[r for r in ledger if r['exception']]),
              ('regular',[r for r in ledger if not r['exception']])]
    pieces += [(f'w{i}',[r for r in ledger if r['index']//8==i]) for i in range(n//8)]
    for label,part in pieces:
        if part:
            for k in ('paid','online','first','n80','sustained','final','miss','old','loss',
                      'accepted','incorrect'):
                stats[label+'_'+k] = float(np.mean([r[k] for r in part]))
    return dict(summary=stats,ledger=ledger,blind=blind,cost=dict(s.meter))


def run(seed: int, real: bool = False, noisy: bool = False, arms=None, factory=Student) -> dict:
    tasks,test = courses(seed,noisy)
    if real:
        tasks = tasks[:24]
    modes = arms or (('semantic','cold') if real else ARMS)
    return {arm:evaluate_arm(seed,arm,tasks,test,real,factory=factory) for arm in modes}


def collect(arg: tuple) -> tuple:
    seed,real,noisy = arg
    return seed,run(seed,real,noisy)


def summarize(rows: dict, plan=PLAN) -> dict:
    methods = next(iter(rows.values()))
    stats = {m:[r[m]['summary'] for r in rows.values()] for m in methods}
    means = {m:{k:float(np.mean([x[k] for x in vals])) for k in vals[0]} for m,vals in stats.items()}
    differences = {m:{k:paired([y[k]-x[k] for x,y in zip(stats['semantic'],vals)])
                      for k in vals[0] if k in stats['semantic'][0]}
                   for m,vals in stats.items() if m!='semantic'}
    inputs_hash = {p.name:sha256(p.read_bytes()).hexdigest() for p in (plan,TABLE)}
    return dict(inputs=inputs_hash,means=means,minus_semantic=differences,rows=rows)


def main(real: bool = False) -> None:
    rows = {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [(i,real,False) for i in (REAL if real else SEEDS)]
        for i,row in pool.map(collect,jobs):
            rows[i] = row
            print(i,row['semantic']['summary']['total'],flush=True)
    file = OUT/('lagoon_gtp.json' if real else 'lagoon_study.json')
    file.write_text(json.dumps(summarize(rows),allow_nan=False,separators=(',',':'))+'\n')


if __name__=='__main__':
    import sys
    main('--gtp' in sys.argv)
