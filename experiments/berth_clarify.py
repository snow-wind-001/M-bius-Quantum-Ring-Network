"""E37B. A single diagnostic purchase for competing spatial instructions."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
import json
import random
from time import perf_counter_ns

import numpy as np

from experiments import berth_phrases as lang, berth_run as run
from mqr.studies.arc_engine import L, R, require
from mqr.studies.berth_student import Field, design
from mqr.studies.keel_agent import Delay

env = run.env
SEEDS = tuple(range(37201,37219))
ARMS = ('keep','ask','repair')
DIR = env.DATA / 'berth_clarify'
EXAM = env.DATA / 'berth_extra_exam.json'


def inputs() -> dict:
    return {**run.inputs(),**lang.lock(),**env.lock(('experiments/berth_clarify.py',
                                                   'analysis/results/berth_phrases.json'))}


def courses(seed: int) -> list:
    tasks = env.curriculum(seed)
    replace = {old:new for group,words in zip(lang.text.SPACE,lang.BANK,strict=True)
               for old,new in zip(group[:3],words,strict=True)}
    return [(target,(time,replace[space])) for target,(time,space),_ in tasks]


class Probe(Field):
    """An uncertainty probe is charged only when the normal price test would decline."""

    def __init__(self, seed: int):
        super().__init__('keep',seed)
        self.probe = False
        self.offer = None

    def value(self, x: np.ndarray) -> float:
        score = super().value(x)
        if self.probe:
            self.probe = False
            self.offer = score
            return max(score,run.PRICE)
        return score


def rival_cards(game: dict, t: int, alternative: int) -> list:
    """Rebuild alternative feature views strictly from the paid pre-action histories."""
    views = []
    for depth,event in zip(env.TIMES,game['events'],strict=True):
        if event['buy']:
            history = game['history'][:depth-4*t]
            d = Delay(8)
            for p in history:
                d.push(p)
            x = design(env.restore(history),d,event['points'],alternative)
            views.append((x,event['ranks']))
    return views


def fit_score(cards: list, prior: np.ndarray) -> float:
    """Rank accuracy under the pre-lesson weights. Award half credit on a predicted tie."""
    hits = total = 0
    for x,rank in cards:
        r = np.asarray(rank,int)
        y = np.sign(r[R]-r[L])
        d = (x[R]-x[L]) @ prior
        hits += int(np.sum(y*d>0)) + .5*int(np.sum((y!=0) & (d==0)))
        total += int(np.count_nonzero(y))
    return hits/total if total else .5


def rollout(seed: int, mode: str, scores: dict, engine=None, replay: dict | None=None) -> dict:
    """Only the environment receives the target. The router uses logits and purchased cards."""
    require(mode in ARMS,'arm')
    tasks = courses(seed)
    route = {k:int(np.argmax(v)) for k,v in scores.items()}
    rng = random.Random(f'fill/{seed}')
    model = Probe(seed)
    games, rows = [], []

    def play(style: int, lesson: int, review: bool, callback=None) -> None:
        n = len(games)
        saved = replay['games'][n] if replay else None
        games.append(run.play(seed,model,n,style,(*tasks[lesson],None),review,route,engine,saved,False,callback))

    for i,(_,key) in enumerate(tasks):
        model.begin(key)
        paths = [model.w.tolist()]
        t,word = key
        logits = scores[word]
        first,second = map(int,np.argsort(-logits,kind='stable')[:2])
        gap = float(logits[first]-logits[second])
        probe = mode!='keep' and gap<1.
        model.probe,model.offer = probe,None
        clock = perf_counter_ns()
        branch = deepcopy(model) if probe and mode=='repair' else None
        elapsed = perf_counter_ns()-clock
        raw = []
        steps = []
        memory = 0
        def observe(s,x,receipt):
            paths.append(s.w.tolist())

        for j,style in enumerate(rng.sample(range(3),3)):
            play(style,i,False,observe)
            if j==0 and branch is not None:
                clock = perf_counter_ns()
                cards = rival_cards(games[-1],route[t],second)
                require(len(cards)==len(model.cards)>0,'missing rival data')
                raw = [fit_score(c,branch.center) for c in (model.cards,cards)]
                memory = model.measure()+branch.measure()+sum(x.nbytes for x,_ in cards)
                if 16.*(raw[1]-raw[0])>gap:
                    route[word] = second
                    branch.offer,branch.probe = model.offer,False
                    for x,r in cards:
                        steps.append(branch.learn(x,r)[0])
                    memory = max(memory,model.measure()+branch.measure()+sum(x.nbytes for x,_ in cards))
                    branch.peak = max(branch.peak,model.peak)
                    model = branch
                    paths[-1] = model.w.tolist()
                del cards
                branch = None
                elapsed += perf_counter_ns()-clock
        count = model.seal()
        row = dict(initial=first,chosen=route[word],gap=gap,first_raw_offer=model.offer,
                   forced=model.offer is not None and model.offer<run.PRICE,fit=raw,
                   extra_ns=elapsed,stage_bytes=memory,extra_steps=steps,anchors=count,weights=paths)
        if replay:
            for name in ('initial','chosen','gap','first_raw_offer','forced','fit','extra_steps','anchors','weights'):
                require(row[name]==replay['rows'][i][name],f'nonreproducible {name}')
        rows.append(row)
        if i%3==2:
            play(rng.randrange(3),i//3,True)
    return dict(rows=rows,games=games,peak=model.peak,final=model.measure(),paid=model.updates)


def load(seed: int, lock: dict) -> dict:
    record = json.loads((DIR/f'{seed}.json').read_bytes())
    require(record['inputs']==lock and record['seed']==seed,'lock')
    return record['arms']


def worker(job: tuple) -> int:
    seed,lock,replay = job
    old = load(seed,lock) if replay else None
    ctx = nullcontext() if replay else env.SayuriGTPClient(
        *env.discover_sayuri_paths(),board_size=10,threads=1,playouts=1)
    with ctx as engine:
        if seed==0:
            exams = [v for i in range(env.N,2*env.N) for v in env.exam(engine,i)]
            require(lock==inputs(),'collection inputs')
            with EXAM.open('x') as f:
                json.dump(dict(inputs=lock,records=exams),f,separators=(',',':'))
            return 0
        scores = lang.scores()
        arms = {m:rollout(seed,m,scores,engine,old[m] if old else None) for m in ARMS}
    if not replay:
        require(lock==inputs(),'source changed')
        with (DIR/f'{seed}.json').open('x') as f:
            json.dump(dict(seed=seed,inputs=lock,arms=arms),f,separators=(',',':'),allow_nan=False)
    return seed


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--jobs',type=int,default=3,choices=range(1,5))
    p.add_argument('--replay',action='store_true')
    args = p.parse_args()
    DIR.mkdir(exist_ok=True)
    lock = inputs()
    if EXAM.exists():
        require(json.loads(EXAM.read_bytes())['inputs']==lock,'exam source changed')
    else:
        require(not args.replay,'missing exam data')
    todo = [] if EXAM.exists() else [(0,lock,False)]
    for seed in SEEDS:
        if not args.replay and (DIR/f'{seed}.json').exists():
            load(seed,lock)
        else:
            todo.append((seed,lock,args.replay))
    with ProcessPoolExecutor(args.jobs) as pool:
        for i in pool.map(worker,todo):
            print(i,flush=True)
