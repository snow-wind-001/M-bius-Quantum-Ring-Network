"""Direct comparison of the Sayuri field or its temporal change in a live legal game."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
import random
from time import perf_counter_ns

import numpy as np

from experiments import sound39_run as base
from mqr.studies.inlet40_change import ARMS, Change, SnapshotRing, menu, require

env,judge,run = base.env,base.judge,base.run
DIR = env.DATA/'inlet40_change_games'
CUES = env.DATA/'inlet40_words_routes.json'
SEEDS = tuple(range(40201,40219))
OPS = np.rint(12.*judge.FILTERS).astype(np.int64)
np.testing.assert_array_equal(OPS,12.*judge.FILTERS)


def inputs() -> dict:
    return {**base.inputs(), **env.lock(('mqr/studies/inlet40_change.py','experiments/inlet40_change.py',
        'mqr/studies/cove_dialog.py','mqr/studies/berth_dialog.py','analysis/inlet40_change_plan.md',
        'experiments/inlet40_change_panel.py','analysis/results/inlet40_words_routes.json',
        'analysis/inlet40_words_plan.md','mqr/studies/inlet40_words.py'))}


def syllabus(seed: int) -> list:
    """Only the examiner resolves text to the true temporal and spatial operators."""
    routes = json.loads(CUES.read_bytes())
    styles = random.Random(f'text40/{seed}').sample(range(12),9)
    result = []
    for j,(target,_,_) in zip(styles,env.curriculum(seed),strict=True):
        k = env.AXES.index(target)
        text = routes['phrases'][k][j]
        lookup = {mode:tuple(pred[k][j]) for mode,pred in routes['routes'].items()}
        require(lookup['direct']==lookup['online'],'different semantic memories')
        result.append((target,(text,),lookup))
    require(len(set(r[1] for r in result))==9,'ambiguous instruction')
    return result


def grade(engine,history: list,target: tuple,pair: list) -> int:
    t,s = target
    raw = judge.read(engine,history,0)
    if t:
        raw = raw-judge.read(engine,history,t)
    scores = OPS[s,pair]@raw
    return int(scores[1]>scores[0] or (scores[1]==scores[0] and pair[1]<pair[0]))


def game(seed: int,n: int,task: tuple,style: int,review: bool,learner: Change,engine,
         saved: dict | None,callback) -> dict:
    target,key,routes = task
    query = routes['online']
    b,delay = env.beginning(18000000+seed,n,None)
    ring = SnapshotRing(learner.direct)
    rng = random.Random(652000000+100*seed+n)
    seen = np.zeros(100,int)
    events = []
    while not b.game_over:
        depth = len(b.move_history)
        if depth<=48 and depth%4==0:
            ring.push(b,delay)
        if depth in env.TIMES:
            k = env.TIMES.index(depth)
            old = saved['events'][k] if saved else None
            points = env.menu(b,random.Random(675000000+1000*seed+n*10+k),16)
            tic = perf_counter_ns()
            x = menu(ring,query,points)
            ij,act,buy,gain = learner.choose(x,key if review else None)
            decision = perf_counter_ns()-tic
            pair = [points[i] for i in ij]
            if old:
                require(points==old['points'] and ij==old['ij'] and act==old['act']
                        and buy==old['buy'] and abs(gain-old['gain'])<1.e-8,'action replay')
            b.play(pair[act])
            delay.push(pair[act])
            bit,step = None,None
            teaching,fit,calls = 0,0,0
            if review or buy:
                tic = perf_counter_ns()
                bit = old['bit'] if old else grade(engine,b.move_history[:-1],target,pair)
                teaching = perf_counter_ns()-tic
                calls = 1+int(target[0]!=0)
                if buy:
                    d = x[ij[1]]-x[ij[0]]
                    tic = perf_counter_ns()
                    step = learner.update(d,bit)
                    fit = perf_counter_ns()-tic
                    callback('paid',d,bit)
            if old:
                require(bit==old['bit'] and (old['change'] is None)==(not buy) and
                        old['calls']==calls,'unpaid receipt or wrong cost')
                if buy:
                    np.testing.assert_allclose(step[:2],old['change'][:2],atol=1.e-8,rtol=0.)
            events.append(dict(points=points,ij=ij,act=act,buy=buy,gain=gain,bit=bit,calls=calls,
                               change=step,ns=[decision,teaching,fit]))
        else:
            p = env.prism_engine.old.filler(b,style,rng,seen)
            b.play(p)
            delay.push(p)
        require(len(b.move_history)<425,'unfinished game')
    require(len(events)==8 and b.move_history[-2:]==[100,100],'game end')
    if saved:
        require(saved['history']==b.move_history and review==saved['review'] and
                style==saved['style'],'game replay')
    return dict(history=b.move_history,review=review,style=style,events=events)


def rollout(seed: int,mode: str,engine=None,saved: dict | None=None,
            direct: bool=False,observer=None) -> dict:
    learner = Change(mode,direct)
    tasks = syllabus(seed)
    rng = random.Random(f'change40/{seed}')
    games,rows = [],[]

    def notify(phase,*args):
        if observer:
            observer(i,phase,learner,*args)

    def play(k,style,review):
        j = len(games)
        prior = saved['games'][j] if saved else None
        games.append(game(seed,j,tasks[k],style,review,learner,engine,prior,notify))

    for i,(_,key,_) in enumerate(tasks):
        learner.begin(key)
        notify('begin')
        for style in rng.sample(range(3),2):
            play(i,style,False)
        paid = len(learner.cards)
        margin = learner.seal()
        rows.append(dict(paid=paid,margin=margin,weights=learner.w.tolist()))
        if saved:
            row = saved['lessons'][i]
            np.testing.assert_allclose(row['weights'],learner.w,atol=1.e-8,rtol=0.)
            require(row['paid']==paid and abs(row['margin']-margin)<1.e-8,'lesson replay')
        notify('end')
        if i%3==2:
            play(i//3,rng.randrange(3),True)
    return dict(games=games,lessons=rows,peak=learner.peak,end=learner.memory())


def worker(job: tuple) -> int:
    seed,keys,replay = job
    old = run.load(seed,keys,DIR) if replay else None
    ctx = nullcontext() if replay else env.SayuriGTPClient(
        *env.discover_sayuri_paths(),board_size=10,threads=1,playouts=1)
    with ctx as engine:
        arms = {m:rollout(seed,m,engine,old[m] if old else None) for m in ARMS}
    for m in ('weights','solo'):
        for a,b in zip(arms['bank']['games'][:2],arms[m]['games'][:2],strict=True):
            require(a['history']==b['history'],'first lesson mismatch')
            for x,y in zip(a['events'],b['events'],strict=True):
                require(all(x[k]==y[k] for k in ('points','ij','act','buy','bit')),'initial action')
    if not replay:
        require(keys==inputs(),'changed inputs')
        with (DIR/f'{seed}.json').open('x') as f:
            json.dump(dict(seed=seed,inputs=keys,arms=arms),f,separators=(',',':'),allow_nan=False)
    return seed


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--replay',action='store_true')
    parser.add_argument('--jobs',type=int,choices=range(1,7),default=4)
    args = parser.parse_args()
    DIR.mkdir(exist_ok=True)
    keys = inputs()
    jobs = []
    for s in SEEDS:
        syllabus(s)
        if not args.replay and (DIR/f'{s}.json').exists():
            run.load(s,keys,DIR)
        else:
            jobs.append((s,keys,args.replay))
    with ProcessPoolExecutor(args.jobs) as pool:
        for n in pool.map(worker,jobs):
            print(n,flush=True)
