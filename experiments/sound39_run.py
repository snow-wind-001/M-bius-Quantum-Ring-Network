"""E39. Five active policies with their own actions, receipts and matched public seeds."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
import random

from time import perf_counter_ns

import numpy as np

from experiments import estuary38_general_board as scene
from mqr.studies.sound39_student import ARMS, Pupil, SnapshotRing, menu_data, require, RISK_PRICE

run,env = scene.base,scene.env
DIR = env.DATA/'sound39_games'
SEEDS = tuple(range(39101,39119))
judge = scene.judge


def inputs() -> dict:
    price = json.loads((env.DATA/'sound39_price.json').read_bytes())
    require(price['price']==RISK_PRICE,'price')
    return {**scene.inputs(),**env.lock((
        'mqr/studies/estuary38_general.py','mqr/studies/sound39_student.py',
        'mqr/studies/sound39_risk.py','analysis/sound39_price_plan.md',
        'analysis/results/sound39_price.json','analysis/sound39_plan.md',
        'experiments/sound39_run.py','analysis/estuary38_stats.py',
        'analysis/estuary38_score.py','analysis/sound39_stats.py'))}


def game(seed: int, n: int, task: tuple, style: int, review: bool, student: Pupil, lang: dict,
         engine, prior: dict | None, direct: bool=False, visitor=None) -> dict:
    _,words,_,_ = task
    query = tuple(lang[word] for word in words)
    b,delay = env.beginning(17000000+seed,n,None)
    ring = SnapshotRing(direct)
    rng = random.Random(612000000+100*seed+n)
    seen = np.zeros(100,int)
    events = []
    while not b.game_over:
        depth = len(b.move_history)
        if depth<=48 and depth%4==0:
            ring.push(b,delay)
        if depth in env.TIMES:
            k = env.TIMES.index(depth)
            old = prior['events'][k] if prior is not None else None
            pts = env.menu(b,random.Random(655000000+1000*seed+n*10+k),16)
            tic = perf_counter_ns()
            x = menu_data(ring,query,pts)
            ij,act,buy,gain = student.choose(x,pts,words if review else None)
            choice_time = perf_counter_ns()-tic
            pair = [pts[i] for i in ij]
            if old is not None:
                env.require(pts==old['points'] and ij==old['ij'] and act==old['act']
                            and buy==old['buy'] and abs(gain-old['gain'])<1.e-8,'action replay')
            b.play(pair[act])
            delay.push(pair[act])
            bit,change = None,None
            teacher_time,fit_time = 0,0
            if review or buy:
                tic = perf_counter_ns()
                bit = old['bit'] if old is not None else judge.grade(engine,b.move_history[:-1],task,pair)
                teacher_time = perf_counter_ns()-tic
                if buy:
                    delta = x[ij[1]]-x[ij[0]]
                    tic = perf_counter_ns()
                    change = student.update(delta,bit)
                    fit_time = perf_counter_ns()-tic
                    if visitor:
                        visitor(delta,bit,ring,pts,ij,query)
                    if old is not None:
                        np.testing.assert_allclose(change[:2],old['change'][:2],atol=1.e-8,rtol=0.)
            if old is not None:
                env.require(bit==old['bit'] and (old['change'] is None)==(not buy),'feedback leak')
            events.append(dict(points=pts,ij=ij,act=act,buy=buy,gain=gain,bit=bit,change=change,
                               ns=[choice_time,teacher_time,fit_time]))
        else:
            point = env.prism_engine.old.filler(b,style,rng,seen)
            b.play(point)
            delay.push(point)
        env.require(len(b.move_history)<425,'long game')
    env.require(len(events)==8 and b.move_history[-2:]==[100,100],'game end')
    if prior is not None:
        env.require(prior['history']==b.move_history and review==prior['review'] and
                    style==prior['style'],'game replay')
    return dict(history=b.move_history,review=review,style=style,events=events)


def rollout(seed: int,mode: str,engine=None,saved: dict | None=None,
            direct: bool=False,observer=None) -> dict:
    student = Pupil(mode,direct)
    rng = random.Random(f'court38/{seed}')
    games,rows = [],[]
    tasks = scene.tasks(seed)
    lang = env.lang.load()
    def notify(phase,*args):
        if observer:
            observer(i,phase,student,*args)
    def play(k,style,review):
        j = len(games)
        old = saved['games'][j] if saved else None
        games.append(game(seed,j,tasks[k],style,review,student,lang,engine,old,direct,
                              lambda *args:notify('paid',*args)))

    for i,(_,words,_,_) in enumerate(tasks):
        student.begin(words)
        notify('begin')
        for style in rng.sample(range(3),2):
            play(i,style,False)
        paid = len(student.cards)
        end = student.seal()
        rows.append(dict(paid=paid,margin=end,weights=student.maps[words].tolist(),confidence=float(student.p[:32].sum())))
        if saved:
            row = saved['lessons'][i]
            np.testing.assert_allclose(row['weights'],student.maps[words],atol=1.e-8,rtol=0.)
            require(row['paid']==paid and abs(row['margin']-end)<1.e-8 and
                    abs(row['confidence']-rows[-1]['confidence'])<1.e-8,'course mismatch')
        notify('end')
        if i%3==2:
            play(i//3,rng.randrange(3),True)
    return dict(games=games,lessons=rows,peak=student.peak,end=student.memory())


def worker(job: tuple) -> int:
    seed,lock,replay = job
    old = run.load(seed,lock,DIR) if replay else None
    ctx = nullcontext() if replay else env.SayuriGTPClient(
        *env.discover_sayuri_paths(),board_size=10,threads=1,playouts=1)
    with ctx as engine:
        arms = {m:rollout(seed,m,engine,old[m] if old else None) for m in ARMS}
    if not replay:
        require(lock==inputs(),'changed inputs')
        with (DIR/f'{seed}.json').open('x') as f:
            json.dump(dict(seed=seed,inputs=lock,arms=arms),f,separators=(',',':'),allow_nan=False)
    return seed


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--replay',action='store_true')
    parser.add_argument('--jobs',type=int,default=3,choices=range(1,5))
    args = parser.parse_args()
    DIR.mkdir(exist_ok=True)
    lock = inputs()
    jobs = []
    for s in SEEDS:
        if not args.replay and (DIR/f'{s}.json').exists():
            run.load(s,lock,DIR)
        else:
            jobs.append((s,lock,args.replay))
    with ProcessPoolExecutor(args.jobs) as pool:
        for s in pool.map(worker,jobs):
            print(s,flush=True)
