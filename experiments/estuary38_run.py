"""E38. Complete interactive 10x10 lessons with sealed one-bit coaching and blind reviews."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
import random
from time import perf_counter_ns

import numpy as np

from experiments import estuary38_board as judge
from mqr.studies.estuary38_student import SnapshotRing, Student, features

env = judge.env
ARMS = ('bank','solo')
DIR = env.DATA/'estuary38_games'


def inputs() -> dict:
    return {**judge.lock(),**env.lock(('mqr/studies/estuary38_student.py','experiments/estuary38_run.py',
                                      'mqr/studies/keel_agent.py','mqr/studies/arc_engine.py'))}


def game(seed: int, n: int, task: tuple, style: int, review: bool, student: Student, lang: dict,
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
            x = features(ring,query,pts)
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


def rollout(seed: int, mode: str, engine=None, saved: dict | None=None, direct: bool=False,
            observer=None, shift: str='stable') -> dict:
    student = Student(mode,direct)
    lang = env.lang.load()
    rng = random.Random(f'court38/{seed}')
    tasks = judge.syllabus(seed,shift)
    games,headers = [],[]

    def notify(phase,*args):
        if observer:
            observer(i,phase,student,*args)

    def run(index: int, style: int, review: bool):
        j = len(games)
        log = saved['games'][j] if saved is not None else None
        games.append(game(seed,j,tasks[index],style,review,student,lang,engine,log,direct,
                          lambda *args:notify('paid',*args)))

    for i,(_,words,_,_) in enumerate(tasks):
        student.begin(words)
        notify('begin')
        for style in rng.sample(range(3),2):
            run(i,style,False)
        size = len(student.cards)
        margin = student.seal()
        notify('end')
        if saved is not None:
            row = saved['lessons'][i]
            env.require(size==row['paid'] and abs(margin-row['margin'])<1.e-7,'course replay')
        headers.append(dict(paid=size,margin=margin,blocks=len(student.book.blocks)))
        if i%3==2:
            run(i//3,rng.randrange(3),True)
    return dict(games=games,lessons=headers,peak=student.peak,end=student.memory())


def load(seed: int, keys: dict, directory=DIR) -> dict:
    r = json.loads((directory/f'{seed}.json').read_bytes())
    env.require(r['inputs']==keys and r['seed']==seed,'log mismatch')
    return r['arms']


def worker(job: tuple) -> int:
    seed,keys,replay = job
    old = load(seed,keys) if replay else None
    ctx = nullcontext() if replay else env.SayuriGTPClient(
        *env.discover_sayuri_paths(),board_size=10,threads=1,playouts=1)
    with ctx as e:
        arms = {m:rollout(seed,m,e,old[m] if old else None) for m in ARMS}
    if not replay:
        env.require(keys==inputs(),'source changed')
        with (DIR/f'{seed}.json').open('x') as f:
            json.dump(dict(seed=seed,inputs=keys,arms=arms),f,allow_nan=False,separators=(',',':'))
    return seed


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--replay',action='store_true')
    parser.add_argument('--jobs',type=int,choices=range(1,5),default=3)
    args = parser.parse_args()
    DIR.mkdir(exist_ok=True)
    keys = inputs()
    todo = []
    for s in judge.SEEDS:
        if not args.replay and (DIR/f'{s}.json').exists():
            load(s,keys)
        else:
            todo.append((s,keys,args.replay))
    with ProcessPoolExecutor(args.jobs) as pool:
        for s in pool.map(worker,todo):
            print(s,flush=True)
