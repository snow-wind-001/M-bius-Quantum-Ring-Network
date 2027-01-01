"""E41B. Personal shorthand through paid comparisons on fresh legal positions."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
import random
from time import perf_counter_ns

import numpy as np

from experiments import inlet40_change as base
from mqr.studies.strait41_alias import ARMS, Lexicon, menu, require

env = base.env
SEEDS = tuple(range(41101,41119))
DIR = env.DATA/'strait41_alias_games'


def sources() -> dict:
    gate = json.loads((env.DATA/'strait41_score.json').read_bytes())['gates']
    require(not gate['full'] and not gate['static'], 'this branch requires both dense gates to fail')
    return {**base.inputs(), **env.lock(('analysis/strait41_alias_plan.md',
        'analysis/strait41_alias_method.md','analysis/results/strait41_score.json',
        'mqr/studies/strait41_alias.py','experiments/strait41_alias.py'))}


def tasks(seed: int) -> list:
    """Return truth and visible (type, nickname, natural-language cue) separately."""
    axis = seed%2
    labels = random.Random(f'alias/{seed}').sample(('青','橙','紫'),3)
    return [(target,(axis,labels[target[axis]],words[1-axis]))
            for target,words,_ in env.curriculum(seed)]


def game(seed: int, n: int, idx: int, task: tuple, style: int, review: bool, student: Lexicon,
         text: dict, engine, saved: dict | None, observe) -> dict:
    target,(axis,_,cue) = task
    explicit = text[cue]
    board,delay = env.beginning(19000000+seed,n,None)
    ring = base.SnapshotRing(student.direct)
    opts = random.Random(901000000+seed*100+n)
    history = np.zeros(100,int)
    events = []
    while not board.game_over:
        depth = len(board.move_history)
        if depth <= 48 and depth%4 == 0:
            ring.push(board,delay)
        if depth in env.TIMES:
            k = env.TIMES.index(depth)
            old = saved['events'][k] if saved else None
            pts = env.menu(board,random.Random(911000000+seed*1000+n*10+k),16)
            start = perf_counter_ns()
            x = menu(ring,axis,explicit,pts)
            ij,act,buy,gain = student.choose(x,pts,idx if review else None)
            choice = perf_counter_ns()-start
            pair = [pts[i] for i in ij]
            if old:
                require(pts==old['points'] and ij==old['ij'] and act==old['act']
                        and buy==old['buy'] and abs(gain-old['gain']) < 1.e-8,'action replay')
            board.play(pair[act])
            delay.push(pair[act])
            bit,step = None,None
            teach,train,calls = 0,0,0
            if review or buy:
                start = perf_counter_ns()
                bit = old['bit'] if old else base.grade(engine,board.move_history[:-1],target,pair)
                teach = perf_counter_ns()-start
                calls = 1+int(target[0]!=0)
                if buy:
                    d = x[ij[1]]-x[ij[0]]
                    start = perf_counter_ns()
                    step = student.update(d,bit)
                    train = perf_counter_ns()-start
                    observe('paid',d,bit)
            if old:
                require(old['bit']==bit and bool(old['change'])==buy and old['calls']==calls,
                        'billing replay')
                if buy:
                    np.testing.assert_allclose(step,old['change'],atol=1.e-8,rtol=0.)
            events.append(dict(points=pts,ij=ij,act=act,buy=buy,gain=gain,bit=bit,
                               calls=calls,change=step,ns=[choice,teach,train]))
        else:
            pos = env.prism_engine.old.filler(board,style,opts,history)
            board.play(pos)
            delay.push(pos)
        require(len(board.move_history)<425,'unfinished')
    require(len(events)==8 and board.move_history[-2:]==[100,100], 'terminal')
    if saved:
        require(saved['history']==board.move_history and review==saved['review']
                and saved['style']==style and saved['idx']==idx,'trajectory replay')
    return dict(history=board.move_history,idx=idx,style=style,review=review,events=events)


def rollout(seed: int, mode: str, engine=None, saved: dict | None = None,
            direct: bool = False, observer=None) -> dict:
    student = Lexicon(mode,direct)
    lessons = tasks(seed)
    text = env.lang.load()
    rng = random.Random(f'class41/{seed}')
    rows,games = [],[]

    def observe(phase,*args):
        if observer:
            observer(i,phase,student,*args)

    def play(k,style,review):
        n = len(games)
        old = saved['games'][n] if saved else None
        games.append(game(seed,n,k,lessons[k],style,review,student,text,engine,old,observe))

    for i,(_,(_,label,_)) in enumerate(lessons):
        student.begin(label)
        observe('begin')
        for style in rng.sample(range(3),2):
            play(i,style,False)
        paid = len(student.cards)
        require(student.count==16 and (paid==5 if mode=='five' else 1<=paid<=8),'budget')
        student.seal()
        weights = student.recall(i)
        row = dict(paid=paid,weights=weights.tolist(),margin=float(student.read(i)[6]))
        if saved:
            other = saved['lessons'][i]
            require(paid==other['paid'] and abs(row['margin']-other['margin'])<1.e-9,'ledger')
            np.testing.assert_allclose(weights,other['weights'],atol=1.e-9,rtol=0.)
        rows.append(row)
        observe('end')
        if i%3==2:
            play(i//3,rng.randrange(3),True)
    return dict(games=games,lessons=rows,peak=student.peak,end=student.memory())


def worker(job: tuple) -> int:
    seed,keys,replay = job
    logs = base.run.load(seed,keys,DIR) if replay else None
    ctx = nullcontext() if replay else env.SayuriGTPClient(
        *env.discover_sayuri_paths(),board_size=10,threads=1,playouts=1)
    with ctx as e:
        arms = {a:rollout(seed,a,e,logs[a] if logs else None) for a in ARMS}
    for a,b in zip(arms['bank']['games'][:6],arms['solo']['games'][:6],strict=True):
        require(a['history']==b['history'],'different unseen nickname behavior')
        for x,y in zip(a['events'],b['events'],strict=True):
            require(all(x[k]==y[k] for k in ('points','ij','act','buy','bit')),'first encounter')
    if not replay:
        require(keys==sources(),'changed code')
        with (DIR/f'{seed}.json').open('x') as f:
            json.dump(dict(seed=seed,inputs=keys,arms=arms),f,allow_nan=False,separators=(',',':'))
    return seed


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--jobs',type=int,choices=range(1,7),default=5)
    cli.add_argument('--replay',action='store_true')
    args = cli.parse_args()
    keys = sources()
    DIR.mkdir(exist_ok=True)
    todo = []
    for seed in SEEDS:
        if not args.replay and (DIR/f'{seed}.json').exists():
            base.run.load(seed,keys,DIR)
        else:
            todo.append((seed,keys,args.replay))
    with ProcessPoolExecutor(args.jobs) as pool:
        for s in pool.map(worker,todo):
            print(s,flush=True)
