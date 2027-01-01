"""E42B. Paid feedback from a real engine after a committed legal move. No exam inputs."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
import random
from time import perf_counter_ns

import numpy as np
import torch

from experiments import strait41_alias as parent
from experiments.crossing42_predict import Predictor, fit
from mqr.studies.crossing42_student import ARMS, Student, require

env, base = parent.env, parent.base
SEEDS = tuple(range(42101,42119))
DIR = env.DATA/'crossing42_games'


def sources() -> dict:
    files = ('analysis/crossing42_stream_plan.md','mqr/studies/crossing42_student.py',
             'experiments/crossing42_run.py','experiments/crossing42_predict.py',
             'analysis/results/crossing42_fit_rank.json','experiments/strait41_alias.py',
             'mqr/studies/strait41_alias.py','mqr/studies/cove_student.py')
    return {**base.inputs(),**env.lock(files),**fit.inputs('rank')}


def tasks(seed: int) -> list:
    """New independent signs, invisible even on repeated names and course boundaries."""
    rng = random.Random(f'side42/{seed}')
    return [((*q,rng.choice((1,-1))),visible) for q,visible in parent.tasks(seed)]


def judge(engine, history: list, task: tuple, pair: list) -> int:
    t,s,sign = task
    raw = base.judge.read(engine,history,0)
    if t:
        raw -= base.judge.read(engine,history,t)
    scores = sign*(base.OPS[s,pair]@raw)
    return int(scores[1]>scores[0] or (scores[1]==scores[0] and pair[1]<pair[0]))


def play(seed: int, number: int, idx: int, task: tuple, style: int, review: bool,
         student: Student, cues: dict, model, engine, saved: dict | None, observe) -> dict:
    truth,(axis,_,cue) = task
    explicit = cues[cue]
    board,_ = env.beginning(20000000+seed,number,None)
    opts = random.Random(420010000+seed*100+number)
    visits = np.zeros(100,int)
    events = []
    while not board.game_over:
        depth = len(board.move_history)
        if depth in env.TIMES:
            k = env.TIMES.index(depth)
            old = saved['events'][k] if saved else None
            points = env.menu(board,random.Random(421100000+seed*1000+number*10+k),16)
            t0 = perf_counter_ns()
            if model is not None:
                x = model.menu(board.move_history,axis,explicit,points)
                if old:
                    np.testing.assert_array_equal(old['x'],x)
            else:
                x = np.asarray(old['x'],float)
            tm = perf_counter_ns()
            ij,act,buy,info = student.choose(x,points,idx if review else None)
            t1 = perf_counter_ns()
            pair = [points[a] for a in ij]
            if old:
                require(old['points']==points and old['ij']==ij and old['act']==act
                        and old['buy']==buy and abs(info-old['gain'])<1.e-9,'different action')
            board.play(pair[act])
            bit = step = None
            guide = train = calls = 0
            if buy or review:
                start = perf_counter_ns()
                bit = old['bit'] if old else judge(engine,board.move_history[:-1],truth,pair)
                guide = perf_counter_ns()-start
                calls = 1+int(truth[0]!=0)
                if buy:
                    delta = x[ij[1]]-x[ij[0]]
                    start = perf_counter_ns()
                    step = student.update(delta,bit)
                    train = perf_counter_ns()-start
                    observe('paid',delta,bit,int(pair[1]<pair[0]))
            if old:
                require(old['bit']==bit and old['calls']==calls and (old['change'] is not None)==buy,
                        'different bill')
                if buy:
                    np.testing.assert_allclose(step,old['change'],atol=1.e-10,rtol=0.)
            events.append(dict(points=points,ij=ij,act=act,buy=buy,gain=info,x=x.tolist(),
                               bit=bit,calls=calls,change=step,ns=[t1-t0,guide,train],field_ns=tm-t0))
        else:
            board.play(env.prism_engine.old.filler(board,style,opts,visits))
        require(len(board.move_history)<425,'unfinished')
    require(len(events)==8 and board.move_history[-2:]==[100,100],'terminal')
    if saved:
        require(saved['history']==board.move_history and review==saved['review']
                and style==saved['style'] and idx==saved['idx'],'trajectory')
    return dict(history=board.move_history,idx=idx,style=style,review=review,events=events)


def rollout(seed: int, arm: str, model=None, engine=None, saved: dict | None=None,
            direct: bool=False, observer=None) -> dict:
    student = Student(arm,direct)
    lessons = tasks(seed)
    cues = env.lang.load()
    rng = random.Random(f'stream42/{seed}')
    rows,games = [],[]

    def observe(phase,*args):
        if observer:
            observer(i,phase,student,*args)

    def game(idx,style,review):
        n = len(games)
        old = saved['games'][n] if saved else None
        games.append(play(seed,n,idx,lessons[idx],style,review,student,cues,model,engine,old,observe))

    for i,(_,(_,key,_)) in enumerate(lessons):
        student.begin(key)
        observe('begin')
        for style in rng.sample(range(3),2):
            game(i,style,False)
        paid = len(student.cards)
        require(student.count==16 and (paid==5 if arm=='five' else 1<=paid<=8),'budget')
        post = student.post.tolist()
        student.seal()
        weights = student.recall(i)
        if saved:
            row = saved['lessons'][i]
            require(row['paid']==paid and abs(row['margin']-student.read(i)[9])<1.e-9,'bill')
            np.testing.assert_allclose(weights,row['weights'],atol=1.e-9,rtol=0.)
            np.testing.assert_allclose(post,row['post'],atol=1.e-9,rtol=0.)
        rows.append(dict(weights=weights.tolist(),post=post,paid=paid,margin=float(student.read(i)[9])))
        observe('end')
        if i%3==2:
            game(i//3,rng.randrange(3),True)
    guard = dict(checks=student.checked,clips=student.clips,ratio=student.minimum,
                 reversed=student.reversed)
    if saved:
        for k,v in guard.items():
            require(abs(saved['guard'][k]-v)<1.e-7,'constraint replay')
    return dict(games=games,lessons=rows,peak=student.peak,end=student.memory(),guard=guard)


def worker(job: tuple) -> int:
    seed,keys,replay = job
    model = Predictor('rank')
    logs = base.run.load(seed,keys,DIR) if replay else None
    ctx = nullcontext() if replay else env.SayuriGTPClient(
        *env.discover_sayuri_paths(),board_size=10,threads=1,playouts=1)
    with ctx as e:
        arms = {arm:rollout(seed,arm,model,e,logs[arm] if logs else None) for arm in ARMS}
    for a,b in zip(arms['bank']['games'][:6],arms['solo']['games'][:6],strict=True):
        require(a['history']==b['history'],'different first three lessons')
        for x,y in zip(a['events'],b['events'],strict=True):
            require(all(x[k]==y[k] for k in ('x','points','ij','act','buy','bit')),'first three')
    if not replay:
        require(keys==sources(),'changed code')
        with (DIR/f'{seed}.json').open('x') as f:
            json.dump(dict(seed=seed,inputs=keys,arms=arms),f,allow_nan=False,separators=(',',':'))
    return seed


def main() -> None:
    cli = argparse.ArgumentParser()
    cli.add_argument('--jobs',type=int,choices=range(1,7),default=3)
    cli.add_argument('--replay',action='store_true')
    args = cli.parse_args()
    torch.set_num_threads(1)
    DIR.mkdir(exist_ok=True)
    keys = sources()
    todo = []
    for seed in SEEDS:
        if not args.replay and (DIR/f'{seed}.json').exists():
            base.run.load(seed,keys,DIR)
        else:
            todo.append((seed,keys,args.replay))
    with ProcessPoolExecutor(args.jobs) as pool:
        for seed in pool.map(worker,todo):
            print(seed,flush=True)


if __name__=='__main__':
    main()
