"""E39B. Natural joint instructions, hidden switches, shared monitors and independent games."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
import json
import random
from time import perf_counter_ns

import numpy as np

from experiments import sound39_run as run
from mqr.studies.keel_agent import Delay
from mqr.studies.sound39_life import POLICIES, Registry, linear
from mqr.studies.sound39_student import Pupil, SnapshotRing, menu_data, require

env,judge = run.env,run.judge
DIR = env.DATA/'sound39_life_games'
ROUTES = env.DATA/'sound39_text_routes.json'
NOISE = 4


def inputs() -> dict:
    return {**run.inputs(),**env.lock(('analysis/sound39_life_plan.md','experiments/sound39_life.py',
             'mqr/studies/sound39_life.py','analysis/results/sound39_score.json',
             'analysis/results/sound39_text_routes.json'))}


def schedule(seed: int) -> tuple:
    """Private teacher data, real language routing, and stable student identifiers."""
    r = random.Random(f'life39/{seed}')
    origin = random.Random(f'axisE38:{seed}').random()*np.pi
    tasks = run.scene.tasks(seed)[:6]
    lang = env.lang.load()
    lines = json.loads(ROUTES.read_bytes())
    prompts = []
    for j,(slot,variant) in enumerate(zip(r.sample(range(9),8),r.sample(range(8),8),strict=True)):
        center = origin+np.pi/2 if j<3 else r.random()*np.pi if j<=NOISE else origin
        angle = center + np.pi*r.randrange(2)+r.uniform(-np.pi/12,np.pi/12)
        phrase = lines['phrases'][slot][variant]
        q = tuple(lines['routes']['qwen'][slot][variant])
        key = (('lag',phrase),('space',phrase))
        lang.update(zip(key,q,strict=True))
        coeff = np.array([np.cos(angle),np.sin(angle),r.choice([-2.,2.])])
        tasks.append((env.AXES[slot],key,None,coeff))
        prompts.append([slot,variant])
    require(len(set(t[1] for t in tasks))==14,'reused key')
    return tasks,lang,prompts


def warm(seed: int, direct: bool=False) -> Pupil:
    from hashlib import sha256
    path = run.DIR/f'{seed}.json'
    cases = json.loads((env.DATA/'sound39_score.json').read_bytes())['cases']
    require(sha256(path.read_bytes()).hexdigest()==cases[str(seed)],'changed prefix')
    record = json.loads(path.read_bytes())['arms']['field']
    s = Pupil('field',direct)
    tasks,lang,_ = schedule(seed)
    for i,g in enumerate(record['games'][:14]):
        segment,index = divmod(i,7)
        k = 3*segment+index//2 if index!=6 else segment
        if index<6 and index%2==0:
            s.begin(tasks[k][1])
        run.game(seed,i,tasks[k],g['style'],index==6,s,lang,None,g,direct)
        if index<6 and index%2==1:
            s.seal()
    return s


def monitor(seed: int, idx: int, task: tuple, e, previous: list | None) -> list:
    """Eight independent boards. Fixed pairs are not selected with any model or its grade."""
    out = []
    for i,depth in enumerate(env.TIMES):
        n = 8*idx+i
        b,_ = env.beginning(19000000+seed,n,None)
        rng = random.Random(799000000+seed*100+n)
        seen = np.zeros(100,int)
        while len(b.move_history)<depth:
            b.play(env.prism_engine.old.filler(b,(i+seed)%3,rng,seen))
        pts = env.menu(b,rng,16)
        if previous is not None:
            old = previous[i]
            require(old['points']==pts and old['history']==b.move_history,'monitor replay')
            bit = old['bit']
        elif idx==NOISE:
            bit = rng.randrange(2)
        else:
            bit = judge.grade(e,b.move_history,task,pts[:2])
        out.append(dict(history=b.move_history,points=pts,bit=bit))
    return out


def questions(rows: list, query: tuple, direct: bool) -> np.ndarray:
    group = []
    for row in rows:
        b,delay = env.GoBoard(10),Delay(8,True)
        ring = SnapshotRing(direct)
        for n,p in enumerate(row['history'],1):
            b.play(p)
            delay.push(p)
            if n>=8 and n%4==0:
                ring.push(b,delay)
        x = menu_data(ring,query,row['points'])
        group.append(x[1]-x[0])
    return np.stack(group)


def game(seed: int, n: int, task: tuple, style: int, review: bool, student: Registry, lang: dict,
         engine, prior: dict | None, direct: bool=False, visitor=None, noise: bool=False) -> dict:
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
                bit = old['bit'] if old is not None else (
                    random.Random(f'null39/{seed}/{n}/{k}').randrange(2) if noise
                    else judge.grade(engine,b.move_history[:-1],task,pair))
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


def branch(seed: int, policy: str, source: Pupil, monitors: list, e, saved: dict | None=None) -> dict:
    direct = source.book.groups[0].direct
    s = Registry(deepcopy(source),policy)
    tasks,lang,prompts = schedule(seed)
    rng = random.Random(f'life39-g/{seed}')
    rows,games = [],[]
    prefix = [s.recall(t[1]).tolist() for t in tasks[:6]]
    for j,task in enumerate(tasks[6:]):
        key = task[1]
        s.begin(key)
        path = [s.mean().tolist()]
        for style in rng.sample(range(3),2):
            i = len(games)
            prior = saved['games'][i] if saved else None
            games.append(game(seed+100000,i,task,style,False,s,lang,e,prior,direct,
                              lambda *args:path.append(s.mean().tolist()),j==NOISE))
        tic = perf_counter_ns()
        if policy in ('one','two','grow'):
            query = tuple(lang[k] for k in key)
            x = questions(monitors[j],query,direct)
            decision = s.commit(x,lambda:[r['bit'] for r in monitors[j]])
        else:
            decision = s.commit(None)
        cost = perf_counter_ns()-tic
        archive = [s.recall(t[1]).tolist() for t in tasks[:7+j]]
        require(len(path)>1,'unpaid')
        path[-1] = archive[-1]
        rows.append(dict(decision=decision,path=path,archive=archive,ns=cost))
        if saved:
            item = saved['rows'][j]
            for tag in ('choice','index','active','fees','fits','count','predictions'):
                require(item['decision'].get(tag)==decision.get(tag),'choice mismatch')
            for tag in ('path','archive'):
                np.testing.assert_allclose(item[tag],rows[-1][tag],atol=1.e-8,rtol=0.)
        if j in (2,7):
            i = len(games)
            prior = saved['games'][i] if saved else None
            games.append(game(seed+100000,i,tasks[int(j==7)],rng.randrange(3),True,s,lang,e,prior,direct))
    return dict(games=games,rows=rows,initial=prefix,prompts=prompts,peak=s.peak,end=s.memory())


def worker(job: tuple) -> int:
    seed,lock,replay = job
    path = DIR/f'{seed}.json'
    prev = json.loads(path.read_bytes()) if replay else None
    if prev:
        require(prev['inputs']==lock and prev['seed']==seed,'source mismatch')
    source = warm(seed)
    tasks,_,_ = schedule(seed)
    ctx = nullcontext() if prev else env.SayuriGTPClient(
        *env.discover_sayuri_paths(),board_size=10,threads=1,playouts=1)
    with ctx as e:
        monitors = [monitor(seed,i,t,e,prev['monitor'][i] if prev else None)
                    for i,t in enumerate(tasks[6:])]
        arms = {m:branch(seed,m,source,monitors,e,prev['arms'][m] if prev else None)
                for m in POLICIES}
    if not prev:
        require(lock==inputs(),'changed inputs')
        with path.open('x') as f:
            json.dump(dict(seed=seed,inputs=lock,arms=arms,monitor=monitors),f,
                      separators=(',',':'),allow_nan=False)
    return seed


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--replay',action='store_true')
    parser.add_argument('--jobs',type=int,choices=range(1,6),default=4)
    args = parser.parse_args()
    DIR.mkdir(exist_ok=True)
    keys = inputs()
    jobs = []
    for number in run.SEEDS:
        file = DIR/f'{number}.json'
        if not args.replay and file.exists():
            require(json.loads(file.read_bytes())['inputs']==keys,'log mismatch')
        else:
            jobs.append((number,keys,args.replay))
    with ProcessPoolExecutor(args.jobs) as pool:
        for finished in pool.map(worker,jobs):
            print(finished,flush=True)
