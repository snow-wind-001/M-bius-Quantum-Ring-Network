"""Interact with a real local Go engine after committing a response and an invoice."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import random
from time import perf_counter

import numpy as np

from analysis.sail_summary import paired
from experiments.keel_play import closest, menu
from experiments.shore_study import DATA, PAIRS, ROOT, TEXT, digest
from mqr.go import GoBoard
from mqr.sayuri import discover_sayuri_paths, SayuriGTPClient
from mqr.studies.keel_agent import Delay
from mqr.studies.estuary_engine import Course, features

PLAN = ROOT/'analysis/estuary_engine_plan.md'
OUT = DATA/'estuary_engine.json'
ARMS = ('auto','same','full','reset')
LENGTHS = (8,16,32,48)
SEEDS = range(21201,21217)


def draw(seed: int, phase: int) -> tuple:
    r = random.Random(seed)
    b,d = GoBoard(10),Delay(8)
    for _ in range(LENGTHS[phase]):
        action = menu(b,r,1)[0]
        b.play(action)
        d.push(action)
    return b,d,r


def target(engine, b: GoBoard) -> int:
    policy = engine.raw_policy(b)
    return max(b.legal_moves(include_pass=False),key=lambda a:(policy[a],-a))


def assess(job: tuple) -> tuple:
    phase,start = job
    refs = []
    with SayuriGTPClient(*discover_sayuri_paths(),board_size=10,playouts=1) as e:
        for j in range(start,start+12):
            b,_,_ = draw(999000+phase*100+j,phase)
            refs.append(target(e,b))
    return job,refs


def panels(lookup: dict) -> list:
    sets = []
    for phase in range(4):
        xs,ys = [],[]
        for j in range(48):
            board,d,r = draw(999000+phase*100+j,phase)
            ref = lookup[phase][j]
            for _ in range(8):
                pair = menu(board,r,2)
                xs.append(features(board.board,d,pair))
                near = closest([ref],pair,0)
                ys.append((near,1-near))
        sets.append((np.stack(xs),np.array(ys)))
    return sets


def score(student: Course, data: tuple) -> float:
    x,y = data
    return float(((student.panel(x)>.5)==y).mean())


def learn(seed: int, engine, test: list, history: list | None = None) -> dict:
    raw = json.loads(TEXT.read_text())['margins']
    past,rows,log = {a:[] for a in ARMS},{a:[] for a in ARMS},[]
    for phase in range(4):
        margins = np.array([raw[t] for t in PAIRS[phase]])
        pupils,checks,correct,acts = {},{},{},{}
        for a in ARMS:
            previous = past[a][-1] if phase and a in ('auto','full') else None
            pupils[a] = Course(margins,previous)
            checks[a] = [score(pupils[a],test[phase])]
            correct[a],acts[a] = 0,bytearray()
        for j in range(16):
            k = seed*1000+phase*100+j
            b,d,r = draw(k,phase)
            pair,index = menu(b,r,2),r.randrange(2)
            item = features(b.board,d,pair)
            choices = {}
            for a in ARMS:
                ask = None if a=='auto' else choices['auto'][1] if a=='same' else True
                choices[a] = pupils[a].offer(item,index,ask)
                game = b.copy()
                game.play(pair[choices[a][0]])
                game.play(menu(game,random.Random(k+910000),1)[0])
                game.play(100)
                game.play(100)
                if not game.game_over or len(game.move_history)!=LENGTHS[phase]+4:
                    raise ArithmeticError('Unfinished')
                acts[a].extend([*game.move_history,int(choices[a][1])])
            # The environment alone can see the reference. Decisions and games are already final.
            ref = target(engine,b) if history is None else history[len(log)]
            log.append(ref)
            answer = closest([ref],pair,0)^index
            for a,student in pupils.items():
                choice,buy,_ = choices[a]
                ok = bool(choice==answer)
                correct[a] += ok
                student.settle(ok if buy else None)
                if buy:
                    checks[a].append(score(student,test[phase]))
        for a,p in pupils.items():
            past[a].append(p)
            if any(score(t,test[i])!=rows[a][i]['end'] for i,t in enumerate(past[a][:-1])):
                raise ArithmeticError('Changed prior skill')
            v = checks[a]
            rows[a].append(dict(online=correct[a]/16,paid=p.paid,exam=v,step=p.step,
                                trace=sha256(acts[a]).hexdigest(),end=v[-1],miss=int(max(v)<.8),
                                n80=next((i for i,t in enumerate(v) if t>=.8),17),
                                sustain=next((i for i in range(len(v)) if min(v[i:])>=.8),17),
                                bytes=p.p.nbytes+p.w.nbytes+p.mass.nbytes))
    print(seed,flush=True)
    return dict(rows=rows,history=log)


def work(job: tuple) -> tuple:
    seed,answers = job
    with SayuriGTPClient(*discover_sayuri_paths(),board_size=10,playouts=1) as engine:
        return seed,learn(seed,engine,panels(answers))


def report(rows: dict) -> dict:
    keys = ('end','paid','online','n80','miss','sustain','bytes','step')
    vals = {a:{k:np.array([[t[k] for t in r['rows'][a]] for r in rows.values()])
               for k in keys} for a in ARMS}
    mean = {a:{k:v.mean(0).tolist() for k,v in m.items()} for a,m in vals.items()}
    delta = {a:{k:paired((vals['auto'][k]-v)[:,1:].mean(1)) for k,v in m.items()}
             for a,m in vals.items() if a!='auto'}
    return dict(mean=mean,delta=delta)


def main() -> None:
    start = perf_counter()
    inputs = [digest(p) for p in discover_sayuri_paths()]
    with ProcessPoolExecutor(max_workers=3) as pool:
        lookup = [[None]*48 for _ in range(4)]
        for (phase,j),items in pool.map(assess,[(i,n) for i in range(4) for n in range(0,48,12)]):
            lookup[phase][j:j+12] = items
            print('exam',phase,j,flush=True)
        rows = dict(pool.map(work,[(seed,lookup) for seed in SEEDS]))
    OUT.write_text(json.dumps(dict(plan=digest(PLAN),language=digest(TEXT),engine=inputs,
                                   exams=lookup,rows=rows,summary=report(rows),seconds=perf_counter()-start),
                              allow_nan=False,separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
