"""End-to-end adaptive purchases with fully charged initial lessons and cold controls."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import random
from time import perf_counter

import numpy as np

from analysis.sail_summary import paired
from experiments.delta_study import DATA, ROOT, KEYS, TEXT, Check, digest, language
from experiments.keel_play import menu, closest
from experiments.shore_chain import school as chain
from experiments.shore_text import PAIRS
from mqr.go import GoBoard
from mqr.studies.delta_teach import Curious
from mqr.studies.delta_focus import Focus, finished

PLAN = ROOT/'analysis/delta_stream_plan.md'
OUT = DATA/'delta_stream.json'
SEEDS = range(20201,20233)
KINDS = ('reuse','new','mixed')
ARMS = ('novel','soft','guard','focus','cold_soft','cold_focus')


def school(seed: int, env: str) -> tuple:
    names,targets = chain(seed,'reuse')
    kinds = ['base']*4+['reuse']*16
    rng = random.Random(seed*99007)
    if env=='mixed':
        for j in range(4,20,4):
            x,y = rng.sample(range(j,j+4),2)
            kinds[x],kinds[y] = 'perm','iid'
            targets[x] = np.array(rng.sample(range(8),8))
            targets[y] = np.array(rng.choices(range(8),k=8))
    elif env=='new':
        for j in range(4,20):
            targets[j] = np.array(rng.sample(range(8),8))
            kinds[j] = 'perm'
    elif env!='reuse':
        raise ValueError('Unknown environment')
    return names,targets,kinds


def lesson(p: Curious, panel: Check, j: int, name: str, target: np.ndarray, seed: int) -> dict:
    base = seed*1000000 + j*5000
    start = perf_counter()
    p.activate(name,panel.keys[name])
    elapsed = perf_counter()-start
    paid,choices,regular = p.paid,0,0
    scores = [float(panel.panel(p,[name],[target]).mean())]
    stop = finished(p.read(name))
    trace = bytearray()
    marks = []
    for game in range(2):
        board = GoBoard(10)
        p.clear_board()
        rng = random.Random(base+game*500)
        for _ in range(8):
            v = menu(board,rng,1)[0]
            board.play(v)
            p.observe(v)
        for t in range(32):
            if t%16==0:
                rows = [rng.sample(range(8),8),rng.sample(range(8),8)]
            buy = t%2==0 and not stop
            reverse = rng.randrange(2)
            noise = rng.random()<.06
            points = menu(board,random.Random(base+game*500+2*t+1),12 if buy else 2)
            start = perf_counter()
            ask = p.ask(name,panel.keys[name],rows[t%2][(t%16)//2],panel.margin[PAIRS[0][reverse]]<0,
                        points,'active' if buy else 'random',feedback=buy)
            elapsed += perf_counter()-start
            right = closest(board.move_history,ask.pair,int(target[ask.index]))^reverse
            ok = ask.offer.choice==right
            move = ask.pair[ask.offer.choice]
            board.play(move)
            reply = menu(board,random.Random(base+game*500+2*t+2),1)[0]
            board.play(reply)
            start = perf_counter()
            p.observe(move)
            p.observe(reply)
            p.settle(bool(ok^noise) if buy else None)
            if buy:
                stop = finished(p.read(name))
            elapsed += perf_counter()-start
            if buy:
                scores.append(float(panel.panel(p,[name],[target]).mean()))
            if t%2==1:
                regular += ok
            choices += ask.hypotheses
            trace.extend([reverse,ask.index,*ask.pair,move,reply,int(buy),int(noise),int(ok)])
        board.play(100)
        board.play(100)
        if len(board.move_history)!=74 or not board.game_over:
            raise ArithmeticError('Incomplete game')
        marks.append(board.score()['margin_black'])
    if p.paid-paid!=len(scores)-1:
        raise ArithmeticError('Charge mismatch')
    return dict(exam=scores,trace=sha256(trace).hexdigest(),online=regular/32,
                paid=p.paid-paid,end=scores[-1],stop=int(stop),miss=int(max(scores)<.8),
                n80=next((i for i,v in enumerate(scores) if v>=.8),33),
                sustain=next((i for i in range(len(scores)) if min(scores[i:])>=.8),33),
                below=int(scores[-1]<.8),choices=choices,ms=1000*elapsed,margins=marks)


def run_one(panel: Check, arm: str, seed: int, env: str) -> dict:
    names,targets,kinds = school(seed,env)
    offset = 4 if arm.startswith('cold') else 0
    rule = arm.removeprefix('cold_')
    p = Focus() if rule=='focus' else Curious(rule)
    records,drift,first = [],0.,[]
    for j in range(offset,20):
        item = lesson(p,panel,j,names[j],targets[j],seed)
        check = panel.panel(p,names[offset:j+1],targets[offset:j+1])
        if first:
            drift = max(drift,float(np.max(np.asarray(first)-check[:-1])))
        first.append(check[-1])
        records.append(dict(item,kind=kinds[j]))
    new = records[-16:]
    bill = sum(q['paid'] for q in new)
    avg = {k:np.mean([v[k] for v in new]) for k in
           ('online','stop','end','n80','miss','sustain','below','choices','ms')}
    return dict(lessons=records,total=p.paid,prior=p.paid-bill,paid=bill,drift=drift,
                size=sum(p.payload().values()),**avg)


def run(seed: int) -> tuple:
    check = language(seed)
    rows = {d:{a:run_one(check,a,seed,d) for a in ARMS} for d in KINDS}
    for a in ARMS[:-2]:
        if len({tuple(v[a]['lessons'][j]['trace'] for j in range(4)) for v in rows.values()})!=1:
            raise ArithmeticError('Prefix mismatch')
    return seed,rows


def summarize(rows: dict) -> dict:
    summary = {}
    for d in KINDS:
        records = [r[d] for r in rows.values()]
        mean = {a:{k:np.mean([r[a][k] for r in records]) for k in records[0][a] if k!='lessons'}
                for a in ARMS}
        diff = {a:{k:paired([r['focus'][k]-r[a][k] for r in records]) for k in mean[a]}
                for a in ARMS if a!='focus'}
        curve = {a:[np.mean([r[a]['lessons'][j]['paid'] for r in records]) for j in range(-16,0)]
                 for a in ARMS}
        summary[d] = dict(mean=mean,delta=diff,curve=curve)
    return summary


def main() -> None:
    rows = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for s,v in pool.map(run,SEEDS):
            print(s,flush=True)
            rows[s] = v
    OUT.write_text(json.dumps(dict(plan=digest(PLAN),inputs=[digest(TEXT),digest(KEYS)],
                                   rows=rows,summary=summarize(rows)),separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    main()
