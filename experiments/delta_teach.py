"""Paid diagnostic questions alternate with unpriced, environment-chosen decisions."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
import random
from time import perf_counter

import numpy as np

from analysis.sail_summary import paired
from experiments.delta_study import DATA, ROOT, KEYS, KINDS, TEXT, Check, digest, language, prepare, school
from experiments.keel_play import menu, closest
from experiments.shore_text import PAIRS
from mqr.go import GoBoard
from mqr.studies.delta_teach import Curious, METHODS

PLAN = ROOT/'analysis/delta_teach_plan.md'
OUT = DATA/'delta_teach.json'
SEEDS = range(20101,20133)
ARMS = [('e19','random')]+[(r,m) for r in ('guard','soft') for m in METHODS]+[
    ('novel','active'),('novel','contrast')]


def lesson(p: Curious, panel: Check, seed: int, j: int, name: str, target: np.ndarray,
           method: str) -> dict:
    base = seed*100000+50000+j*1000
    board = GoBoard(10)
    p.clear_board()
    rng = random.Random(base)
    for _ in range(8):
        q = menu(board,rng,1)[0]
        board.play(q)
        p.observe(q)
    paid = p.paid
    trace = bytearray()
    tests = []
    study = []
    counts = []
    ms = 0.
    state = perf_counter()
    p.activate(name,panel.keys[name])
    ms += perf_counter()-state
    examine = lambda:float(panel.panel(p,[name],[target]).mean())
    scores = [examine()]
    for t in range(32):
        if t%16==0:
            rows = [rng.sample(range(8),8),rng.sample(range(8),8)]
        buy = t%2==0
        flag = rng.randrange(2)
        noise = rng.random()<.06
        points = menu(board,random.Random(base+2*t+1),12 if buy and method!='random' else 2)
        state = perf_counter()
        ask = p.ask(name,panel.keys[name],rows[t%2][(t%16)//2],panel.margin[PAIRS[0][flag]]<0,
                    points,method if buy else 'random',feedback=buy)
        ms += perf_counter()-state
        truth = closest(board.move_history,ask.pair,int(target[ask.index]))^flag
        ok = ask.offer.choice==truth
        move = ask.pair[ask.offer.choice]
        board.play(move)
        reply = menu(board,random.Random(base+2*t+2),1)[0]
        board.play(reply)
        state = perf_counter()
        p.observe(move)
        p.observe(reply)
        p.settle(bool(ok^noise) if buy else None)
        ms += perf_counter()-state
        if buy:
            scores.append(examine())
            study.append(ok)
            counts.append(ask.hypotheses)
        else:
            tests.append(ok)
        trace.extend([ask.index,*ask.pair,flag,int(buy),move,reply,int(ok),int(noise)])
    board.play(100)
    board.play(100)
    if not board.game_over or len(board.move_history)!=74 or p.paid-paid!=16:
        raise ArithmeticError('Incomplete episode')
    return dict(exam=scores,online=float(np.mean(tests)),asked=float(np.mean(study)),
                n80=next((i for i,f in enumerate(scores) if f>=.80),17),
                sustain=next((i for i in range(17) if min(scores[i:])>=.80),17),
                missing=int(scores[-1]<.8),end=scores[-1],gate=int(name in p.admitted),
                ms=ms*1.e3,comparisons=sum(counts),margin=board.score()['margin_black'],
                trace=sha256(trace).hexdigest())


def run(seed: int) -> tuple:
    panel = language(seed)
    words,maps,kinds = school(seed)
    parent,_ = prepare(seed,panel,words,maps)
    outcomes = {}
    for rule,method in ARMS:
        p = Curious(rule)
        p.__dict__.update(deepcopy(parent.__dict__))
        p.rule = rule
        old = panel.panel(p,words[:4],maps[:4])
        sequence = []
        for j,k in enumerate(kinds,4):
            t = lesson(p,panel,seed,j,words[j],maps[j],method)
            if not np.array_equal(old,panel.panel(p,words[:4],maps[:4])):
                raise ArithmeticError('Old answers changed')
            sequence.append(dict(kind=k,**t))
        outcomes[rule+'_'+method] = dict(lessons=sequence,old=float(old.mean()),total=p.paid,
                                         size=sum(p.payload().values()))
    return seed,outcomes


def summarize(rows: dict) -> dict:
    report = {}
    for domain in KINDS+('all',):
        arms = {}
        for arm in next(iter(rows.values())):
            groups = [[t for t in record[arm]['lessons'] if domain=='all' or t['kind']==domain]
                      for record in rows.values()]
            arms[arm] = {k:np.array([np.mean([x[k] for x in g]) for g in groups]) for k in (
                'online','asked','n80','sustain','missing','end','gate','ms','comparisons','margin')}
        means = {arm:{k:np.mean(v) for k,v in vals.items()} for arm,vals in arms.items()}
        diffs = {arm:{k:paired(arms['guard_active'][k]-v) for k,v in vals.items()}
                 for arm,vals in arms.items() if arm!='guard_active'}
        report[domain] = dict(mean=means,delta=diffs)
    return report


def main() -> None:
    rows = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for s,v in pool.map(run,SEEDS):
            rows[s] = v
            print(s,flush=True)
    OUT.write_text(json.dumps(dict(plan=digest(PLAN),inputs=[digest(TEXT),digest(KEYS)],
                                   rows=rows,summary=summarize(rows)),
                              allow_nan=False,separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
