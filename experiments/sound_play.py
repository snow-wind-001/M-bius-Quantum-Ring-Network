"""E18: no reset probes. Only the two legal options that actually arise may be judged."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
import json
import random
from time import perf_counter

import numpy as np

from experiments.keel_play import ROOT, REQUESTS, WORDS, language, closest, questions, menu
from mqr.go import GoBoard
from mqr.studies.sound_agent import MODES, Navigator

SEEDS = tuple(range(18201,18233))
SHIFTS = ('amber','basil','copper','drum','elm','forest','glow','honey')
PLAN = ROOT/'analysis/sound_plan.md'
DATA = ROOT/'analysis/results'
OUT = DATA/'sound_play.json'


@dataclass(frozen=True)
class Trial:
    key: tuple
    lag: int
    sign: int

    def action(self, history: list[int], pair: tuple) -> int:
        return closest(history,pair,self.lag)^self.sign


def course(seed: int, domain: str) -> tuple:
    """Private variables and schedules never enter the deployed student."""
    rng = random.Random(seed+18000700)
    roots = rng.sample(range(8),8)
    shifts = rng.sample(range(8),8)
    irregular = [[rng.randrange(8) for _ in range(8)] for _ in range(8)]
    texts = [rng.sample([s for pair in REQUESTS[k:k+4] for s in pair],8) for k in range(0,12,4)]
    signs = {s:j for pair in REQUESTS for j,s in enumerate(pair)}
    if domain not in ('cyclic','irregular','mixed'):
        raise ValueError('Unknown teaching environment')
    sharing = set(random.Random(seed+18880000).sample(range(8),4)) if domain=='mixed' else set()

    def block(group: int, delta: int, op: int | None, offset: int) -> list:
        tasks = []
        for i,root in enumerate(WORDS):
            text = texts[group][(i+delta)%8]
            j = 0 if op is None else op+(i+offset)%4
            lag = roots[i] if op is None else ((roots[i]+shifts[j])%8
                    if domain=='cyclic' or j in sharing else irregular[i][j])
            tasks.append(Trial((text,root,'' if op is None else SHIFTS[j]),lag,signs[text]))
        return tasks

    stages = [block(0,0,None,0),block(0,1,None,0),block(0,2,0,0),block(0,3,0,1),
              block(0,4,4,0),block(0,5,4,1),block(1,1,0,2),block(2,2,4,2),
              block(0,0,None,0),block(0,6,0,3)]
    test = block(0,7,4,3)
    if len({t.key for tasks in [*stages[:8],stages[9],test] for t in tasks})!=80:
        raise ArithmeticError('Course overlap')
    order = [[k for _ in range(16) for k in rng.sample(range(8),8)] for tasks in stages]
    return stages,order,test


class Exam:
    def __init__(self, seed: int):
        self.clean = np.array([values for _,_,values in questions(seed)])
        self.votes = np.stack([self.clean,1-self.clean],axis=-1).reshape(32,16)

    def rate(self, pupil: Navigator, t: Trial) -> float:
        pred = self.votes[:,:2*pupil.width]@pupil.belief(t.key)>.5+1.e-12
        return float((pred==(self.clean[:,t.lag]^t.sign)).mean())


def play(seed: int, domain: str, mode: str, lang: dict, panel: Exam, quota: int = 0,
         *, student=None) -> dict:
    p = Navigator(lang.__getitem__,mode,quota=quota,phase=seed%1280) if student is None else student
    stages,orders,test = course(seed,domain)
    rng = random.Random(seed*180031)
    noise = [rng.random()<.06 for _ in range(1280)]
    n = 0
    games,records,score,old,updates,drafts = [],[],[],[],[],[]
    tape = bytearray()
    teacher,timing = 0,0.
    def evaluate(tasks):
        return [panel.rate(p,t) for t in tasks]

    score.append(evaluate(test))
    for z,(tasks,order) in enumerate(zip(stages,orders)):
        entry = evaluate(tasks)
        n80 = [0 if a>=.8 else None for a in entry]
        global80 = n80.copy()
        start = p.paid
        cost = [0]*8
        actions,buys = [],[]
        for j in order:
            task = tasks[j]
            if n%32==0:
                board = GoBoard(10)
                p.clear_board()
                for _ in range(8):
                    a = menu(board,random.Random(seed*1000000+n*200+len(board.move_history)),1)[0]
                    board.play(a)
                    p.observe(a)
                captures = 0
            offset = seed*1000000+n*200+60
            pair = tuple(menu(board,random.Random(offset),2))
            t = perf_counter()
            o = p.offer(*task.key,pair)
            timing += perf_counter()-t
            y = task.action(board.move_history,pair)
            ok = o.choice==y
            a = pair[o.choice]
            captures += board.play(a).captures
            b = menu(board,random.Random(offset+1),1)[0]
            captures += board.play(b).captures
            t = perf_counter()
            p.observe(a)
            p.observe(b)
            p.settle(bool(ok^noise[n]) if o.buy else None)
            timing += perf_counter()-t
            buys.append(int(o.buy))
            actions.append(int(ok))
            tape.extend([*pair,a,b,int(ok),int(o.buy),int(noise[n])])
            teacher += int(o.buy and noise[n])
            cost[j] += int(o.buy)
            n += 1
            if n%32==0:
                board.play(100)
                board.play(100)
                if not board.game_over or len(board.move_history)!=74:
                    raise ArithmeticError('Did not finish')
                games.append([board.score()['margin_black'],captures])
            if n%32==0:
                for i,v in enumerate(evaluate(tasks)):
                    if n80[i] is None and v>=.8:
                        n80[i],global80[i] = cost[i],p.paid-start
        score.append(evaluate(test))
        old.append(evaluate(stages[0]))
        updates.append([len(p.book),len(p.address),len(p.shifts),len(p.polarity),
                        len(p.changes),p.conflicts])
        drafts.append(dict(p.address))
        records.append(dict(entry=entry,exit=evaluate(tasks),n80=n80,paid_to_threshold=global80,cost=cost,
                            hits=''.join(map(str,actions)),buys=''.join(map(str,buys)),
                            proposed=[p.book[t.key].hint for t in tasks],
                            sealed=[p.book[t.key].saved for t in tasks]))
    if p.moves!=1280 or p.pending or (mode=='scheduled' and p.paid!=quota):
        raise ArithmeticError('Incomplete ledger')
    return dict(paid=p.paid,errors=teacher,ms=1000*timing,stages=records,hold=score,old=old,
                games=games,trace=sha256(tape).hexdigest(),updates=updates,drafts=drafts,
                commits=p.changes if mode=='shared' else [],score_bytes=sum(a.wins.nbytes for a in p.book.values()))


def stream(args: tuple) -> tuple:
    seed,domain = args
    lang,panel = language(),Exam(seed)
    data = {}
    for mode in MODES:
        data[mode] = play(seed,domain,mode,lang,panel,data['shared']['paid'] if data else 0)
    if data['queue']['trace']!=data['shared']['trace']:
        raise ArithmeticError('Matched queue mismatch')
    return seed,domain,data


def experiment(workers: int = 4, *, keep: bool = False) -> dict:
    data = dict(plan=sha256(PLAN.read_bytes()).hexdigest(),cyclic={},irregular={})
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for seed,domain,row in pool.map(stream,[(s,d) for d in ('cyclic','irregular') for s in SEEDS]):
            data[domain][str(seed)] = row
            if seed%8==0:
                print(domain,seed,flush=True)
            if keep and seed==SEEDS[-1]:
                OUT.write_text(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n')
    return data


if __name__=='__main__':
    experiment(keep=True)
