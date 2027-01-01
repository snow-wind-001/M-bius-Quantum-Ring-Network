"""E17. New users and paired feedback streams with noisy instruction and address changes."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import random
from time import perf_counter

import numpy as np

from experiments.keel_play import ROOT, REQUESTS, WORDS, Task, language, menu, questions
from mqr.go import GoBoard
from mqr.studies.keel_agent import distances
from mqr.studies.keel_review import Reviewer
from mqr.studies.sail_agent import Learner, WIDTHS, votes

SEEDS = range(17201,17233)
METHODS = ('soft','legacy','local','uniform','static','deep','fifo','scheduled','silent','every')
PLAN = ROOT/'analysis/sail_plan.md'
OUT = ROOT/'analysis/results/sail_play.json'


def syllabus(seed: int) -> tuple:
    r = random.Random(1700000+seed)
    lags = r.sample(range(8),8)
    texts = [r.sample([a for pair in REQUESTS[j:j+4] for a in pair],8) for j in (0,4,8)]
    sign = {a:i for pair in REQUESTS for i,a in enumerate(pair)}
    alt = lags.copy()
    changed = r.sample(range(8),4)
    flip = set(r.sample(range(8),4))
    for j,i in enumerate(changed):
        alt[i] = lags[changed[j-1]]

    def block(group, offset, *, remap=False, reverse=False):
        tasks = []
        for i,text in enumerate(texts[group]):
            j = (i+offset)%8
            tasks.append(Task(text,WORDS[j],(alt if remap else lags)[j],sign[text],reverse and i in flip))
        return tasks

    stages = [block(0,0),block(0,1),block(1,2),block(2,3),block(0,0,remap=True),
              block(0,1,remap=True,reverse=True),block(0,0),block(0,2)]
    schedule = [[k for _ in range(8) for k in r.sample(range(8),8)] for _ in stages]
    return stages,schedule,block(0,6)


class Panel:
    """Same 32 untouched legal menus for each request. No teaching side effects."""
    def __init__(self, seed: int):
        panel = questions(seed)
        self.features = {w:[distances(row[:w],ab) for row,ab,_ in panel] for w in WIDTHS}
        self.x = np.stack([votes(*f) for f in self.features[8]])
        self.y = np.asarray([v for _,_,v in panel])

    def score(self, model, task: Task, frozen: bool = False) -> float:
        item = task.query()
        if isinstance(model,Learner):
            q = model.prior(item,frozen=frozen)
            level = model.sealed[item][1] if frozen and item in model.sealed else model.active(item[1])
            pred = (self.x[:,level]*q).sum((1,2))>.5+1.e-12
        else:
            pred = [model.predict(item,f,frozen)[0] for f in self.features[len(model.delay.rows)]]
        return float((pred==(self.y[:,task.lag]^task.sign^int(task.changed))).mean())


def play(seed: int, noisy: bool, method: str, lang: dict, panel: Panel, quota: int) -> dict:
    agent = (Reviewer(lang.__getitem__,seed%4) if method=='legacy'
             else Learner(lang.__getitem__,seed%4,method,quota=quota))
    stages,order,held = syllabus(seed)
    games,log,entries,old,cold,trace = [],[],[],[],[],bytearray()
    wrong = total_width = n = 0
    elapsed = 0.
    rng = random.Random(seed+171717)
    receipts = [rng.random()<.06 and noisy for _ in range(512)]
    saved = {}

    def score(tasks):
        return [panel.score(agent,t) for t in tasks]

    cold.append(score(held))
    for z,tasks in enumerate(stages):
        entry = score(tasks)
        cost = [0]*8
        n80 = [0 if x>=.8 else None for x in entry]
        hits,buys = [],[]
        for j in order[z]:
            game = n//32
            if n%32==0:
                board = GoBoard(10)
                agent.clear_board()
                captures = 0
                for i in range(8):
                    a = menu(board,random.Random(seed*1000000+game*1000+i),1)[0]
                    board.play(a)
                    agent.observe(a)
            offset = seed*1000000+game*1000+10+2*(n%32)
            pair = tuple(menu(board,random.Random(offset),2))
            task = tasks[j]
            t0 = perf_counter()
            answer = agent.offer(task.text,task.signal,pair)
            width = len(agent.delay.rows) if method=='legacy' else WIDTHS[agent.active(task.signal)]
            elapsed += perf_counter()-t0
            actual = task.answer(board.move_history,pair)
            ok = answer.choice==actual
            bought = answer.buy
            black = pair[answer.choice]
            captures += board.play(black).captures
            white = menu(board,random.Random(offset+1),1)[0]
            captures += board.play(white).captures
            t0 = perf_counter()
            agent.observe(black)
            agent.observe(white)
            agent.settle(bool(ok^receipts[n]) if bought else None)
            elapsed += perf_counter()-t0
            hits.append(int(ok))
            buys.append(int(bought))
            cost[j] += int(bought)
            total_width += width
            wrong += int(bought and receipts[n])
            trace.extend([*pair,black,white,width,int(ok),int(bought),int(receipts[n])])
            # Check all peers at the end of each round; they may have benefited
            # without receiving any direct feedback of their own.
            n += 1
            if n%8==0:
                for i,v in enumerate(score(tasks)):
                    if v>=.8 and n80[i] is None:
                        n80[i] = cost[i]
            if n%32==0:
                board.play(100)
                board.play(100)
                if len(board.move_history)!=74 or not board.game_over:
                    raise ArithmeticError('Incomplete game')
                games.append([board.score()['margin_black'],captures])
        entries.append(dict(entry=entry,end=score(tasks),n80=n80,cost=cost))
        log.append([''.join(map(str,v)) for v in (hits,buys)])
        cold.append(score(held))
        old.append(score(stages[0]))
        if method!='legacy':
            for item,(q,level) in agent.sealed.items():
                key = q.tobytes(),level
                if key!=saved.setdefault(item,key):
                    raise ArithmeticError('Sealed route changed')
    if agent.moves!=512 or agent.pending is not None or (method=='scheduled' and agent.paid!=quota):
        raise ArithmeticError('Incorrect exposure')
    return dict(paid=agent.paid,wrong=wrong,games=games,checks=entries,log=log,cold=cold,old=old,
                checksum=sha256(trace).hexdigest(),ms=elapsed*1000,width=total_width/512,
                switches=agent.switches,events=getattr(agent,'events',{}),sealed=len(saved),
                stored=(0 if method=='legacy' else sum(q.nbytes for q,_ in agent.sealed.values())),
                original=[panel.score(agent,t,True) if t.query() in saved else None for t in stages[0]])


def stream(args: tuple) -> tuple:
    seed,noisy = args
    lang,panel = language(),Panel(seed)
    runs = {}
    for name in METHODS:
        runs[name] = play(seed,noisy,name,lang,panel,runs['soft']['paid'] if runs else 0)
    if runs['deep']['checksum']!=runs['fifo']['checksum']:
        raise ArithmeticError('Queue differs from same-width signed rings')
    return seed,'noisy' if noisy else 'clean',runs


def experiment(workers: int = 4) -> dict:
    out = dict(plan=sha256(PLAN.read_bytes()).hexdigest(),clean={},noisy={})
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for s,d,r in pool.map(stream,[(s,b) for b in (True,False) for s in SEEDS]):
            out[d][str(s)] = r
            if s%8==0:
                print(s,d,flush=True)
    return out


if __name__=='__main__':
    OUT.write_text(json.dumps(experiment(),separators=(',',':'),allow_nan=False)+'\n')
