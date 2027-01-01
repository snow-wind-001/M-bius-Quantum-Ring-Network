"""Go in the loop: each deployment sees only its own board and the verdicts it bought."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
import json
import random
from time import perf_counter

import numpy as np

from experiments.keel_qwen import CACHE, OUTPUT, PLAN, REQUESTS, ROOT, WORDS
from mqr.go import GoBoard
from mqr.studies.keel_agent import Coach, Delay, LanguageRow, MODES

SEEDS = tuple(range(16201,16233))
DEST = ROOT/'analysis/results/keel_play.json'
DOMAINS = ('global','local')


def language() -> dict[str,LanguageRow]:
    if sha256(CACHE.read_bytes()).hexdigest()!=json.loads(OUTPUT.read_text())['cache']:
        raise ValueError('Unverified language cache')
    with np.load(CACHE,allow_pickle=False) as z:
        return {s:LanguageRow.build(a,r-z['center']) for s,a,r in
                zip(z['texts'].tolist(),z['margin'],z['rep'],strict=True)}


def menu(board: GoBoard, rng: random.Random, n: int) -> list[int]:
    """Random legal stones only. Independent of history requests and hidden answers."""
    positions = list(range(100))
    result = []
    for i in range(99,-1,-1):
        j = rng.randrange(i+1)
        p = positions[j]
        positions[j] = positions[i]
        if board.is_legal(p):
            result.append(p)
            if len(result)==n:
                return result
    raise RuntimeError('No legal menu')


def closest(history: list[int], pair: tuple[int,int], lag: int) -> int:
    """Independent raw teacher. Zero indexes the last observed stone."""
    p = history[-1-lag]
    def key(i):
        t = pair[i]
        return ((p%10-t%10)**2+(p//10-t//10)**2,t)
    return min((0,1),key=key)


@dataclass(frozen=True)
class Task:
    text: str
    signal: str
    lag: int
    sign: int
    changed: bool

    def query(self):
        return self.text,self.signal

    def answer(self, history: list[int], pair: tuple) -> int:
        return closest(history,pair,self.lag)^self.sign^int(self.changed)


def program(seed: int, domain: str) -> tuple:
    """No hidden schedules or labels are passed to Coach."""
    rng = random.Random(1600000+seed)
    address = rng.sample(range(8),8)
    texts = [list(rng.sample([s for pair in REQUESTS[i:i+4] for s in pair],8)) for i in (0,4,8)]
    polarity = {t:j for pair in REQUESTS for j,t in enumerate(pair)}
    varies = set(rng.sample(range(8),4)) if domain=='local' else set(range(8))
    if domain not in DOMAINS:
        raise ValueError(domain)
    def stage(group,shift,invert=False):
        return [Task(texts[group][i],WORDS[(i+shift)%8],address[(i+shift)%8],
                     polarity[texts[group][i]],invert and i in varies) for i in range(8)]
    stages = [stage(0,0),stage(0,1),stage(0,2),stage(1,3),stage(2,4),
              stage(0,0,True),stage(0,1,True),stage(0,2)]
    for items in stages:
        rng.shuffle(items)
    return stages,[stage(0,5),stage(1,6),stage(2,7)]


def questions(seed: int) -> list:
    """Fixed legal state/action panel entirely separate from the online trajectory."""
    rows = []
    for j in range(32):
        rng = random.Random(seed*1000+8000000+j)
        board = GoBoard(10)
        for _ in range(8+2*(j%16)):
            board.play(menu(board,rng,1)[0])
        pair = tuple(menu(board,rng,2))
        d = Delay(8)
        for p in board.move_history:
            d.push(p)
        gold = tuple(closest(board.move_history,pair,t) for t in range(8))
        rows.append((list(d.rows),pair,gold))
    return rows


def markers(agent: Coach, panel: list) -> list:
    d = Delay(len(agent.delay.rows))
    result = []
    for row,pair,gold in panel:
        d.rows = row[:len(d.rows)]
        result.append((d.features(pair),gold))
    return result


def test(agent: Coach, task: Task, sets: list, *, frozen: bool=False) -> float:
    hit = 0
    for feature,truth in sets:
        call = agent.predict(task.query(),feature,frozen)[0]
        hit += (call==(truth[task.lag]^task.sign^int(task.changed)))
    return hit/len(sets)


def play(seed: int, domain: str, method: str, lang: dict, panel: list, quota: int = 0) -> dict:
    stages,held = program(seed,domain)
    agent = Coach(lang.__getitem__,method,seed%4,quota)
    n = 0
    results, trajectory, games, trace = [],[],[],[]
    snapshots,old = [],[]
    online = 0.
    reason = {}
    anchors = {}
    moved = 0
    cost_width = 0
    sets = markers(agent,panel)

    def snapshot():
        terms = [[test(agent,task,sets) for task in block] for block in held]
        past = [test(agent,task,sets, frozen=True) for task in stages[0]]
        old.append(past)
        snapshots.append(terms)
    snapshot()
    for stage,items in enumerate(stages):
        score = []
        for j,task in enumerate(items):
            game = n//32
            if n%32==0:
                board = GoBoard(10)
                agent.clear_board()
                for z in range(8):
                    move = menu(board,random.Random(seed*1000000+game*1000+z),1)[0]
                    board.play(move)
                    agent.observe(move)
                captures = 0
            entry = test(agent,task,sets)
            first = 0 if entry>=.8 else None
            before = agent.paid
            local,asks,notes = [],[],[]
            for _ in range(8):
                pair = tuple(menu(board,random.Random(seed*1000000+game*1000+10+2*(n%32)),2))
                t = perf_counter()
                offer = agent.offer(task.text,task.signal,pair)
                online += perf_counter()-t
                reason[offer.reason] = reason.get(offer.reason,0)+1
                cost_width += len(agent.delay.rows)
                y = task.answer(board.move_history,pair)
                black = pair[offer.choice]
                captures += board.play(black).captures
                white = menu(board,random.Random(seed*1000000+game*1000+11+2*(n%32)),1)[0]
                captures += board.play(white).captures
                t = perf_counter()
                agent.observe(black)
                agent.observe(white)
                verdict = offer.choice==y
                event = agent.settle(verdict if offer.buy else None)
                online += perf_counter()-t
                if event=='expand':
                    sets = markers(agent,panel)
                if offer.buy and first is None and test(agent,task,sets)>=.8:
                    first = agent.paid-before
                local.append(int(verdict))
                asks.append(int(offer.buy))
                notes.append(event)
                trace.append(bytes([pair[0],pair[1],black,white,int(offer.buy),int(verdict),len(agent.delay.rows)]))
                n += 1
            if n%32==0:
                board.play(100)
                board.play(100)
                if not board.game_over or len(board.move_history)!=74:
                    raise ArithmeticError('Incomplete game')
                games.append([board.score()['margin_black'],captures])
            score.append(dict(entry=entry,correct=sum(local),asked=sum(asks),n80=first,
                              end=test(agent,task,sets),moves=''.join(map(str,local)),
                              paid=''.join(map(str,asks)),changed=task.changed,events=notes))
            for k,v in agent.facts.items():
                if anchors.setdefault(k,v)!=v:
                    moved += 1
        snapshot()
        results.append(score)
        trajectory.append([agent.paid,agent.steps,agent.switches,len(agent.lags),len(agent.sides),
                           len(agent.delay.rows),len(agent.facts),len(agent.override)])
    if agent.moves!=512 or moved or (method=='spaced' and quota!=agent.paid):
        raise ArithmeticError('Exposure or retention failure')
    return dict(games=games,stages=results,control=trajectory,hold=snapshots,old=old,
                ledger=agent.paid,width=cost_width,reason=reason,ms=online*1000,
                trace=sha256(b''.join(trace)).hexdigest(),resets=agent.resets,protected=len(anchors),
                expansion=agent.expansions,language_rows=len(agent.adapter.basis),
                language_step=agent.travel,steps=agent.steps,switches=agent.switches)


def run(args: tuple) -> tuple:
    seed,domain,modes,quota = args
    lang = language()
    panel = questions(seed)
    return seed,domain,{m:play(seed,domain,m,lang,panel,quota) for m in modes}


def main() -> None:
    t = perf_counter()
    jobs = [(s,d) for s in SEEDS for d in DOMAINS]
    results = {d:{} for d in DOMAINS}
    with ProcessPoolExecutor(max_workers=4) as pool:
        # Match the total budget with a schedule fixed from a different user.
        for seed,domain,arms in pool.map(run,[(s,d,('active',),0) for s,d in jobs]):
            results[domain][seed] = arms
        print('base ready',perf_counter()-t,flush=True)
        rest = [m for m in MODES if m!='active']
        todo = [(s,d,rest,results[d][SEEDS[(s-SEEDS[0]+1)%len(SEEDS)]]['active']['ledger'])
                for s,d in jobs]
        for seed,domain,arms in pool.map(run,todo):
            results[domain][seed].update(arms)
    time = perf_counter()-t
    obj = dict(results=results,seconds=time,language=sha256(CACHE.read_bytes()).hexdigest(),
               plan=sha256(PLAN.read_bytes()).hexdigest())
    DEST.write_text(json.dumps(obj,separators=(',',':'),allow_nan=False)+'\n')
    print('seconds',time)


if __name__=='__main__':
    main()
