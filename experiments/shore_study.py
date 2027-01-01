"""E19. Online Go experiments on unknown functions and unseen names, using one-bit receipts."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
import random
from time import perf_counter

import numpy as np

from experiments.keel_play import closest, menu, questions
from experiments.shore_text import OUT as TEXT, PAIRS, PLAN, ROOT, WORDS
from mqr.go import GoBoard
from mqr.studies.shore_agent import Student, MODES, Skill

DATA = ROOT/'analysis/results'
OUT = DATA/'shore_study.json'
PROTOCOL = ROOT/'analysis/shore_protocol.md'
SEEDS = range(19101,19133)
DOMAINS = ('compose','exception','fresh')


def digest(path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def school(seed: int, domain: str) -> tuple:
    """Evaluator only. Roots are public, transformed outputs and compositions are private."""
    r = random.Random(seed+19002000)
    words = r.sample(WORDS,8)
    maps = [np.array(r.sample(range(8),8)) for _ in range(4)]
    ids = r.sample(range(4),4)
    pairs = list(zip(ids,ids[1:]+ids[:1]))
    r.shuffle(pairs)
    if domain not in DOMAINS:
        raise ValueError('Unknown domain')
    for a,b in pairs:
        target = maps[b][maps[a]]
        index = r.randrange(8)
        offset = r.randrange(1,8)
        fresh = np.array(r.sample(range(8),8))
        if domain=='exception':
            target[index] = (target[index]+offset)%8
        if domain=='fresh':
            target = fresh
        maps.append(target)
    return words,maps,pairs


class Check:
    """A separate legal-board audit. No evaluations are passed back to Student."""
    def __init__(self, seed: int, values: dict):
        self.keys = {s:np.array(x) for s,x in values['keys'].items()}
        self.margin = values['margins']
        self.bits = np.array([b for _,_,b in questions(seed+190000)])
        self.correct = np.array([[(self.margin[v]<0)==bool(i) for i,v in enumerate(pair)] for pair in PAIRS])

    def panel(self, student: Student, words: list, maps: list) -> np.ndarray:
        # Balanced held-out near/far directions. Do not register as-yet-unseen aliases.
        predictions = []
        unknown = None
        for name in words:
            if name in student.names:
                value = student.read(name)
            else:
                if unknown is None:
                    shadow = deepcopy(student)
                    shadow.activate(name,self.keys[name])
                    unknown = shadow.read(name)
                value = unknown
            predictions.append(value)
        scores = (np.stack(predictions)@self.bits.T).round(10)
        target = self.bits.T[np.stack(maps)]
        result = []
        for i in (0,1):
            far = student.mode!='blind' and self.margin[PAIRS[1][i]]<0
            obtained = scores<.5 if far else scores>.5
            result.append((obtained==(target^i)).mean((1,2)))
        return np.mean(result,0)

    def transfer(self, student: Student, words: list, maps: list) -> list:
        predictions = np.stack([student.read(k) for k in words])
        scores = (predictions@self.bits.T).round(10)
        target = self.bits.T[np.stack(maps)]
        out = []
        for pair in PAIRS:
            for i,text in enumerate(pair):
                far = student.mode!='blind' and self.margin[text]<0
                obtained = scores<.5 if far else scores>.5
                out.append(float((obtained==(target^i)).mean()))
        return out


def teach(p: Student, check: Check, seed: int, stage: int, word: str, target: np.ndarray,
          examine=None, *, budget: int | None = None) -> dict:
    """One 128-move course. Check receives the student only at complete game boundaries."""
    r = random.Random(seed*81091+stage)
    order = [j for _ in range(16) for j in r.sample(range(8),8)]
    paid,hits,trace,boards,ms,refused = 0,0,bytearray(),[],0.,0
    first = None
    active_cost = 0
    for t,index in enumerate(order):
        if t%32==0:
            board = GoBoard(10)
            p.clear_board()
            opening = random.Random(seed*1000000+stage*4096+t*16)
            for _ in range(8):
                point = menu(board,opening,1)[0]
                board.play(point)
                p.observe(point)
        reverse = r.randrange(2)
        text = PAIRS[0][reverse]
        noisy = r.random()<.06
        base = seed*1000000+stage*4096+t*16
        pair = tuple(menu(board,random.Random(base+1),2))
        start = perf_counter()
        ask = p.offer(word,check.keys[word],index,check.margin[text]<0,pair)
        ms += perf_counter()-start
        # The learner has already committed both action and query.
        truth = closest(board.move_history,pair,int(target[index]))^reverse
        success = ask.choice==truth
        point = pair[ask.choice]
        board.play(point)
        reply = menu(board,random.Random(base+2),1)[0]
        board.play(reply)
        start = perf_counter()
        p.observe(point)
        p.observe(reply)
        bought = ask.buy and (budget is None or paid<budget)
        p.settle(bool(success^noisy) if bought else None,skip=ask.buy and not bought)
        ms += perf_counter()-start
        paid += int(bought)
        refused += int(ask.buy and not bought)
        hits += int(success)
        trace.extend([index,reverse,*pair,point,reply,int(success),int(bought),int(noisy)])
        if (t+1)%32==0:
            board.play(100)
            board.play(100)
            if not board.game_over or len(board.move_history)!=74:
                raise ArithmeticError('Did not finish')
            boards.append(board.score()['margin_black'])
            if examine:
                examine()
        if first is None and check_rate(p,word,target,check)>=.8:
            first = paid
        active_cost += 1
    skill = p.book[word]
    _,weights = skill.posterior()
    best = int(weights.argmax())
    label = [] if best==len(skill.maps) else list(skill.source[best])
    return dict(paid=paid,correct=hits,games=boards,ms=1000*ms,trace=sha256(trace).hexdigest(),
                likely=label,prob=float(weights[best]),free=float(weights[-1]),declined=refused,
                full=int(np.array_equal(p.read(word).round(10).argmax(1),target)),
                support=int(np.any((skill.maps==target).all(1))),seen=active_cost,first=first)


def check_rate(p: Student, word: str, target: np.ndarray, check: Check) -> float:
    """Single-word checkpoints are descriptive and never affect purchases."""
    score = (p.read(word)@check.bits.T).round(10)
    return float(((score>.5)==check.bits.T[target]).mean())


def continuation(p: Student, check: Check, seed: int, old: int, domain: str,
                 budget: int | None = None) -> dict:
    words,maps,pairs = school(seed,domain)
    bills,steps,cross = p.paid,p.step,p.cross
    course,audit,prior = [],[],[]
    def snapshot():
        audit.append([p.paid-bills,float(check.panel(p,words[4:],maps[4:]).mean())])
        if old:
            prior.append(float(check.panel(p,words[:old],maps[:old]).mean()))
    snapshot()
    hit_count = 0
    for i in range(4,8):
        row = teach(p,check,seed,i,words[i],maps[i],snapshot,
                    budget=None if budget is None else budget-(p.paid-bills))
        a,b = pairs[i-4]
        hit_count += int(row['likely']==[words[a],words[b]])
        course.append(row)
    if len(audit)!=17 or sum(v['paid'] for v in course)!=p.paid-bills:
        raise ArithmeticError('Accounting error')
    n80 = next((n for n,v in audit if v>=.80),None)
    return dict(prior=bills,paid=p.paid-bills,total=p.paid,online=sum(v['correct'] for v in course)/512,
                start=audit[0][1],end=audit[-1][1],n80=513 if n80 is None else n80,
                missed=int(n80 is None),exact=sum(r['full'] for r in course)/4,identified=hit_count/4,
                available=sum(v['support'] for v in course)/4,old_end=prior[-1] if prior else None,
                drop=prior[0]-min(prior) if prior else None,old=prior,exam=audit,course=course,
                cross=p.cross-cross,step=p.step-steps,ms=sum(v['ms'] for v in course),
                peak=p.peak,bytes=p.payload(),transfer=check.transfer(p,words[4:],maps[4:]))


def prefix(check: Check, seed: int, mode: str) -> tuple:
    words,maps,_ = school(seed,'compose')
    p = Student(mode)
    models,rows = [deepcopy(p)],[]
    for i in range(4):
        rows.append(teach(p,check,seed,i,words[i],maps[i]))
        models.append(deepcopy(p))
    return models,rows


def run(seed: int) -> tuple:
    check = Check(seed,json.loads(TEXT.read_text()))
    forks,rows = {},{}
    for mode in MODES:
        models,records = prefix(check,seed,mode)
        rows[mode] = records
        for domain in DOMAINS:
            for n in (range(5) if mode=='compose' else (4,)):
                key = f'{mode}_{n}'
                sample = continuation(deepcopy(models[n]),check,seed,n,domain)
                if mode in ('queue','table'):
                    if [c['trace'] for c in sample['course']]!=[c['trace'] for c in forks[domain]['compose_4']['course']]:
                        raise ArithmeticError('Equivalent control diverged')
                forks.setdefault(domain,{})[key] = sample
    return seed,dict(prefix=rows,forks=forks)


def main() -> None:
    start = perf_counter()
    out = dict(plan=digest(PLAN),protocol=digest(PROTOCOL),text=digest(TEXT),students={})
    with ProcessPoolExecutor(max_workers=4) as pool:
        for s,r in pool.map(run,SEEDS):
            out['students'][s] = r
            print(s,round(perf_counter()-start,2),flush=True)
    out['wall_seconds'] = perf_counter()-start
    OUT.write_text(json.dumps(out,allow_nan=False,separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
