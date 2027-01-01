"""E21. Causal history expansion versus readout reuse under noisy online teaching."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
from time import perf_counter

import numpy as np

from analysis.sail_summary import paired
from experiments.keel_play import closest, menu
from experiments.shore_go import prefix, complete
from mqr.go import GoBoard
from mqr.studies.estuary_scale import (COUNT, MODES, TRI, Selective, State, value)

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT/'analysis/estuary_scale_plan.md'
OUT = ROOT/'analysis/results/estuary_scale.json'
SEEDS = range(21801,21833)
SIZES = dict(A=4,R=4,X=4,B=3,C=3,N=4)
EXPECTED = dict(A='atom',R='reuse',X='parity',B='medium',C='long',N='freeze')
POSITIONS = tuple(i for i in range(100) if (i//10+i%10)%2==0)


@dataclass(frozen=True)
class Lesson:
    key: str
    group: str
    code: int | None

    def lags(self) -> tuple:
        if self.code is None:
            raise ValueError('No known rule')
        return (self.code//2,) if self.code<64 else TRI[(self.code-64)//2]

    def answer(self, history: list[int], pair: tuple[int,int]) -> int:
        y = self.code%2
        for j in self.lags():
            y ^= closest(history,pair,j)
        return y


def school(seed: int) -> tuple:
    rng = random.Random(seed*12013)
    names = [f'item{i:02d}' for i in rng.sample(range(sum(SIZES.values())),sum(SIZES.values()))]
    atoms = [2*j+rng.randrange(2) for j in rng.sample(range(8),4)]
    triples = [j for j,t in enumerate(TRI) if len({a%2 for a in t})==2]
    g = dict(A=atoms,R=rng.sample(atoms,4),
             X=[64+2*j+rng.randrange(2) for j in rng.sample(triples,4)],
             B=[2*j+rng.randrange(2) for j in [8,15,rng.randrange(9,15)]],
             C=[2*j+rng.randrange(2) for j in [16,31,rng.randrange(17,31)]],
             N=[None]*4)
    groups = {a:[Lesson(names.pop(),a,k) for k in codes] for a,codes in g.items()}
    later = [t for a,v in groups.items() if a!='A' for t in v]
    rng.shuffle(later)
    all_known = [t for a,items in groups.items() if a!='N' for t in items]
    series = []
    for t in groups['A']+later:
        series.append(('new',[t]*64))
        if t.group in ('B','C'):
            series.append(('short',[q for _ in range(3) for q in rng.sample(groups['A'],4)]))
            series.append(('return',[t]*8))
    series.append(('mix',[t for _ in range(4) for t in rng.sample(all_known,len(all_known))]))
    return all_known,series


def replay(history: list[int]) -> GoBoard:
    board = GoBoard(10)
    for p in history:
        board.play(p)
    return board


def cube(task: Lesson, rng: random.Random) -> tuple:
    """Two or eight valid orders of an identical noncapturing Go position."""
    lags = task.lags()
    other = [i for i in range(8) if i not in lags]
    partners = []
    for j in lags:
        k = rng.choice([p for p in other if p%2==j%2])
        partners.append(k)
        other.remove(k)
    while True:
        pair = tuple(rng.sample(POSITIONS,2))
        left = [p for p in POSITIONS if p not in pair and closest([p],pair,0)==0]
        right = [p for p in POSITIONS if p not in pair and closest([p],pair,0)==1]
        if min(len(left),len(right))>=len(lags):
            break
    a,b = rng.sample(left,len(lags)),rng.sample(right,len(lags))
    pool = [p for p in POSITIONS if p not in pair and p not in a+b]
    order = [None]*32
    filler = rng.sample(pool,32-2*len(lags))
    for j,k in zip(lags,partners):
        order[31-j],order[31-k] = -1,-1
    order = [filler.pop() if p is None else p for p in order]
    histories = []
    for bits in range(1<<len(lags)):
        h = order.copy()
        for i,(j,k) in enumerate(zip(lags,partners)):
            x,y = (a[i],b[i]) if not ((bits>>i)&1) else (b[i],a[i])
            h[31-j],h[31-k] = x,y
        histories.append(h)
    return histories,pair


def captured(task: Lesson, rng: random.Random) -> tuple:
    """Only the target move changes. Later common moves capture either corner stone."""
    lag, = task.lags()
    if not 8<=lag<32:
        raise ValueError('A long enough suffix is required')
    corner = rng.choice(((0,99),(9,90)))
    edges = {0:[1,10],99:[89,98],9:[8,19],90:[80,91]}
    blocked = set(corner)
    arms = edges[corner[0]]+edges[corner[1]]
    rng.shuffle(arms)
    board = GoBoard(10)
    for x in arms:
        blocked.update(board._neighbors(x))
    parity = sum(divmod(corner[0],10))%2
    valid = [k for k in range(100) if sum(divmod(k,10))%2==parity and k not in blocked]
    for _ in range(100):
        pair = tuple(rng.sample(valid,2))
        if closest([corner[0]],pair,0)!=closest([corner[1]],pair,0):
            break
    else:
        raise ArithmeticError('No distinguishing legal menu')
    h = [None]*32
    t = 31-lag
    h[t] = corner[0]
    for i,v in enumerate(arms):
        h[t+2*i+1] = v
    filler = rng.sample([k for k in valid if k not in pair],27)
    h = [filler.pop() if p is None else p for p in h]
    j = h.copy()
    j[t] = corner[1]
    return [h,j],pair


def panel(t: Lesson, seed: int, n: int = 8) -> tuple:
    rng = random.Random(seed)
    rows = []
    traces = sha256()
    for _ in range(n):
        histories,pair = (captured if t.group in ('B','C') else cube)(t,rng)
        trials = []
        first = None
        for h in histories:
            board = replay(h)
            signature = board.position_key(),board.legal_moves(),board.board.count(0)
            if first is None:
                first = signature
            if signature!=first or any(k not in signature[1] for k in pair):
                raise ArithmeticError('Board, captures or legality leak')
            if t.group in ('B','C'):
                j = 31-t.lags()[0]
                if histories[0][:j]!=h[:j] or histories[0][j+1:]!=h[j+1:] or board.board.count(0)!=69:
                    raise ArithmeticError('Only the captured stone may change')
            memory = State(32)
            memory.start()
            for p in h:
                memory.observe(p)
            bits = memory.votes(pair)
            label = t.answer(h,pair)
            if label!=value(t.code,bits):
                raise ArithmeticError('Readout and teacher disagree')
            trials.append((bits,label))
            traces.update(bytes([*h,*pair,label]))
        for i,(_,y) in enumerate(trials):
            if y!=(trials[0][1]^(i.bit_count()%2)):
                raise ArithmeticError('Incorrect intervention')
        if t.group=='X' and any(sum(value(k,v)==y for v,y in trials)!=4 for k in range(64)):
            raise ArithmeticError('A single address solved the parity task')
        rows.append(trials)
    return rows,traces.hexdigest()


def score(p: Selective, t: Lesson, rows: list) -> tuple[float,float]:
    groups = [[p.diagnostic(t.key,v)==y for v,y in g] for g in rows]
    return float(np.mean(groups)),sum(all(g) for g in groups)/len(groups)


def learner_bytes(p: Selective) -> int:
    """Deep CPython resident estimate outside the pending prediction; no audit event log."""
    seen = set()
    def size(obj):
        if id(obj) in seen:
            return 0
        seen.add(id(obj))
        v = sys.getsizeof(obj)
        if isinstance(obj,dict):
            return v+sum(size(k)+size(x) for k,x in obj.items())
        if isinstance(obj,(tuple,list)) or hasattr(obj,'maxlen'):
            return v+sum(size(x) for x in obj)
        if hasattr(obj,'__dict__'):
            return v+size(vars(obj))
        return v
    return size({k:v for k,v in vars(p).items() if k not in ('events','cost','pending')})


def failure(p: Selective, protected: dict, exams: dict) -> float:
    loss = 0.
    for name,(task,reference) in protected.items():
        current = score(p,task,exams[name])[1]
        loss = max(loss,reference-current)
    return loss


def run(seed: int, *, modes: tuple = MODES, factory=Selective,
        equivalent: tuple[str,str] = ('grow','queue')) -> tuple:
    known,schedule = school(seed)
    checks = {t.key:panel(t,seed*1000+i+891) for i,t in enumerate(known)}
    exams = {k:v[0] for k,v in checks.items()}
    boards = random.Random(seed*71101)
    noise = random.Random(seed*91919)
    pupils = {m:factory(m) for m in modes}
    stats = {m:Counter() for m in modes}
    log = {m:[] for m in modes}
    paths = {m:sha256() for m in modes}
    seals = {m:{} for m in modes}
    classes = {m:Counter() for m in modes}
    for phase,seq in schedule:
        for j,t in enumerate(seq):
            base = prefix(boards)
            pair = tuple(menu(base,boards,2))
            answer = noise.randrange(2) if t.code is None else t.answer(base.move_history,pair)
            wrong = noise.random()<.06
            reply_seed = boards.getrandbits(64)
            offers = {}
            for m,p in pupils.items():
                start = perf_counter()
                p.start()
                for x in base.move_history:
                    p.observe(x)
                offers[m] = p.offer(t.key,pair)
                stats[m]['seconds'] += perf_counter()-start
            for m,p in pupils.items():
                a = offers[m]
                q = stats[m]
                black = pair[a.choice]
                white,margin = complete(base,black,reply_seed)
                good = a.choice==answer
                event_count = len(p.events)
                start = perf_counter()
                report = p.settle(bool(good^wrong) if a.buy else None)
                q['seconds'] += perf_counter()-start
                if j==0 or report or event_count!=len(p.events):
                    q['resident_peak'] = max(q['resident_peak'],learner_bytes(p))
                if event_count!=len(p.events):
                    q['loss'] = max(q['loss'],failure(p,seals[m],exams))
                if report:
                    if phase!='new':
                        raise ArithmeticError('Unexpected secondary trial')
                    report.update(group=t.group,expected=t.code,ngame=p.cost['games'])
                    log[m].append(report)
                    classes[m][t.group+'/'+report['decision']] += 1
                    q['match'] += int(report['decision']==EXPECTED[t.group] and report['code']==t.code)
                    if t.group=='N':
                        q['false'] += int(report['code'] is not None)
                        q['false_state'] += int(report['decision'] in ('medium','long'))
                    elif report['decision']!='freeze':
                        initial = score(p,t,exams[t.key])[1]
                        seals[m][t.key] = t,initial
                q['correct'] += int(good)
                q['wins'] += int(margin>0.)
                q[phase+'_correct'] += int(good)
                q[phase+'_count'] += 1
                if phase=='new':
                    q[t.group+'_correct'] += int(good)
                    q[t.group+'_paid'] += int(a.buy)
                if phase=='return' and j==0:
                    q['cold_test'] += int(good)
                paths[m].update(bytes([*base.move_history,*pair,black,white,int(a.buy),int(good),int(wrong)]))
        if phase=='new':
            for m,p in pupils.items():
                t = seq[0]
                report = log[m][-1]
                if t.key!=report['name']:
                    raise ArithmeticError('Unsettled lesson')
                if t.code is not None:
                    item,group = score(p,t,exams[t.key])
                    report.update(single=item,joint=group)
                    q = stats[m]
                    q[t.group+'_joint'] += group
                    q[t.group+'_single'] += item
                    q[t.group+'_n80'] += report['paid'] if group>=.8 else 65
                    q[t.group+'_miss'] += int(group<.8)
    results = {}
    for m,p in pupils.items():
        if len(log[m])!=22 or len(p.routes)!=22 or p.cost['games']!=1600:
            raise AssertionError('Incomplete study')
        n = p.cost['games']
        d = p.cost
        q = stats[m]
        summary = dict(overall=q['correct']/n,paid=d['paid'],labels=d['paid']/n,
                       slots=d['slots']/n,live=d['live']/n,shadow=d['shadow']/n,pins=d['pins']/n,
                       peak=d['peak'],writes=d['writes']/n,solver=d['solver']/n,
                       memory_peak=q['resident_peak'],memory_end=learner_bytes(p),
                       micros=q['seconds']*1.e6/n,loss=q['loss'],match=q['match']/22,
                       noisy=q['false']/4,bogus=q['false_state']/4,cold=d['cold'],
                       first_return=q['cold_test']/6,return_acc=q['return_correct']/q['return_count'],
                       mixed=q['mix_correct']/q['mix_count'],black=q['wins']/n,pin_reads=d['pin_reads'],
                       deep=(q['B_joint']+q['C_joint'])/6,
                       deep_online=(q['B_correct']+q['C_correct'])/(64*6),
                       n80=(q['B_n80']+q['C_n80'])/6,
                       missed=q['B_miss']+q['C_miss'])
        for g,k in SIZES.items():
            summary[g+'_online'] = q[g+'_correct']/(64*k)
            summary[g+'_paid'] = q[g+'_paid']/k
            if g!='N':
                summary[g+'_joint'] = q[g+'_joint']/k
                summary[g+'_single'] = q[g+'_single']/k
        for op in ('probe','sleep','wake','install','discard'):
            summary[op] = sum(event[2]==op for event in p.events)
        results[m] = dict(summary=summary,ledger=log[m],flow=p.events,
                          classes=classes[m],trace=paths[m].hexdigest())
    a,b = equivalent
    if results[a]['trace']!=results[b]['trace'] or results[a]['ledger']!=results[b]['ledger']:
        raise ArithmeticError('FIFO mismatch')
    return seed,dict(methods=results,panels={k:v[1] for k,v in checks.items()})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,choices=(1,2,3),default=3)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = {}
        for s,r in pool.map(run,SEEDS):
            rows[s] = r
            print(s,r['methods']['grow']['summary']['deep'],flush=True)
    fields = list(rows[SEEDS[0]]['methods']['grow']['summary'])
    def group(m):
        return [r['methods'][m]['summary'] for r in rows.values()]
    means = {m:{k:np.mean([r[k] for r in group(m)]) for k in fields} for m in MODES}
    diff = {m:{k:paired([a[k]-b[k] for a,b in zip(group('grow'),group(m))])
               for k in fields} for m in MODES if m!='grow'}
    report = dict(plan=sha256(PLAN.read_bytes()).hexdigest(),means=means,grow_minus=diff,rows=rows)
    OUT.write_text(json.dumps(report,allow_nan=False,separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
