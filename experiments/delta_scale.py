"""E20. Verify readout growth and reversible reconstruction in actual 10x10 decisions."""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
import random
from time import perf_counter

import numpy as np

from analysis.sail_summary import paired
from experiments.delta_scale_text import OUT as KEYS, PLAN
from experiments.keel_play import closest, menu, questions
from experiments.shore_study import DATA, digest
from mqr.go import GoBoard
from mqr.studies.delta_scale import Blocks, Counts, Delay, Learner, act, posterior

OUT = DATA/'delta_scale.json'
SEEDS = range(20801,20833)


def audit(p: Learner, names: list, targets: dict, bits: np.ndarray) -> tuple[float,float]:
    """Read held moves in an isolated clone, preserving the deployed activation history."""
    bank = deepcopy(p.bank)
    max_error = 0.
    scores = []
    for name in names:
        if name in bank.locations:
            bank.wake(name)
            y = bank.read()
            max_error = max(max_error,float(abs(y-posterior(bank.stats[name].wins)).max()))
        else:
            y = np.full((8,8),.125)
        pred = (y@bits.T).round(10)
        correct = bits.T[targets[name]]
        scores.append(.5*((pred>.5)==correct).mean()+.5*((pred<.5)==(1-correct)).mean())
    return float(np.mean(scores)),max_error


def lesson(learners: list, name: str, key: np.ndarray, target: np.ndarray | None,
           games: int, seed: int) -> dict:
    """Learners see only the shared history and their own purchases. Table is shadow-scored."""
    rng = random.Random(seed)
    primary = learners[0]
    labels,preview = primary.paid,primary.testing
    changes = primary.bank.updates
    moved = primary.bank.path
    times = np.zeros(2)
    for j,p in enumerate(learners):
        t = perf_counter()
        p.start(name,key)
        times[j] += perf_counter()-t
    scores,hits,entry,trajectory = [],0,None,bytearray()
    mismatch = old_error = 0
    for g in range(games):
        for p in learners:
            p.delay = Delay(8)
        board = GoBoard(10)
        for _ in range(8):
            point = menu(board,rng,1)[0]
            board.play(point)
            for p in learners:
                p.delay.push(point)
        order = [i for _ in range(4) for i in rng.sample(range(8),8)]
        for t,row in enumerate(order):
            pair = tuple(menu(board,rng,2))
            far = bool(rng.getrandbits(1))
            choices = []
            for j,p in enumerate(learners):
                start = perf_counter()
                choices.append(p.offer(row,far,pair))
                times[j] += perf_counter()-start
            a,b = choices
            if (a.choice,a.buy)!=(b.choice,b.buy):
                raise ArithmeticError('Dense and reconstructed behavior diverged')
            old_error = max(old_error,abs(a.probability-b.probability))
            if primary.trial is not None:
                reference = int(a.votes.sum()>4),True
            else:
                stats = primary.bank.stats[name]
                prob = posterior(stats.wins[row])@a.votes
                reference = act(prob,int(stats.visits[row]))
                old_error = max(old_error,abs(prob-a.probability))
            mismatch += int(reference!=(a.choice,a.buy))
            index = rng.randrange(8) if target is None else int(target[row])
            correct = closest(board.move_history,pair,index)^int(far)
            ok = a.choice==correct
            hits += int(ok)
            board.play(pair[a.choice])
            reply = menu(board,rng,1)[0]
            board.play(reply)
            flipped = rng.random()<.06
            trajectory.extend((row,*pair,a.choice,reply,int(a.buy),int(ok),int(flipped)))
            accepted = []
            for j,p in enumerate(learners):
                start = perf_counter()
                p.delay.push(pair[a.choice])
                p.delay.push(reply)
                accepted.append(p.settle(bool(ok^flipped) if a.buy else None))
                times[j] += perf_counter()-start
            if accepted[0]!=accepted[1]:
                raise ArithmeticError('Different promotion')
            if accepted[0]:
                entry = g*32+t+1
        board.play(100)
        board.play(100)
        if not board.game_over or len(board.move_history)!=74:
            raise AssertionError('Incomplete game')
        scores.append(board.score()['margin_black'])
    return dict(name=name,labels=primary.paid-labels,tests=primary.testing-preview,hits=hits,
                enrolled=name in primary.bank.locations,entry=entry,margin=scores,
                updated=primary.bank.updates-changes,path=primary.bank.path-moved,
                ms=(1000*times).tolist(),trace=sha256(trajectory).hexdigest(),
                table_mismatch=mismatch,error=float(old_error),blocks=len(primary.bank.blocks))


def run(seed: int) -> tuple[int,dict]:
    keys = json.loads(KEYS.read_text())['keys']
    rng = random.Random(seed)
    known = rng.sample(list(keys)[:128],128)
    noise = list(keys)[128:]
    targets = {k:np.asarray(rng.sample(range(8),8)) for k in known}
    learners = [Learner(),Learner(resident=True)]
    p = learners[0]
    bits = np.array([t for _,_,t in questions(seed+620000)])
    rows,old,gaps = [],[],[]
    # Every eighth course a new noise request appears. No environment flag enters the learner.
    order = []
    for j,k in enumerate(known):
        order.append(k)
        if j%8==7:
            order.append(noise[j//8])
    for j,k in enumerate(order):
        rows.append(lesson(learners,k,np.asarray(keys[k]),targets.get(k),3,seed*1000+j))
        if (j+1)%36==0:
            x,y = audit(p,known[:32],targets,bits)
            old.append(x)
            gaps.append(y)
    old_all,error = audit(p,known,targets,bits)
    before = [q.bank.payload() for q in learners]
    real = [r for r in rows if r['name'] in targets]
    random_rows = [r for r in rows if r['name'] not in targets]
    charged = p.paid
    promoted = len(p.bank.locations)
    returning = []
    for j,k in enumerate(rng.sample(known,128)):
        r = lesson(learners,k,np.asarray(keys[k]),targets[k],1,seed*1000+200+j)
        returning.append(r)
    end,end_error = audit(p,known,targets,bits)
    if (p.paid!=sum(r['labels'] for r in rows+returning) or
            any(q.paid!=p.paid for q in learners) or
            any(q.bank.locations!=p.bank.locations for q in learners)):
        raise AssertionError('Inconsistent paid history')
    if any(sum(r['margin'] is not None for r in stage)!=len(stage)
           for stage in (real,random_rows,returning)):
        raise AssertionError('Missing game')
    fresh = [r['name'] for r in real if r['enrolled']]
    warmed = [r for r in returning if r['name'] in fresh]
    stats = dict(regular=len(fresh),later=sum(k in p.bank.locations for k in known),
                 noise=sum(r['enrolled'] for r in random_rows),blocks=len(p.bank.blocks),
                 capacity_first_block=len(p.bank.blocks[0].names),
                 first=sum(r['hits'] for r in real)/(128*96),
                 later_score=sum(r['hits'] for r in returning)/(128*32),
                 bills=charged,first_paid=sum(r['labels'] for r in real)/128,
                 noise_paid=sum(r['labels'] for r in random_rows)/16,
                 later_paid=(p.paid-charged)/128,
                 trial_paid=p.testing,old=old[0],drop=old[0]-min(old),all_start=old_all,
                 end=end,wakes=p.bank.wakes,sleeps=p.bank.sleeps,updates=p.bank.updates,
                 return_updates=sum(r['updated'] for r in warmed),
                 continued=sum(r['updated']>0 for r in warmed),path=p.bank.path,
                 error=max([*gaps,error,end_error,p.bank.max_drift,p.bank.max_error]+
                           [r['error'] for r in rows+returning]),
                 mismatch=sum(r['table_mismatch'] for r in rows+returning),
                 sparse=sum(before[0].values()),dense=sum(before[1].values()),
                 direct=before[0]['counters']+promoted*64*8,
                 counter_only=before[0]['counters'],saved=before[1]['readout']-before[0]['readout'],
                 allocated=before[0]['readout'],bytes_per_name=sum(before[0].values())/promoted,
                 sparse_ms=sum(r['ms'][0] for r in rows+returning),
                 dense_ms=sum(r['ms'][1] for r in rows+returning))
    return seed,dict(stats=stats,rows=rows,returning=returning,old_scores=old,
                     blocks=[len(b.names) for b in p.bank.blocks],before=before)


def stress() -> dict:
    """Interleave 64 actual language keys with almost identical perturbed keys."""
    rng = np.random.default_rng(208871)
    origins = list(json.loads(KEYS.read_text())['keys'].values())[:64]
    variants = []
    for x in origins:
        variants.extend([np.asarray(x),np.asarray(x)+1.e-11*rng.normal(size=64)])
    out = {}
    for cap in (1,8):
        bank = Blocks(max_blocks=cap)
        refused = []
        for j,x in enumerate(variants):
            counts = Counts(wins=rng.integers(0,4,size=(8,8)))
            try:
                bank.accept(str(j),x,counts)
            except ValueError as e:
                if str(e)!='Protected capacity exhausted':
                    raise
                refused.append(j)
        error = 0.
        for n in bank.locations:
            bank.wake(n)
            error = max(error,float(np.abs(bank.read()-posterior(bank.stats[n].wins)).max()))
        out[cap] = dict(accepted=len(bank.locations),refused=refused,
                        blocks=[len(b.names) for b in bank.blocks],error=error,wakes=bank.wakes)
    return out


def main() -> None:
    if json.loads(KEYS.read_text())['plan']!=digest(PLAN):
        raise ValueError('Plan changed')
    rows = {}
    for seed in SEEDS:
        _,rows[seed] = run(seed)
        s = rows[seed]['stats']
        print(seed,s['regular'],s['noise'],s['blocks'],s['mismatch'],s['error'],flush=True)
    agg = {m:paired([r['stats'][m] for r in rows.values()]) for m in rows[SEEDS[0]]['stats']}
    peak = max(r['stats']['error'] for r in rows.values())
    out = dict(plan=digest(PLAN),keys=digest(KEYS),summary=agg,peak=peak,stress=stress(),rows=rows)
    OUT.write_text(json.dumps(out,separators=(',',':'),allow_nan=False)+'\n')
    print(json.dumps(agg))


if __name__=='__main__':
    main()
