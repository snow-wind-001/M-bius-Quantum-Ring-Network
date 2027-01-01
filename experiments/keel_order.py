"""E16. Counterfactual transpositions in matched legal 10x10 histories."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.orbit_arena import Arena, _NEIGHBORS, _POINTS, _freeze
from mqr.go import GoBoard
from mqr.studies.bridge_board import CANDIDATES
from mqr.studies.keel_order import ARMS, MAPS, PROFILES, Q, CandidateBank, Readout, concepts, events, terminal
from mqr.studies.keel_phase import unique

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT/'analysis/keel_order_plan.md'
SEEDS = tuple(range(16181,16213))
SCHEDULE = (0,1,2,0,3,4,1,5)
BOOT = np.random.default_rng(1618033).integers(32,size=(10000,32))


def zone(p: int) -> int:
    """Numbering private to generator and evaluator, computed from physical points."""
    row,col = divmod(int(p),10)
    return -1 if 4<=col<=5 else 2*int(row>4)+int(col>5)


def final_board(rows: np.ndarray) -> GoBoard:
    """Certify all 16 rows. Each occupied point has a witness liberty in the final set."""
    if rows.shape[0]!=16 or rows.shape[1]%2:
        raise ValueError('Expected a complete panel')
    for color in (0,1):
        sorted_ = np.sort(rows[:,color::2],axis=1)
        if not (sorted_==sorted_[0]).all():
            raise ValueError('Mismatched final board')
    stones = set(rows[0].tolist())
    if len(stones)!=rows.shape[1] or any(not set(_NEIGHBORS[p])-stones for p in stones):
        raise ValueError('No permanent liberty')
    board = GoBoard(10)
    for p in rows[0].tolist():
        if board.play(p).captures:
            raise ArithmeticError('Capture')
    if not all(board.is_legal(int(p)) for p in CANDIDATES):
        raise ArithmeticError('Menu leak')
    return board


@dataclass
class Panel:
    arena: Arena
    x: np.ndarray
    teacher_state: np.ndarray

    def settle(self, pred: np.ndarray, row: int | None, labels: np.ndarray) -> bool | None:
        """Always reach both passes before any first-action purchase."""
        g = self.arena.fork()
        g.play(pred)
        b,_ = g.reply()
        g.finish(1-2*b)
        r = g.feedback(labels,np.arange(16)==(-1 if row is None else row))
        if g.complete!=16 or g.paid!=int(row is not None):
            raise ArithmeticError('Protocol failure')
        return r[0] if r else None


def teacher(moves: np.ndarray) -> np.ndarray:
    """Discrete teacher. Track all occupants with actual swaps for every possible code."""
    a = np.broadcast_to(np.arange(4,dtype=np.int8),(len(MAPS),len(moves),4)).copy()
    idx,j = np.indices(a.shape[:2])
    for points in moves[:,::2].T:
        codes = np.array([zone(p) for p in points])
        left = MAPS[:,codes]
        right = np.where(codes<0,left,(left+1)%4)
        a[idx,j,left],a[idx,j,right] = a[idx,j,right],a[idx,j,left]
    return (a==0).argmax(2).T


def panel(rows: np.ndarray) -> Panel:
    root = final_board(rows)
    z = teacher(rows)
    return Panel(Arena(_freeze(rows),_freeze(z),root),events(rows),z)


def draw(rng: np.random.Generator, n: int, forbidden: set[bytes]) -> tuple[Panel,Panel]:
    """Generate 8 adjacent counterfactual pairs and the same words with 8 extra black moves."""
    if not 5<=n<=16:
        raise ValueError('Use 5–16 events')
    residue = int(rng.integers(5))
    unused = [p for p in _POINTS if any((q//10+2*(q%10))%5==residue for q in _NEIGHBORS[p])]
    rng.shuffle(unused)
    for _ in range(500):
        black = rng.choice([p for p in unused if zone(p)>=0],n,replace=False)
        if len(set(zone(p) for p in black[1:-1]))<2:
            continue
        rows = []
        for _ in range(8):
            mid = rng.permutation(black[1:-1])
            if zone(mid[-1])==zone(mid[-2]):
                choices = [i for i,p in enumerate(mid[:-2]) if zone(p)!=zone(mid[-1])]
                i = int(rng.choice(choices))
                mid[i],mid[-2] = mid[-2],mid[i]
            x = np.r_[black[0],mid,black[-1]]
            y = x.copy()
            y[-3],y[-2] = x[-2],x[-3]
            rows.extend((x,y))
        if not forbidden.intersection(bytes(zone(p) for p in row) for row in rows):
            break
    else:
        raise ArithmeticError('Failed to generate unseen strings')
    extra = [p for p in unused if zone(p)<0][:8]
    free = [p for p in unused if p not in extra and p not in black]
    white = np.array(free[:n])
    add = np.column_stack((extra,free[n:n+8]))
    where = np.sort(rng.choice(np.arange(1,n+7),8,replace=False))
    keep = np.delete(np.arange(n+8),where)
    small = np.empty((16,n,2),dtype=np.int64)
    large = np.empty((16,n+8,2),dtype=np.int64)
    for i,row in enumerate(rows):
        if i%2==0:
            white = rng.permutation(white)
        small[i] = np.column_stack((row,white))
        large[i,keep] = small[i]
        large[i,where] = add
    clean,extra_panel = panel(small.reshape(16,-1)),panel(large.reshape(16,-1))
    if not np.array_equal(clean.x,extra_panel.x) or not np.array_equal(
            clean.teacher_state,extra_panel.teacher_state):
        raise ArithmeticError('Nuisance intervention changed a valid event')
    return clean,extra_panel


def metrics(pred: np.ndarray, y: np.ndarray) -> dict:
    diff = y[:,::2]!=y[:,1::2]
    match = pred==y
    both = match[:,::2]&match[:,1::2]
    flip = pred[:,::2]!=pred[:,1::2]
    return dict(hit=float(match.mean()),targets=int(diff.sum()),
                pair=float(both[diff].mean()),flip=float(flip[diff].mean()),
                stable=float((~flip[~diff]).mean()))


def queries(scores: np.ndarray, learner: CandidateBank, key: int) -> np.ndarray:
    p = learner.predict(key,scores.reshape(-1,len(MAPS),len(PROFILES)))
    return p.reshape(len(scores),16)


def fixed(train: list, exams: tuple, bit: int, buy: np.ndarray) -> dict:
    panels = train+list(exams[0])+list(exams[1])
    target = PROFILES[bit]
    states = np.stack([a.teacher_state[:,0] for a in panels])
    recent = np.stack([a.x[:,-2] for a in panels])
    arms = {}
    all_x = {}
    for n in {a.x.shape[1] for a in panels}:
        offsets = [j for j,a in enumerate(panels) if a.x.shape[1]==n]
        all_x[n] = (offsets,np.concatenate([panels[j].x for j in offsets]))
    for name in ARMS:
        start = perf_counter()
        z = np.empty((len(panels),16,5))
        for offsets,x in all_x.values():
            z[offsets] = terminal(x,name).reshape(-1,16,5)
        record = dict(encode_ms=1000*(perf_counter()-start),
                      states=int(len(np.unique(z[56:].reshape(-1,5),axis=0))),
                      same_state=float(np.all(z[56:,::2]==z[56:,1::2],axis=2).mean()))
        for problem,state in [('relay',states),('recent',recent)]:
            y = target[state]
            learner = Readout()
            log,steps,curve = [],[],[]
            for j,g in enumerate(train):
                if j%4==0:
                    curve.append(float((learner.predict(z[56:])==y[56:]).mean()))
                a = learner.offer(z[j],int(buy[j]))
                log.append(float((a==y[j]).mean()))
                correct = g.settle(a,int(buy[j]),y[j])
                steps.append(learner.settle(correct))
            pred = learner.predict(z)
            curve.append(float((pred[56:]==y[56:]).mean()))
            n80 = next((4*t for t,v in enumerate(curve) if v>=.8),33)
            for j,g in enumerate(exams[1]):
                if g.settle(pred[56+j],None,y[56+j]) is not None:
                    raise ArithmeticError('Leaked an exam verdict')
            record[problem] = dict(online=float(np.mean(log)),step=float(np.mean(steps)),curve=curve,
                                   n80=n80,short=metrics(pred[32:56],y[32:56]),
                                   long=metrics(pred[56:],y[56:]))
        arms[name] = record
    return arms


def compete(stream: list, exam: list, mapping: int, profiles: np.ndarray, code: str,
            transfer: bool) -> list:
    bank = CandidateBank(transfer)
    cert = np.stack([concepts(p.x,code) for p in exam])
    states = np.stack([p.teacher_state[:,mapping] for p in exam])
    hidden = {}
    summary = []
    for key,group in zip(SCHEDULE,stream,strict=True):
        take = 0
        profile = int(profiles[key])
        goal = PROFILES[profile]
        new = key not in bank.sealed
        if new:
            bank.begin(key)
        trace, hits = [],[]
        curve = [float((queries(cert,bank,key)==goal[states]).mean())]
        for window,g in enumerate(group):
            scores = concepts(g.x,code)
            if new:
                a,j = bank.offer(scores)
            else:
                a,j = bank.predict(key,scores),None
            y = goal[g.teacher_state[:,mapping]]
            verdict = g.settle(a,j,y)
            hits.append(float((a==y).mean()))
            if verdict is not None:
                bank.settle(verdict)
                if not bank.alive[mapping,profile]:
                    raise ArithmeticError('Eliminated true candidate')
                trace.append((window,j,bool(verdict)))
                take += 1
                curve.append(float((queries(cert,bank,key)==goal[states]).mean()))
        if new:
            bank.seal()
        output = queries(cert,bank,key)
        if key in hidden and not np.array_equal(hidden[key],output):
            raise ArithmeticError('Old top action drifted')
        hidden[key] = output.copy()
        if any(not np.array_equal(queries(cert,bank,k),prev) for k,prev in hidden.items()):
            raise ArithmeticError('Old behavior drift')
        summary.append(dict(key=key,new=new,paid=take,receipt=trace,online=float(np.mean(hits)),
                            final=float((output==goal[states]).mean()),left=int(bank.possible.sum()),
                            equivalent=unique(bank.sealed[key]),
                            versions=int(bank.sealed[key].sum()),n80=next(
                                (i for i,a in enumerate(curve) if a>=.8),17)))
    return summary


def run(seed: int) -> dict:
    rng = np.random.default_rng([seed,16045])
    seen,train,exams = set(),[],([],[])
    checksum = sha256()
    def make(n,novel=False):
        a,b = draw(rng,n,seen if novel else set())
        checksum.update(b.arena.moves.tobytes())
        return a,b
    for j in range(32):
        p = make(5+j%3)[0]
        seen.update(row.tobytes() for row in p.x)
        train.append(p)
    for j in range(24):
        exams[0].append(make(5+j%3,True)[0])
        exams[1].append(make(12+j%5,True)[1])
    responses = fixed(train,exams,int(rng.integers(6)),rng.integers(16,size=32))
    mapping,profiles = int(rng.integers(24)),rng.permutation(6)
    stream = [[make(int(rng.integers(5,8)))[0] for _ in range(16)] for _ in SCHEDULE]
    methods = {}
    for k,path,transfer in [('warm','givens',True),('cold','givens',False),('table','discrete',True)]:
        methods[k] = compete(stream,exams[1],mapping,profiles,path,transfer)
    if methods['warm']!=methods['table']:
        raise ArithmeticError('Discrete and lifted branches diverged')
    return dict(seed=seed,mapping=mapping,profiles=profiles.tolist(),hash=checksum.hexdigest(),
                words=len(seen),arms=responses,adaptive=methods)


def ci(x: np.ndarray) -> list:
    return [float(x.mean()),*np.percentile(x[BOOT].mean(1),[2.5,97.5]).tolist()]


def summary(rows: list) -> dict:
    data = {}
    for task in ['relay','recent']:
        arms = {}
        for name in ARMS:
            a = [r['arms'][name] for r in rows]
            item = [r[task] for r in a]
            d = {k:float(np.mean([r[k] for r in item])) for k in ['online','step','n80']}
            for s in ('short','long'):
                d[s] = {k:float(np.mean([r[s][k] for r in item])) for k in item[0][s]}
            delta = np.array([stream['arms']['givens'][task]['long']['hit']-rec['long']['hit']
                              for stream,rec in zip(rows,item,strict=True)])
            d.update(unmet=sum(r['n80']==33 for r in item),ms=float(np.mean([r['encode_ms'] for r in a])),
                     same=float(np.mean([r['same_state'] for r in a])),givens_minus=ci(delta))
            arms[name] = d
        data[task] = arms
    values = {}
    for name in ('warm','cold','table'):
        by = [r['adaptive'][name] for r in rows]
        new = [i for i,key in enumerate(SCHEDULE) if SCHEDULE.index(key)==i]
        fields = {k:np.array([[r[j][k] for j in new] for r in by]) for k in
                  ['paid','online','final','left','n80','versions']}
        data[name] = {k:v.mean(0).tolist() for k,v in fields.items()}
        data[name]['unmet'] = int(np.sum(fields['n80']==17))
        data[name]['late'] = int(np.sum(fields['final']<.8))
        data[name]['equivalent'] = sum(r[j]['equivalent'] for r in by for j in new)
        values[name] = fields
    data['warm_minus_cold'] = {k:ci((v-values['cold'][k]).mean(1))
                                for k,v in values['warm'].items()}
    data['fourth_to_sixth_vs_first'] = ci(values['warm']['paid'][:,3:].mean(1)-values['warm']['paid'][:,0])
    return data


def main() -> None:
    start = perf_counter()
    rows = [run(s) for s in SEEDS]
    stats = summary(rows)
    out = dict(plan=sha256(PLAN.read_bytes()).hexdigest(),summary=stats,streams=rows,
               noncommutator={k:float(np.linalg.norm(q[1]@q[0]-q[0]@q[1])) for k,q in Q.items()},
               seconds=perf_counter()-start)
    (ROOT/'analysis/results/keel_order.json').write_text(json.dumps(out,allow_nan=False)+'\n')
    for t in ('relay','recent'):
        for k,d in stats[t].items():
            print(t,k,round(d['long']['hit'],4),round(d['long']['pair'],4),
                  round(d['same'],4),d['unmet'],d['givens_minus'])
    for k in ('warm','cold','warm_minus_cold'):
        print(k,stats[k])


if __name__=='__main__':
    main()
