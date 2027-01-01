"""E34. Legal 10x10 Go interactions with separate transfer regimes and a bounded student."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from experiments import prism_confirm as b, prism_query as control
from experiments import loom_study as a
from mqr.studies.loom_filter import OrthogonalDelay, unit
from mqr.studies.quay_memory import text_key
from mqr.studies.quay_student import Student
from mqr.studies.tidal_words import ROOT, OUT

SEEDS = tuple(range(34101,34133))
CORE = ('split','cold','coupled','packed','jointpack','nearest')
ARMS = {'partial':CORE+('small','fixed','passive','public'),'stable':CORE,'both':CORE}
FIELDS = ('paid','hits','norm','zero','nbytes','add','reuse','forced','p_board','p_time','changed')
FILE = OUT/'quay_main.npz'
META = FILE.with_suffix('.json')
EXAM = 340021


def lock() -> dict:
    paths = [Path(__file__),ROOT/'analysis/quay_plan.md',ROOT/'mqr/studies/quay_memory.py',
             ROOT/'mqr/studies/quay_student.py',b.lang.FILE,ROOT/'experiments/prism_query.py']
    return {**b.lock(),**{str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest() for p in paths}}


def load() -> tuple:
    channels = b.lang.load()
    with np.load(b.lang.FILE,allow_pickle=False) as z:
        scores = z['scores']
    w,_ = a.build()
    return (channels,scores),w,a.panel(EXAM,1024)@w


def tasks(seed: int, world: str) -> list:
    """Teacher only. Split every subject's phrases and never reveal a change index."""
    if world not in ARMS:
        raise ValueError(world)
    normal = b.schedule(seed,'stable')
    other = b.schedule(seed,'independent')
    flags = b.base.periods(seed,'break')
    form = a.schedule(seed,'related')
    groups = {}
    for (key,_,old),(_,_,_,ids) in zip(normal,form,strict=True):
        if not old:
            for j,k in enumerate(ids):
                groups.setdefault((j,k),[]).append(key[j])
    assert len(groups)==12 and all(len(set(v))==6 for v in groups.values())
    first = random.Random(seed+340990).randrange(2)
    assigned, sequence = {},[]
    for (key,x,old),(alt,y,again),(_,_,_,ids) in zip(normal,other,form,strict=True):
        assert alt==key and old==again
        pairs = [groups[j,k] for j,k in enumerate(ids)]
        teaching = tuple(g[g.index(k)%4] for g,k in zip(pairs,key))
        rewrites = [(u,v) for u in pairs[0][4:] for v in pairs[1][4:]]
        if not old:
            i = len(assigned)
            branch = first if i<18 else 1-first
            changed = flags[i] and world!='stable'
            w = x.copy()
            block = -1
            if changed and world=='partial':
                sl = slice(6*branch,6*branch+6)
                w[sl] = y[sl]
                w = unit(w)
                block = branch
            elif changed:
                w,block = y,2
            assigned[key] = w,block
        w,block = assigned[key]
        sequence.append((teaching,w,old,rewrites,block))
    assert len({r[0] for r in sequence})==36
    assert not {k for r in sequence for k in r[0]} & {k for r in sequence for q in r[3] for k in q}
    return sequence


def episode(s: Student, seed: int, target: np.ndarray, states: list, elapsed: np.ndarray) -> tuple:
    rng = random.Random(seed)
    board = a.prefix(rng)
    memory = OrthogonalDelay(s.mode=='direct')
    for point in board.move_history:
        memory.push(point)
    moves = np.empty((16,9),dtype='i2')
    step = np.zeros(16)
    for t in range(16):
        actual = a.menu(board,rng,2)
        tic = perf_counter()
        past = memory.query(a.LAGS)
        delta = a.raw(board,actual,past) @ a.WHITE
        choice,ask = s.propose(delta)
        query = actual
        contrast = delta
        if ask and s.mode!='passive' and s.belief.n<12:
            pts,x = control.options(board,actual,past,seed*100+t,a.WHITE)
            index = s.design(x)
            query = [pts[control.LEFT[index]],pts[control.RIGHT[index]]]
            contrast = x[index]
        elapsed[0] += perf_counter()-tic
        board.play(actual[choice])
        reply = a.menu(board,rng,1)[0]
        board.play(reply)
        memory.push(actual[choice])
        memory.push(reply)
        label = bool(contrast @ target>0.) if ask else None
        before = perf_counter()
        step[t] = s.settle(label)
        elapsed[1] += perf_counter()-before
        if ask:
            states.append(s.w.copy())
        record = [*query,int(label)] if ask else [-1]*3
        moves[t] = [*actual,choice,reply,int(ask),int(choice==int(delta @ target>0.)),*record]
    board.play(100)
    board.play(100)
    assert board.game_over
    return moves,step


def play(seed: int, stream: list, mode: str) -> dict:
    begin = perf_counter()
    channel,raw = a.FEATURE
    student = Student(channel,{},mode)
    elapsed = np.zeros(3)
    scores = np.zeros((36,36,2),dtype='u2')
    curves = np.full((36,33),-1,'i2')
    all_moves = np.empty((42,32,9),'i2')
    rows,states_final = [],[]
    codes,keys,gold = {},[],[]
    for j,(key,w,old,alt,block) in enumerate(stream):
        student.addresses[key] = text_key(raw[key[0]],raw[key[1]])
        assert student.listen(key)!=old
        states = [student.w.copy()]
        games = [episode(student,seed*1000+2*j+g,w,states,elapsed) for g in range(2)]
        moves = all_moves[j]
        moves[:] = np.concatenate([v[0] for v in games])
        steps = np.concatenate([v[1] for v in games])
        buy = moves[:,4].astype(bool)
        assert buy.sum()==len(states)-1
        if old:
            assert not buy.any()
            student.seal()
            continue
        i = len(rows)
        mem = student.memory
        prev = mem.decoded()
        candidate = student.stage
        mass = student.belief.mass
        student.seal()
        final = mem.decoded()
        if mode!='nearest':
            assert np.array_equal(prev,final[:-1])
        assert np.allclose(final[-1],states[-1],atol=1.e-12,rtol=0.)
        states_final.append(final[-1])
        rows.append((buy.sum(),moves[:,5].sum(),steps.sum(),(steps[buy]==0.).sum(),
                     mem.nbytes,len(candidate.rows),candidate.reuse,candidate.forced,*mass,
                     (buy&(moves[:,:2]!=moves[:,6:8]).any(axis=1)).sum()))
        # The student does not see alt, block or any of these external grades.
        answer = a.EXAM @ w > 0.
        curves[i,:len(states)] = ((a.EXAM @ np.stack(states).T>0.)==answer[:,None]).sum(0)
        gold.append(answer)
        keys.extend([key,*alt])
        for p in [key,*alt]:
            codes[p] = text_key(raw[p[0]],raw[p[1]])
        preds = (mem.read(keys,codes) @ a.EXAM.T > 0.).reshape(-1,5,1024)
        ok = preds==np.stack(gold)[:,None]
        scores[i,:i+1,0] = ok[:,0].sum(1)
        scores[i,:i+1,1] = ok[:,1:].sum((1,2))
        assert scores[i,i,0]==curves[i,int(buy.sum())]
    assert student.paid==int(all_moves[...,4].sum()) and len(student.memory.keys)==36
    elapsed[2] = perf_counter()-begin
    return dict(scores=scores,curves=curves,moves=all_moves,rows=np.array(rows),
                final=np.stack(states_final),elapsed=elapsed)


def one(seed: int) -> dict:
    out = {}
    for world,arms in ARMS.items():
        stream = tasks(seed,world)
        out[world+'_block'] = np.array([v[4] for v in stream if not v[2]],'i1')
        for mode in arms:
            stats = play(seed,stream,mode)
            out.update({world+'_'+mode+'_'+k:v for k,v in stats.items()})
            if seed==SEEDS[0] and mode=='split':
                direct = play(seed,stream,'direct')
                for k in ('moves','curves','scores'):
                    np.testing.assert_array_equal(stats[k],direct[k])
    return out


def main() -> None:
    start = perf_counter()
    inputs = lock()
    records = []
    with ProcessPoolExecutor(max_workers=4,initializer=a.init,initargs=load()) as pool:
        for i,result in enumerate(pool.map(one,SEEDS)):
            records.append(result)
            if i%4==3:
                print(i+1,round(perf_counter()-start,2),flush=True)
    arrays = {k:np.stack([v[k] for v in records]) for k in records[0]}
    assert inputs==lock()
    if FILE.exists():
        with np.load(FILE,allow_pickle=False) as z:
            assert set(z)==set(arrays)
            for k,v in arrays.items():
                if not k.endswith('_elapsed'):
                    np.testing.assert_array_equal(z[k],v,err_msg=k)
    else:
        with FILE.open('xb') as f:
            np.savez_compressed(f,**arrays)
    config = dict(inputs=inputs,hash=sha256(FILE.read_bytes()).hexdigest(),arms=ARMS,
                  seeds=SEEDS,fields=FIELDS,exam=EXAM)
    raw = json.dumps(config,ensure_ascii=False,indent=2,allow_nan=False)
    if META.exists():
        assert raw==META.read_text()
    else:
        META.write_text(raw)


if __name__=='__main__':
    main()
