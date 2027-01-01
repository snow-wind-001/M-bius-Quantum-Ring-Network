"""Independently acting paid Go students and withheld evaluations. The student never sees the deck."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from experiments import quay_stream as b, quay_trial as q
from mqr.studies.loom_filter import OrthogonalDelay
from mqr.studies.quay_memory import text_key
from mqr.studies.pier_student import Pier, POLICIES

def episode(s: Pier, seed: int, target: np.ndarray, states: list, elapsed: np.ndarray,
            audit: np.ndarray | None) -> tuple:
    rng = random.Random(seed)
    board = q.a.prefix(rng)
    memory = OrthogonalDelay(False)
    for point in board.move_history:
        memory.push(point)
    moves = np.empty((16,9),dtype='i2')
    step = np.zeros(16)
    for t in range(16):
        actual = q.a.menu(board,rng,2)
        tic = perf_counter()
        past = memory.query(q.a.LAGS)
        delta = q.a.raw(board,actual,past) @ q.a.WHITE
        choice,ask = s.propose(delta)
        query = actual
        contrast = delta
        if ask and (s.belief.n<12 or s.variant not in ('carry','confident')):
            pts,x = q.control.options(board,actual,past,seed*100+t,q.a.WHITE)
            index = s.select(x,seed*100+t+97000000)
            query = [pts[q.control.LEFT[index]],pts[q.control.RIGHT[index]]]
            contrast = x[index]
        if audit is not None:
            audit[t,:2] = s.belief.pi[0],s.belief.n
            if s.diagnostics is not None:
                audit[t,2:6] = s.diagnostics
        elapsed[0] += perf_counter()-tic
        board.play(actual[choice])
        reply = q.a.menu(board,rng,1)[0]
        board.play(reply)
        memory.push(actual[choice])
        memory.push(reply)
        label = bool(contrast @ target>0.) if ask else None
        before = perf_counter()
        step[t] = s.settle(label)
        elapsed[1] += perf_counter()-before
        if ask:
            audit[t,6] = s.belief.pi[0]
            states.append(s.w.copy())
        record = [*query,int(label)] if ask else [-1]*3
        moves[t] = [*actual,choice,reply,int(ask),int(choice==int(delta @ target>0.)),*record]
    board.play(100)
    board.play(100)
    assert board.game_over
    return moves,step


def play(seed: int, lessons: list, s: Pier) -> dict:
    tic = perf_counter()
    _,scores = q.a.FEATURE
    trials = np.empty((42,32,9),'i2')
    panel = np.zeros((36,36,2),'u2')
    curve = np.full((36,33),-1,'i2')
    probs,rows,weights = [],[],[]
    audit = np.full((36,32,7),-1.)
    time = np.zeros(3)
    truth,keys,addresses = [],[],{}
    for j,(key,w,old,alt,_) in enumerate(lessons):
        s.addresses[key] = text_key(scores[key[0]],scores[key[1]])
        assert s.listen(key)!=old
        estimates = [s.w.copy()]
        before = s.prior.copy()
        initial = None if old else s.pooled()
        games = [episode(s,seed*1000+2*j+k,w,estimates,time,
                         None if old else audit[len(rows),16*k:16*k+16]) for k in range(2)]
        steps = np.concatenate([v[1] for v in games])
        trials[j] = moves = np.concatenate([v[0] for v in games])
        buy = moves[:,4]>0
        if old:
            assert not buy.any()
            s.seal()
            np.testing.assert_array_equal(before,s.prior)
            continue
        n = len(rows)
        assert buy.sum()==s.belief.n==len(estimates)-1
        mass = s.belief.mass
        probs.append(np.stack([initial,s.pooled()]))
        s.seal()
        committed = s.memory.decoded()
        weights.append(estimates[-1])
        assert np.allclose(committed,np.stack(weights),atol=1.e-13,rtol=0.)
        rows.append((buy.sum(),moves[:,5].sum(),steps.sum(),(steps[buy]==0.).sum(),
                     s.memory.nbytes,1,0,0,*mass,(buy&(moves[:,:2]!=moves[:,6:8]).any(1)).sum()))
        truth.append(q.a.EXAM @ w>0.)
        curve[n,:len(estimates)] = ((q.a.EXAM@np.stack(estimates).T>0.)==truth[-1][:,None]).sum(0)
        keys.extend([key,*alt])
        for a,b in [key,*alt]:
            addresses[a,b] = text_key(scores[a],scores[b])
        # The evaluation service has a separate, never-trained text address book.
        pred = (s.memory.read(keys,addresses)@q.a.EXAM.T>0.).reshape(-1,5,1024)
        ok = pred==np.stack(truth)[:,None]
        panel[n,:n+1,0] = ok[:,0].sum(1)
        panel[n,:n+1,1] = ok[:,1:].sum((1,2))
    assert s.paid==trials[...,4].sum() and s.memory.nbytes==324
    time[2] = perf_counter()-tic
    return dict(audit=audit,scores=panel,moves=trials,curves=curve,rows=np.array(rows),elapsed=time,
                posterior=np.array(probs),final=np.array(weights))



def run(path: Path, inputs: dict, seeds: tuple, exam: int, fn, jobs: int = 3) -> dict:
    """Replay verifies all non-timing data. Protect the original archive and its input hashes."""
    features,white,_ = q.load()
    args = features,white,q.a.panel(exam,1024)@white
    values = []
    begin = perf_counter()
    with ProcessPoolExecutor(max_workers=jobs,initializer=q.a.init,initargs=args) as pool:
        for i,data in enumerate(pool.map(fn,seeds)):
            values.append(data)
            if i%4==3:
                print(i+1,round(perf_counter()-begin,2),flush=True)
    results = {k:np.stack([d[k] for d in values]) for k in values[0]}
    assert all(sha256((q.ROOT/p).read_bytes()).hexdigest()==v for p,v in inputs.items())
    if path.exists():
        with np.load(path,allow_pickle=False) as z:
            assert set(z)==set(results)
            for k,v in results.items():
                if not k.endswith('_elapsed'):
                    np.testing.assert_array_equal(z[k],v,err_msg=k)
    else:
        with path.open('xb') as f:
            np.savez_compressed(f,**results)
    cfg = dict(inputs=inputs,hash=sha256(path.read_bytes()).hexdigest(),
               seeds=seeds,fields=q.FIELDS,exam=exam)
    text = json.dumps(cfg,indent=2)
    meta = path.with_suffix('.json')
    if meta.exists():
        assert text==meta.read_text()
    else:
        with meta.open('x') as f:
            f.write(text)
    return results


def lock(*names: str) -> dict:
    files = [Path(__file__),q.ROOT/'mqr/studies/pier_student.py',
             q.ROOT/'mqr/studies/quay_late.py',*(q.ROOT/n for n in names)]
    return {**b.lock(),**{str(p.relative_to(q.ROOT)):sha256(p.read_bytes()).hexdigest() for p in files}}


def dev(seed: int) -> dict:
    out = {}
    lessons = b.tasks(seed,'mixed')
    out['block'] = np.array([row[4] for row in lessons if not row[2]],'i1')
    for arm in POLICIES:
        result = play(seed,lessons,Pier(q.a.FEATURE[0],{},arm))
        out.update({arm+'_'+k:v for k,v in result.items()})
    return out


if __name__=='__main__':
    run(q.OUT/'pier_dev.npz',lock('analysis/pier_dev_plan.md'),tuple(range(34401,34413)),340024,dev)
