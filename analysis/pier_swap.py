"""Replay only purchased evidence on fixed boards. Decompose the diagonal without additive assumptions."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import random

import numpy as np

from experiments import pier_confirm as a
from experiments.pier_trial import b,q
from analysis.pier_score import verify,groups,FRESH
from analysis.loom_score import interval
from analysis.prism_score import average

ARMS = ('spread','fresh')
FILE = q.OUT/'pier_swap.json'


def play(seed: int, source: str, moves: np.ndarray, expected: np.ndarray) -> np.ndarray:
    lessons = b.tasks(seed,'mixed')
    students = [a.build(k,q.a.FEATURE[0]) for k in ARMS]
    features = q.a.FEATURE[1]
    rows = []
    for j,(key,w,old,_,_) in enumerate(lessons):
        if old:
            assert not moves[j,:,4].any()
            continue
        for s in students:
            s.addresses[key] = q.text_key(features[key[0]],features[key[1]])
            assert s.listen(key)
        hits = np.zeros(2)
        reads = [np.zeros((2,12))]
        for step,log in enumerate(moves[j]):
            if step%16==0:
                board = q.a.prefix(random.Random(seed*1000+2*j+step//16))
            u,v,who,reply,paid,ok,x,y,z = log.tolist()
            past = [board.move_history[-i] for i in q.a.LAGS]
            delta = q.a.raw(board,[u,v],past)@q.a.WHITE
            action = np.array([int(s.w@delta>0.) for s in students])
            assert action[ARMS.index(source)]==who and (who==int(delta@w>0.))==ok
            hits += action==int(delta@w>0.)
            if paid:
                query = q.a.raw(board,[x,y],past)@q.a.WHITE
                assert int(query@w>0.)==z
                for s in students:
                    s.propose(query,force=True)
                    s.settle(bool(z))
                reads.append(np.stack([s.w for s in students]))
            else:
                assert (x,y,z)==(-1,-1,-1)
                for s in students:
                    s.propose(delta)
                    s.settle(None)
            board.play((u,v)[who])
            board.play(reply)
            if step%16==15:
                board.play(100)
                board.play(100)
                assert board.game_over
        for s in students:
            s.seal()
        curve = ((np.stack(reads)@q.a.EXAM.T>0.)==(q.a.EXAM@w>0.)).sum(2).T
        np.testing.assert_array_equal(curve[ARMS.index(source)],expected[len(rows),:len(reads)])
        last_miss = np.where(curve<820,np.arange(len(reads)),-1).max(1)
        stable = np.where(curve[:,-1]>=820,1+last_miss,33)
        shared = np.pad(curve,((0,0),(0,33-len(reads))),constant_values=-1)
        rows.append(np.column_stack([stable,hits/32,curve[:,-1]/1024,np.full(2,len(reads)-1),shared]))
    return np.stack(rows)


def worker(job: tuple) -> np.ndarray:
    seed,data = job
    return np.stack([play(seed,name,*pair) for name,pair in zip(ARMS,data,strict=True)])


def terms(m: np.ndarray, mask: np.ndarray) -> dict:
    aa,ab,ba,bb = [average(y,mask) for y in (m[:,0,:,0],m[:,0,:,1],m[:,1,:,0],m[:,1,:,1])]
    solver = ((aa-ab)+(ba-bb))/2
    evidence = ((aa-ba)+(ab-bb))/2
    np.testing.assert_allclose(solver+evidence,aa-bb,atol=1.e-12)
    return dict(means=[float(x.mean()) for x in (aa,ab,ba,bb)],total=interval(aa-bb),
                solver=interval(solver),evidence=interval(evidence),
                solver_on_experience=interval(aa-ab),solver_on_cold=interval(ba-bb))


def main() -> None:
    verify(a.FILE,a.lock(),a.SEEDS,a.EXAM)
    features,white,_ = q.load()
    args = features,white,q.a.panel(a.EXAM,1024)@white
    with np.load(a.FILE,allow_pickle=False) as z:
        g = groups(z['block'])
        rows = [(z[k+'_moves'],z[k+'_curves']) for k in ARMS]
        jobs = [(seed,[(m[i],v[i]) for m,v in rows]) for i,seed in enumerate(a.SEEDS)]
    with ProcessPoolExecutor(max_workers=2,initializer=q.a.init,initargs=args) as pool:
        data = np.stack(list(pool.map(worker,jobs)))
    m = data[...,3].min(1,keepdims=True).astype(int)
    fixed = np.take_along_axis(data[...,4:],m[...,None],axis=-1)[...,0]/1024.
    assert np.all(fixed>=0.)
    out = dict(hash=sha256(a.FILE.read_bytes()).hexdigest(),seeds=a.SEEDS,
               order=['experienced_on_experienced','cold_on_experienced',
                      'experienced_on_cold','cold_on_cold'])
    out['seeds'] = list(a.SEEDS)
    for k in ('whole','one','two','other','two_first','two_rest'):
        out[k] = {v:terms(x,g[k]) for v,x in zip(('stable','online','final','common'),
                                                   [data[...,i] for i in range(3)]+[fixed],strict=True)}
        print(k,out[k]['stable'])
    if FILE.exists():
        assert json.loads(FILE.read_text())==out
    else:
        with FILE.open('x') as f:
            json.dump(out,f,indent=2,allow_nan=False)


if __name__=='__main__':
    main()
