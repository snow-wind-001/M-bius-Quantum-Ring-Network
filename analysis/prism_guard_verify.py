"""Replay every E33 board and estimate without the deployed learner or its projection code."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from math import erfc, exp, pi, sqrt
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from experiments.prism_guard import (
    ARMS, DATA, META, SEEDS, STATUS, WORLDS, a, environment, hashes, objects,
)
from mqr.studies.loom_words import LAGS

CHECK = DATA.with_name('prism_guard_verify.json')


def load() -> dict:
    config = json.loads(META.read_bytes())
    assert config['hashes'] == hashes()
    assert config['digest'] == sha256(DATA.read_bytes()).hexdigest()
    with np.load(DATA,allow_pickle=False) as z:
        return {k:z[k] for k in z}


def normalize(x):
    return x/max(np.linalg.norm(x),1.e-14)


def directions(old: list, channels: np.ndarray, key: tuple, use: bool) -> tuple:
    """Form direct outer products, avoiding the production triangular factor."""
    cov = np.eye(12)
    count = []
    for j,item in enumerate(key):
        sl = slice(j*6,j*6+6)
        z = [normalize(v[sl]) for k,v in old if use and channels[k[j]] == channels[item]
             and np.linalg.norm(v[sl]) > 1.e-11]
        n = len(z)
        count.append(n)
        if n:
            X = np.array(z)
            _,sigma,vh = np.linalg.svd(X,full_matrices=False)
            if n==1 or (sigma[0]**2-sigma[1]**2)/n >= 1.e-9:
                alpha = .9*n/(n+.5)
                cov[sl,sl] = (1-alpha)*np.eye(6)+6*alpha*np.outer(vh[0],vh[0])
    return np.stack([np.eye(12),cov]), count


def path(key: np.ndarray, old: np.ndarray, kind: str) -> tuple:
    """Woodbury solve and least-squares residual, unlike the production SPD/SVD plans."""
    if kind == 'free' or not len(old):
        return key,0
    if kind == 'soft':
        v = key-old.T @ np.linalg.solve(old @ old.T+np.eye(len(old))/12,old@key)
        return v/(key@v), 0
    rank = np.linalg.matrix_rank(old,tol=1.e-10)
    if rank >= len(key):
        return None,1
    v = key-old.T @ np.linalg.lstsq(old.T,key,rcond=1.e-12)[0]
    length = np.linalg.norm(v)
    if length < .125:
        return None,2 if length < 1.e-10 else 3
    return v/(key @ v),0


def read_all(cfg, slots, matrix, keys) -> np.ndarray:
    if cfg.kind in ('hard','free','soft'):
        return a.FEATURE.rows(keys,cfg.width)@matrix
    if cfg.kind == 'address':
        channel = a.FEATURE.channel
        return matrix[[6*channel[q]+channel[t] for q,t in keys]]
    out = np.zeros((len(keys),12))
    known = {k:i for i,k in enumerate(slots)}
    if slots and cfg.kind=='nearest':
        sim = a.FEATURE.rows(keys,36) @ a.FEATURE.rows(slots,36).T
        out[:] = matrix[sim.argmax(1)]
    for i,key in enumerate(keys):
        if key in known:
            out[i] = matrix[known[key]]
    return out


def replay(seed: int, transcript: list, cfg, masks, fields, curves, score, flip) -> tuple:
    state = np.zeros((cfg.width,12))
    past, slots, teachers, keys, baseline = [], [], [], [], []
    pointer, course, purchased, ties = 0,0,0,0
    peak = 0.
    shared = cfg.kind in ('soft','free','hard')
    channel = a.FEATURE.channel
    belief = .5
    for j,(key,target,review,extra) in enumerate(transcript):
        w = read_all(cfg,slots,state,[key])[0]
        traj = [w]
        refused = 0
        if not review:
            matrix,counts = directions(past,channel,key,cfg.transfer)
            means = np.zeros((2,12))
            if shared:
                query = a.FEATURE.rows([key],cfg.width)[0]
                K = a.FEATURE.rows([k for k,_ in past],cfg.width)
                u,refused = path(query,K,cfg.kind)
            assert int(fields[course,4]) == refused
            if not refused:
                assert fields[course,12:14].tolist()==counts
        norm = 0.
        actions, bought, outcome = np.unpackbits(masks[j],axis=1)
        for g in range(2):
            rng = random.Random(seed*1000+2*j+g)
            board = a.prefix(rng)
            for step in range(16):
                i = 16*g+step
                pair = a.menu(board,rng,2)
                raw = a.raw(board,pair,[board.move_history[-k] for k in LAGS])@a.WHITE
                x = normalize(raw)
                action = int(actions[i])
                y = action if outcome[i] else 1-action
                assert int(raw@target > 0) == y
                observed = float(w @ x)
                if int(observed>0) != action:
                    assert abs(observed) < 1.e-9, (seed,cfg,j,i,observed)
                    ties += 1
                board.play(pair[action])
                board.play(a.menu(board,rng,1)[0])
                if review or refused:
                    assert not bought[i]
                    continue
                z = matrix @ x
                stdev = np.sqrt(z@x+.08**2)
                margin = (means@x)/stdev
                confidence = abs((1-belief)*margin[0] + belief*margin[1])
                assert bool(bought[i]) == (i<4 or confidence<=1.25)
                if not bought[i]:
                    continue
                purchased += 1
                sign = 2*y-1
                prob = .5+sign*.47*np.array([normalize(b)@x for b in means])
                belief = .01+.98*belief*prob[1]/((1-belief)*prob[0]+belief*prob[1])
                for h in (0,1):
                    t = sign*margin[h]
                    r = (sqrt(2/pi)*exp(-t*t/2)/erfc(-t/sqrt(2)) if t>=-18 else
                         -t-1/t+2/t**3-10/t**5+74/t**7)
                    v = z[h]/stdev[h]
                    means[h] += sign*r*v
                    matrix[h] -= r*(r+t)*np.outer(v,v)
                intended = (1-belief)*normalize(means[0])+belief*normalize(means[1])
                if shared:
                    change = np.outer(u,intended-query@state)
                    norm += np.linalg.norm(change)
                    state += change
                else:
                    if cfg.kind == 'address':
                        pos = 6*channel[key[0]]+channel[key[1]]
                    elif key in slots:
                        pos = slots.index(key)
                    elif len(slots)<cfg.width:
                        pos = len(slots)
                        slots.append(key)
                    else:
                        pos = pointer
                        slots[pos] = key
                        pointer = (pointer+1)%cfg.width
                    norm += np.linalg.norm(intended-state[pos])
                    state[pos] = intended
                w = intended
                traj.append(w)
            board.play(100)
            board.play(100)
            assert board.game_over and len(board.move_history)==66
        if review:
            continue
        assert int(fields[course,0]) == len(traj)-1 == int(bought.sum())
        assert int(fields[course,1]) == int(outcome.sum())
        peak = max(peak,abs(norm-fields[course,8]),abs(np.linalg.norm(state)-fields[course,11]))
        assert peak < 1.e-6
        labels = a.EXAM @ target > 0.
        path_scores = ((np.array(traj) @ a.EXAM.T > 0.) == labels).sum(1)
        assert np.array_equal(path_scores,curves[course,:len(traj)])
        if not refused:
            past.append((key,w))
        teachers.append(labels)
        keys.extend([key,*extra])
        predictions = (read_all(cfg,slots,state,keys) @ a.EXAM.T > 0).reshape(-1,5,1024)
        baseline.append(predictions[-1].copy())
        for bits,record in ((predictions == np.stack(teachers)[:,None],score),
                            (predictions != np.stack(baseline),flip)):
            actual = np.column_stack((bits[:,0].sum(1),bits[:,1:].sum((1,2))))
            assert np.array_equal(actual,record[course,:course+1])
        course += 1
    return purchased,peak,ties


def worker(data: tuple) -> tuple:
    seed, item = data
    n,err,ties = 0,0.,0
    for i,world in enumerate(WORLDS):
        transcript = environment(seed,world)
        for j,cfg in enumerate(ARMS.values()):
            r = replay(seed,transcript,cfg,*(item[k][i,j] for k in
                                              ('mask','fields','curves','scores','flips')))
            n += r[0]
            err = max(err,r[1])
            ties += r[2]
    return n,err,ties


def main() -> None:
    data = load()
    tic = perf_counter()
    jobs = [(s,{k:v[i] for k,v in data.items()}) for i,s in enumerate(SEEDS)]
    with ProcessPoolExecutor(max_workers=3,initializer=a.init,initargs=objects()) as pool:
        out = []
        for i,r in enumerate(pool.map(worker,jobs)):
            out.append(r)
            if i%4==3:
                print(i+1,round(perf_counter()-tic,2),flush=True)
    count = len(SEEDS)*len(WORLDS)*len(ARMS)
    result = dict(games=count*84,actions=count*84*16,paid=sum(r[0] for r in out),
                  max_norm_error=max(r[1] for r in out),tie_signs=sum(r[2] for r in out),
                  sources={p.name:sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),META)})
    if CHECK.exists():
        assert json.loads(CHECK.read_bytes())==result
    else:
        with CHECK.open('x') as f:
            json.dump(result,f,indent=2)
    print(result)


if __name__=='__main__':
    main()
