"""Independent E33B replay. Direct covariances, log likelihoods, exact histories, no live student."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from math import erfc, pi, sqrt, log
from itertools import combinations
import random

import numpy as np

from experiments import prism_confirm as exp
from experiments.loom_study import build, menu, panel, prefix, raw, LAGS
from mqr.studies.loom_filter import ratio
from analysis.prism_score import FRESH, slices, interval

PATH = exp.FILE.with_name('prism_replay.json')


def norm(x):
    return x / max(1.e-14,np.linalg.norm(x))


def component(key, hist):
    directions = []
    v = []
    for j,ch in enumerate(key):
        e = np.eye(6)[int(CHANNEL[ch])]
        scatter, mass = hist.get((j,int(CHANNEL[ch])),(np.zeros((6,6)),0.))
        t, axes = np.linalg.eigh(scatter+.65*np.outer(e,e))
        u = axes[:,-1] if t[-1]-t[-2]>=1.e-9 else e
        if u @ e < 0:
            u *= -1
        a = .6+.36*mass/(1+mass)
        directions.append(sqrt(6*a)*u)
        v.extend([1.-a]*6)
    m = np.zeros((5,12))
    m[1:,:6] = np.array([1,1,-1,-1])[:,None]*directions[0]
    m[1:,6:] = np.array([1,-1,1,-1])[:,None]*directions[1]
    return m,np.stack([np.eye(12)]+[np.diag(v)]*4)


def init(channels, white, test):
    global CHANNEL, W, X
    CHANNEL,W,X = channels,white,test


def verify_query(board, game, step, actual, expected, m, C, prob, floor, cold_only=False):
    """Recover all menus and recompute each conditional moment using covariance matrices."""
    other = menu(board,random.Random(game*100+step),8)
    pts = actual+[v for v in other if v not in actual][:6]
    hist = [board.move_history[-d] for d in LAGS]
    pairs = list(combinations(pts,2))
    rows = np.zeros((8,12))
    for j in range(1,8):
        rows[j] = raw(board,[pts[0],pts[j]],hist)
    i,j = np.triu_indices(8,1)
    x = (rows[j]-rows[i]) @ W
    x /= np.maximum(np.linalg.norm(x,axis=1)[:,None],1.e-14)
    cx = x @ C
    sd = np.sqrt((x*cx).sum(-1)+.08**2)
    t = (m @ x.T)/sd
    p = np.array([.5*erfc(-z/sqrt(2.)) for z in t.ravel()]).reshape(t.shape)
    h = np.exp(-.5*t*t)/sqrt(2*pi)/sd
    moment = m[:,None,:]*p[:,:,None]+cx*h[:,:,None]
    def benefit(weights):
        one = weights@p
        a = (weights[:,None,None]*moment).sum(0)
        b = weights@m-a
        # The baseline cancels in the argmax but not in a relative improvement constraint.
        return (np.sum(a*a,1)/np.maximum(one,1.e-12)+np.sum(b*b,1)/np.maximum(1-one,1.e-12)
                -np.sum((weights@m)**2))
    value = benefit(np.eye(5)[0] if cold_only else prob)
    idx = pairs.index(tuple(expected))
    if floor is not None:
        chosen,free,ratio_value = floor
        assert chosen==idx and value.max()-value[int(free)] < 1.e-9
        if ratio_value>=0:
            cold = benefit(np.eye(5)[0])
            assert cold[idx]>=.9*cold.max()-1.e-9
            np.testing.assert_allclose(ratio_value,cold[idx]/cold.max(),atol=1.e-9)
            value[cold<.9*cold.max()-1.e-10] = -np.inf
    assert value.max()-value[idx] < 1.e-9
    return x[idx]


def replay(job):
    seed,world,trace = job
    moves,curve,outs,losses,cold,*extra = trace
    history,bank = {},{}
    maximum = 0.
    metrics = []
    for j,(key,target,old) in enumerate(exp.schedule(seed,world)):
        logs = np.log([.5]+[.125]*4)
        ll = np.zeros(5)
        m,C = component(key,bank)
        w = history[key] if old else np.zeros(12)
        states = [w.copy()]
        first = 33
        switched = dropped = spent = active = diverged = shared = 0
        on = False
        g = .5
        for game in range(2):
            rng = random.Random(seed*1000+2*j+game)
            b = prefix(rng)
            for k,event in enumerate(moves[j,game].tolist()):
                i = 16*game+k
                u,v,choice,white,buy,hit = event
                assert menu(b,rng,2)==[u,v]
                x = raw(b,[u,v],[b.move_history[-d] for d in LAGS]) @ W
                assert bool(choice)==bool(w@x>0.) and (choice==int(x@target>0.))==bool(hit)
                if not old:
                    active += int(on)
                    if not switched and cold is not None:
                        assert np.array_equal(event,cold[j,game,k]),(seed,world,j,game,k)
                        shared += 1
                        if extra:
                            np.testing.assert_array_equal(extra[0][j,game,k],extra[1][j,game,k])
                    diverged += int(choice!=int(m[0]@x>0.))
                    x = norm(x)
                    proj = C@x
                    sd = np.sqrt(proj@x+.08**2)
                    score = (m@x)/sd
                    p = np.clip([.5*erfc(-t/sqrt(2.)) for t in score],.002,.998)
                    bprob = np.exp(logs)
                    estimate = bprob@p if on else p[0]
                    assert bool(buy)==(i<4 or min(estimate,1-estimate)>=.5*erfc(1.25/sqrt(2)))
                    if buy:
                        spent += 1
                        y = choice if hit else 1-choice
                        if extra:
                            qa,qb,y = extra[0][j,game,k].tolist()
                            assert b.is_legal(qa) and b.is_legal(qb) and qa!=qb
                            if spent<=12:
                                floor = extra[1][j,game,k] if cold is None and len(extra)>1 else None
                                if floor is not None:
                                    assert (floor[2]<0)==on
                                x = verify_query(b,seed*1000+2*j+game,k,[u,v],[qa,qb],
                                                 m,C,bprob,floor,cold_only=cold is not None)
                            else:
                                assert [u,v]==[qa,qb]
                            assert int(x@target>0.)==y
                            proj = C@x
                            sd = np.sqrt(proj@x+.08**2)
                            score = (m@x)/sd
                            p = np.clip([.5*erfc(-t/sqrt(2.)) for t in score],.002,.998)
                        ll += np.log(p if y else 1-p)
                        logs = np.log([.5]+[.125]*4)+ll
                        logs -= np.logaddexp.reduce(logs)
                        new = np.logaddexp.reduce(logs[1:])-logs[0] >= log(10)
                        if new and not on:
                            first = min(first,spent)
                            switched += 1
                        if on and not new:
                            dropped += 1
                        on = new
                        g = np.exp(logs[1:]).sum()
                        t = (2*y-1)*score
                        r = np.array([ratio(float(v)) for v in t])
                        m += (2*y-1)*(r/sd)[:,None]*proj
                        z = r*(r+t)/sd**2
                        C -= z[:,None,None]*proj[:,None,:]*proj[:,:,None]
                        w = norm(np.exp(logs)@m if on else m[0])
                        states.append(w.copy())
                else:
                    assert not buy
                b.play([u,v][choice])
                assert white==menu(b,rng,1)[0]
                b.play(white)
            b.play(100)
            b.play(100)
            assert b.game_over and len(b.move_history)==66
        truth = X @ target > 0.
        scored = ((X@np.stack(states).T>0.)==truth[:,None]).sum(0)
        np.testing.assert_array_equal(scored,curve[j,:len(states)])
        assert np.all(curve[j,len(states):]==-1)
        maximum = max(maximum,float(max(abs(outs[j]-w))))
        if old:
            continue
        probs = np.log([.5]+[.125]*4)+ll
        expected = -np.logaddexp.reduce(probs)
        if losses is not None:
            np.testing.assert_allclose(np.r_[-ll,expected],losses[j],rtol=0,atol=1.e-8)
        history[key] = w
        for idx,letter in enumerate(key):
            u = norm(m[0,6*idx:6*idx+6])
            code = (idx,int(CHANNEL[letter]))
            a,mass = bank.get(code,(np.zeros((6,6)),0.))
            bank[code] = (a+g*np.outer(u,u),mass+g)
        metrics.append((switched>0,dropped>0,on,active/32,diverged/32,first,spent,shared))
    assert maximum<1.e-8
    return np.array(metrics),maximum


def main() -> None:
    matrix,_ = build()
    x = panel(330022,1024)@matrix
    output = dict(hash=sha256(exp.FILE.read_bytes()).hexdigest())
    with np.load(exp.FILE,allow_pickle=False) as rawdata, ProcessPoolExecutor(
            max_workers=3,initializer=init,initargs=(exp.lang.load(),matrix,x)) as pool:
        assert json.loads(str(rawdata['inputs']))==exp.lock()
        for world in exp.WORLDS:
            keys = ['guarded_'+k for k in ('moves','curve','w','loss')]+['reset_moves']
            arrays = [rawdata[world+'_'+k] for k in keys]
            jobs = [(seed,world,items) for seed,items in zip(exp.SEEDS,zip(*arrays),strict=True)]
            runs = list(pool.map(replay,jobs))
            y = np.stack([r[0] for r in runs])
            results = dict(max_error=max(r[1] for r in runs),purchases=int(y[:,:,6].sum()))
            for part,mask in slices(exp.SEEDS,world).items():
                s = {}
                for j,name in enumerate(('ever','dropped','end','actions','different','first','fee')):
                    s[name] = interval((mask*y[:,:,j]).sum(1)/mask.sum(1))
                s.update(count=int(mask.sum()),entered=int((mask*y[:,:,0]).sum()))
                results[part] = s
            output[world] = results
            print(world, results['max_error'], results['whole'])
    if PATH.exists():
        assert output==json.loads(PATH.read_text())
    else:
        PATH.write_text(json.dumps(output,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
