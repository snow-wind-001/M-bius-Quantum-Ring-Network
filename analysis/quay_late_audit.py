"""Check every E34D aim offer and answer, replaying from public inputs and paid bits only."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random

import numpy as np
from scipy.special import ndtr

from analysis import quay_audit as r
from experiments import quay_late as d

OUT = d.FILE.with_name('quay_late_audit.json')


def late_values(m: np.ndarray, cov: np.ndarray, p: np.ndarray, batch: np.ndarray) -> np.ndarray:
    """Rebuild [28] increases from both truncated moments separately, without clipping."""
    x = batch/np.maximum(1.e-14,np.linalg.norm(batch,axis=1))[:,None]
    v = np.einsum('bij,qj->bqi',cov,x)
    v /= np.sqrt(.0064+np.einsum('bqi,qi->bq',v,x))[:,:,None]
    # m^T x / sd. Compute sd separately from the unscaled covariance.
    sd = np.sqrt(.0064+np.einsum('qi,bij,qj->bq',x,cov,x))
    t = (m@x.T)/sd
    phi = np.exp(-.5*t*t)/np.sqrt(2*np.pi)
    total = np.zeros(len(x))
    for sign in (-1,1):
        partial = ndtr(sign*t)[:,:,None]*m[:,None,:]+(sign*phi[:,:,None])*v
        joint = np.einsum('b,bqi->qi',p,partial)
        total += np.sqrt((joint*joint).sum(1))
    return total-np.linalg.norm(p@m)


def init(white: np.ndarray, deck: np.ndarray, score: np.ndarray) -> None:
    r.initialize(white,deck,score)


def design(board,actual: list,game: int,t: int,query: tuple,m: np.ndarray,
           cov: np.ndarray,prob: np.ndarray,late: bool,stats: dict) -> np.ndarray:
    extra = r.menu(board,random.Random(game*100+t),8)
    options = actual+[p for p in extra if p not in actual][:6]
    assert len(set(options))==8 and all(board.is_legal(x) for x in options)
    pair = tuple(options.index(x) for x in query)
    i = list(zip(r.U,r.V)).index(pair)
    features = np.stack([r.sensor(board,pt) for pt in options])
    contrasts = (features[r.V]-features[r.U])@r.W
    first = r.gains(m,cov,prob,contrasts)
    values = late_values(m,cov,prob,contrasts) if late else first
    if late:
        stats['different_j'] += int(first.max()-first[i]>1.e-9)
        stats['late_gain_over_j'] += float(values[i]-values[first.argmax()])
        stats['late_gain_over_actual'] += float(values[i]-values[0])
    kind = 'late' if late else 'early'
    delta = float(values.max()-values[i])
    assert 0<=delta<1.e-9
    stats[kind+'_peak_gap'] = max(stats[kind+'_peak_gap'],delta)
    stats[kind+'_ties'] += int((values.max()-values<1.e-9).sum()>1)
    stats[kind+'_changed'] += int(query!=tuple(actual))
    stats[kind+'_paid'] += 1
    return contrasts[i]


def execute(job: tuple) -> dict:
    seed,f = job
    lessons = d.b.tasks(seed,'mixed')
    np.testing.assert_array_equal([b for _,_,old,_,b in lessons if not old],f['block'])
    training = {word for key,_,_,_,_ in lessons for word in key}
    held = {word for _,_,_,alt,_ in lessons for key in alt for word in key}
    assert not training&held and len(training)==48 and len(held)==24
    bank,archive,keys,words,truth = {},[],[],[],[]
    prior = np.ones(4)/4
    stats = dict(games=0,actions=0,old=0,paid=0,early_paid=0,late_paid=0,early_changed=0,
                 late_changed=0,early_peak_gap=0.,late_peak_gap=0.,early_ties=0,late_ties=0,
                 different_j=0,late_gain_over_j=0.,late_gain_over_actual=0.,late_offers=0,
                 stricter_declines=0,has_late=0,curves=0,exams=0,old_rows=0,near_ties=0,
                 peak_record=0.,peak_parameter=0.,peak_prior=0.,peak_payload=0)
    for j,(key,target,old,alt,_) in enumerate(lessons):
        assert (key in keys)==old
        i = len(archive)
        if old:
            w = r.unbit(archive[keys.index(key)])
        else:
            w = np.zeros(12)
            m,cov,logs = r.initial(key,bank,prior)
            before = r.pool(logs)
        states, steps = [w],[]
        hits = changes = 0
        for g in (0,1):
            game = seed*1000+2*j+g
            rng = random.Random(game)
            board = r.prefix(rng)
            for t in range(16):
                a,b,move,white,buy,hit,y0,y1,y = f['moves'][j,16*g+t].tolist()
                assert [a,b]==r.menu(board,rng,2)
                x = (r.sensor(board,b)-r.sensor(board,a))@r.W
                assert int(w@x>0.)==move and int(move==int(x@target>0.))==hit
                hits += hit
                if old:
                    assert buy==0
                else:
                    prob = r.probabilities(logs)
                    p = float(prob@r.moments(m,cov,r.unit(x))[0])
                    lower = min(p,1.-p)
                    late = len(steps)>=12
                    ask = lower>=.2 if late else (16*g+t<4 or lower>=ndtr(-1.25))
                    assert buy==int(ask)
                    if late:
                        stats['late_offers'] += 1
                        stats['stricter_declines'] += int(ndtr(-1.25)<=lower<.2)
                if buy:
                    shown = design(board,[a,b],game,t,(y0,y1),m,cov,prob,late,stats)
                    assert int(shown@target>0.)==y
                    ideal = r.update(m,cov,logs,shown,y)
                    blob = r.bitrow(ideal)
                    current = r.unbit(blob)
                    steps.append(float(np.linalg.norm(current-w)))
                    w = current
                    states.append(w)
                    changes += int((a,b)!=(y0,y1))
                else:
                    assert [y0,y1,y]==[-1]*3
                board.play((a,b)[move])
                assert r.menu(board,rng,1)==[white]
                board.play(white)
            board.play(100)
            board.play(100)
            assert board.game_over and len(board.move_history)==66
            stats['games'] += 1
            stats['actions'] += 16
        if old:
            assert not steps
            stats['old'] += 1
            continue
        fees = len(steps)
        assert fees>=4 and len(blob)==9
        stats['paid'] += fees
        stats['has_late'] += int(fees>12)
        archive.append(blob)
        keys.append(key)
        words.extend([key,*alt])
        size = len(b''.join(archive))
        assert size==9*(i+1)<=324
        stats['peak_payload'] = max(stats['peak_payload'],size)
        decoded = np.stack([r.unbit(item) for item in archive])
        error = float(np.max(abs(decoded-f['final'][:i+1])))
        assert error<1.e-12
        stats['peak_parameter'] = max(stats['peak_parameter'],error)
        stats['old_rows'] += i
        posterior = r.pool(logs)
        deviation = float(np.max(abs(np.stack([before,posterior])-f['posterior'][i])))
        assert deviation<1.e-8
        stats['peak_prior'] = max(stats['peak_prior'],deviation)
        prior = .72*posterior+.07
        mass = r.probabilities(logs)@(r.SIGN!=0)
        for k,word in enumerate(key):
            v = m[0,k*6:k*6+6]
            if np.linalg.norm(v)>1.e-11:
                addr = k,int(r.CHANNEL[word])
                n,gram = bank.get(addr,(0.,np.zeros((6,6))))
                bank[addr] = n+mass[k],gram+mass[k]*np.outer(r.unit(v),r.unit(v))
        expected = (fees,hits,sum(steps),steps.count(0.),size,1,0,0,*mass,changes)
        err = float(np.max(abs(np.array(expected)-f['rows'][i])))
        assert err<1.e-8
        stats['peak_record'] = max(stats['peak_record'],err)
        truth.append(r.TEST@target>0.)
        q = ((np.stack(states)@r.TEST.T>0.)==truth[-1]).sum(1)
        assert np.array_equal(q,f['curves'][i,:fees+1]) and (f['curves'][i,fees+1:]==-1).all()
        stats['curves'] += fees+1
        u,v = np.array(words).T
        similarity = (r.TEXT[u]@r.TEXT[u[::5]].T)*(r.TEXT[v]@r.TEXT[v[::5]].T)
        idx = similarity.argmax(1)
        idx[::5] = np.arange(i+1)
        stats['near_ties'] += int(((similarity.max(1,keepdims=True)-similarity<1.e-12).sum(1)>1).sum())
        ok = (decoded[idx]@r.TEST.T>0.).reshape(-1,5,1024)==np.stack(truth)[:,None,:]
        score = np.stack((ok[:,0].sum(1),ok[:,1:].sum((1,2))),1)
        assert np.array_equal(score,f['scores'][i,:i+1])
        assert np.array_equal(score[:,0],f['scores'][np.arange(i+1),np.arange(i+1),0])
        stats['exams'] += 5*(i+1)
    assert len(archive)==36 and stats['early_paid']+stats['late_paid']==stats['paid']
    return stats


def main() -> None:
    meta = json.loads(d.META.read_bytes())
    assert meta['inputs']==d.lock() and meta['hash']==r.sha(d.FILE)
    assert meta['exam']==d.EXAM and meta['seeds']==list(d.SEEDS)
    assert meta['fields']==list(d.q.FIELDS) and 'aim' in meta['modes']
    with np.load(d.FILE,allow_pickle=False) as z:
        key = 'mixed_aim_'
        f = {k[len(key):]:z[k] for k in z.files if k.startswith(key)}
        f['block'] = z['mixed_block']
    jobs = [(seed,{k:v[i] for k,v in f.items()}) for i,seed in enumerate(d.SEEDS)]
    W,_ = r.build()
    exam = r.panel(d.EXAM,1024)@W
    with np.load(d.q.b.lang.FILE,allow_pickle=False) as z:
        terms = z['scores']
    stats = dict(people=len(jobs),hashes={k.name:r.sha(k) for k in
                 (Path(__file__),Path(r.__file__),d.META,d.FILE,d.q.b.lang.FILE)})
    with ProcessPoolExecutor(max_workers=2,initializer=init,initargs=(W,exam,terms)) as pool:
        for j,row in enumerate(pool.map(execute,jobs)):
            for k,v in row.items():
                stats[k] = max(stats.get(k,0),v) if 'peak' in k else stats.get(k,0)+v
            if j%8==7:
                print(j+1,flush=True)
    print(stats)
    if OUT.exists():
        assert json.loads(OUT.read_bytes())==stats
    else:
        with OUT.open('x') as f:
            json.dump(stats,f,indent=2,allow_nan=False)


if __name__=='__main__':
    main()
