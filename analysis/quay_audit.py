"""Independent E34 A-split and B-carry trace replay. No calls to student or memory routines."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from math import sqrt
from pathlib import Path
import random

import numpy as np
from scipy.special import ndtr

from experiments import quay_trial as A, quay_stream as B
from experiments.loom_study import build, menu, panel, prefix

OUT = A.FILE.with_name('quay_audit.json')
SIGN = np.array(list(product((0,1,-1),repeat=2)))
GROUP = (SIGN!=0)@np.array([1,2])
U,V = np.triu_indices(8,1)
CLIP = .002
POS = np.stack(np.divmod(np.arange(100),10),axis=1)
DIST = np.sqrt(((POS[:,None,:]-POS[None,:,:])**2).sum(-1))
LOCAL = [np.flatnonzero(d<=2.25).tolist() for d in DIST]
EDGES = [np.flatnonzero(d==1).tolist() for d in DIST]
LAGS = (1,2,4,8,16,32)


def sha(p: Path) -> str:
    return sha256(p.read_bytes()).hexdigest()


def unit(x: np.ndarray) -> np.ndarray:
    return x/max(1.e-14,float(np.linalg.norm(x)))


def initialize(white: np.ndarray, deck: np.ndarray, score: np.ndarray) -> None:
    global W, TEST, CHANNEL, TEXT
    W,TEST = white,deck
    CHANNEL = score.argmax(axis=1)
    x = np.exp(score-score.max(axis=1,keepdims=True))
    TEXT = x / np.linalg.norm(x,axis=1,keepdims=True)


def sensor(board, point: int) -> np.ndarray:
    """Rebuild candidate features directly from the current board and its stone list."""
    new,_,libs = board._simulate_stone(point)
    group,_ = board._group_and_liberties(new,point)
    r,c = divmod(point,10)
    data = [np.log1p(libs),np.log1p(len(group)),min(r,c,9-r,9-c),
            sum(board.board[k]==-1 for k in EDGES[point]),
            sum(board.board[k]==1 for k in LOCAL[point]),np.hypot(r-4.5,c-4.5)]
    return np.array(data+[DIST[point,board.move_history[-i]] for i in LAGS])


def initial(key: tuple, bank: dict, prior: np.ndarray | None) -> tuple:
    """Accumulate raw rank-one outer products, bypass triangular factors."""
    m = np.zeros((9,12))
    variance = np.ones((9,12))
    for j,word in enumerate(key):
        addr = int(CHANNEL[word])
        e = np.eye(6)[addr]
        count,scatter = bank.get((j,addr),(0.,np.zeros((6,6))))
        values,vectors = np.linalg.eigh(scatter+.65*np.outer(e,e))
        v = e if values[-1]-values[-2]<1.e-9 else vectors[:,-1]
        if v[addr]<0:
            v = -v
        alpha = .60+.36*count/(1.+count)
        sl = slice(6*j,6*j+6)
        m[:,sl] = SIGN[:,j,None]*sqrt(6*alpha)*v
        variance[:,sl] -= (SIGN[:,j,None]!=0)*alpha
    if prior is None:
        p = 1/sqrt(2)
        n = (SIGN!=0).sum(1)
        w = (p/2)**n*(1-p)**(2-n)
    else:
        w = prior[GROUP]/np.bincount(GROUP)[GROUP]
    return m,np.eye(12)*variance[:,None,:],np.log(w)


def probabilities(logs: np.ndarray) -> np.ndarray:
    z = np.exp(logs-logs.max())
    return z/z.sum()


def pool(logs: np.ndarray) -> np.ndarray:
    return np.eye(4)[GROUP].T@probabilities(logs)


def moments(m: np.ndarray, cov: np.ndarray, x: np.ndarray) -> tuple:
    u = cov@x
    sd = np.sqrt(u@x+.0064)
    w = u/sd[:,None]
    t = (m@x)/sd
    return np.clip(ndtr(t),CLIP,1.-CLIP),t,w


def gains(m: np.ndarray, cov: np.ndarray, posterior: np.ndarray, dx: np.ndarray) -> np.ndarray:
    """Direct unnormalized E[W 1{Y=1}], then compute expected post-update squared norm."""
    x = dx/np.maximum(1.e-14,np.linalg.norm(dx,axis=1,keepdims=True))
    cx = x@cov
    sd = np.sqrt(np.einsum('ijk,jk->ij',cx,x)+.0064)
    t = (m@x.T)/sd
    p = ndtr(t)
    shift = np.exp(-t*t/2)/np.sqrt(2*np.pi)/sd
    moment = (posterior[:,None,None]*(p[:,:,None]*m[:,None,:]+cx*shift[:,:,None])).sum(0)
    start = posterior@m
    y = posterior@p
    rest = start-moment
    return ((moment*moment).sum(1)/np.maximum(y,1.e-12)+
            (rest*rest).sum(1)/np.maximum(1-y,1.e-12)-start@start)


def update(m: np.ndarray, cov: np.ndarray, logs: np.ndarray, delta: np.ndarray, y: int) -> np.ndarray:
    """Only this routine receives a paid bit. Realized hit and hidden targets are excluded."""
    p,t,c = moments(m,cov,unit(delta))
    logs += np.log(p if y else 1-p)
    sign = 2*y-1
    z = sign*t
    r = np.exp(-z*z/2)/np.sqrt(2*np.pi)/ndtr(z)
    m += ((r*sign)[:,None]*c)
    cov -= np.einsum('i,ij,ik->ijk',r*(r+z),c,c)
    return unit(probabilities(logs)@m)


def bitrow(x: np.ndarray) -> bytes:
    """Serialize twelve 6-bit coefficients by concatenating low-to-high coefficient bits."""
    q = np.rint(31*unit(x)).astype(int)+31
    assert q.min()>=0 and q.max()<=62
    bits = ''.join(format(k,'06b')[::-1] for k in q)
    return int(bits,2).to_bytes(9,'big')


def unbit(row: bytes) -> np.ndarray:
    bits = format(int.from_bytes(row,'big'),'072b')
    return unit(np.array([int(bits[i:i+6][::-1],2)-31 for i in range(0,72,6)],float))


def signed(code: bytes, atoms: bytes) -> np.ndarray:
    w = np.zeros(12)
    for j,idx in enumerate(np.frombuffer(code,np.int8).tolist()):
        if idx:
            vector = np.frombuffer(atoms,np.int8,count=6,offset=6*(abs(idx)-1))
            w[6*j:6*j+6] = np.sign(idx)*unit(vector.astype(float))
    return unit(w)


def preview(x: np.ndarray, packed: bool, atoms: bytes) -> tuple:
    if packed:
        row = bitrow(x)
        return row,b'',unbit(row),1,0,0
    indices,extra,close,forced = [],b'',0,0
    for block in x.reshape(2,6):
        if np.linalg.norm(block)<1.e-12:
            indices.append(0)
            continue
        v = unit(block)
        collection = np.frombuffer(atoms+extra,dtype='i1').reshape(-1,6).astype(float)
        if len(collection):
            sims = collection@v / np.linalg.norm(collection,axis=1)
            j = int(np.argmax(abs(sims)))
            if abs(sims[j])>=.96 or len(collection)>=48:
                close += int(abs(sims[j])>=.96)
                forced += int(abs(sims[j])<.96)
                indices.append((j+1)*(1 if sims[j]>=0 else -1))
                continue
        extra += np.rint(127*v).astype('i1').tobytes()
        indices.append(len(collection)+1)
    row = np.array(indices,dtype='i1').tobytes()
    return row,extra,signed(row,atoms+extra),len(extra)//6,close,forced


def decode(rows: list, atoms: bytes, packed: bool) -> np.ndarray:
    return np.stack([unbit(row) if packed else signed(row,atoms) for row in rows])


def execute(job: tuple) -> dict:
    seed,world,data = job
    packed = world=='mixed'
    schedule = (B if packed else A).tasks(seed,world)
    np.testing.assert_array_equal([b for _,_,old,_,b in schedule if not old],data['block'])
    task_words = {v for key,_,_,_,_ in schedule for v in key}
    hold = {v for _,_,_,alt,_ in schedule for pair in alt for v in pair}
    assert not task_words&hold and len(task_words)==48 and len(hold)==24
    archive,atoms,keys,bank,gold,words = [],b'',[],{},[],[]
    prior = np.full(4,.25) if packed else None
    metrics = dict(games=0,actions=0,paid=0,design=0,changed=0,ties=0,old=0,
                   old_rows=0,exams=0,curves=0,final_bytes=0,max_w=0.,max_stat=0.,
                   max_gain_gap=0.,max_posterior=0.,near_ties=0)
    for j,(key,target,old,alt,block) in enumerate(schedule):
        i = len(archive)
        assert old == (key in keys)
        if old:
            w = decode(archive,atoms,packed)[keys.index(key)]
        else:
            w = np.zeros(12)
            m,cov,logs = initial(key,bank,prior)
            start = pool(logs)
        states = [w]
        moves = data['moves'][j]
        fees = hits = changes = 0
        steps = []
        for g in range(2):
            game = seed*1000+2*j+g
            rng = random.Random(game)
            board = prefix(rng)
            for t in range(16):
                a,b,move,white,ask,hit,r,s,y = moves[g*16+t].tolist()
                assert [a,b]==menu(board,rng,2)
                x0,x1 = sensor(board,a),sensor(board,b)
                delta = (x1-x0)@W
                assert move==int(w@delta>0.) and hit==int(move==int(target@delta>0.))
                if old:
                    assert not ask
                else:
                    prob = probabilities(logs)
                    pred = prob@moments(m,cov,unit(delta))[0]
                    assert ask==int(16*g+t<4 or min(pred,1-pred)>=ndtr(-1.25))
                if ask:
                    assert r!=s and board.is_legal(r) and board.is_legal(s)
                    dx = delta
                    if fees<12:
                        trial = menu(board,random.Random(game*100+t),8)
                        points = [a,b]+[h for h in trial if h not in (a,b)][:6]
                        index = list(zip(U,V)).index((points.index(r),points.index(s)))
                        z = np.stack([x0,x1]+[sensor(board,p) for p in points[2:]])
                        options = (z[V]-z[U])@W
                        values = gains(m,cov,prob,options)
                        gap = float(values.max()-values[index])
                        assert gap<1.e-9,(seed,world,j,g,t,gap)
                        metrics['max_gain_gap'] = max(metrics['max_gain_gap'],gap)
                        metrics['ties'] += int((values.max()-values<1.e-9).sum()>1)
                        metrics['design'] += 1
                        dx = options[index]
                    else:
                        assert (r,s)==(a,b)
                    assert y==int(dx@target>0.)
                    estimate = update(m,cov,logs,dx,y)
                    row,addition,z,added,reuse,forced = preview(estimate,packed,atoms)
                    steps.append(float(np.linalg.norm(w-z)))
                    states.append(z)
                    w = z
                    changes += int((a,b)!=(r,s))
                    fees += 1
                else:
                    assert [r,s,y]==[-1]*3
                hits += hit
                board.play((a,b)[move])
                assert menu(board,rng,1)==[white]
                board.play(white)
            board.play(100)
            board.play(100)
            assert board.game_over and len(board.move_history)==66
            metrics['games'] += 1
            metrics['actions'] += 16
        if old:
            metrics['old'] += 1
            continue
        assert fees>=4
        metrics['paid'] += fees
        metrics['changed'] += changes
        keys.append(key)
        words.extend([key,*alt])
        atoms += addition
        archive.append(row)
        size = len(atoms)+sum(map(len,archive))
        assert size<=360
        metrics['final_bytes'] = size
        restored = decode(archive,atoms,packed)
        err = float(np.max(abs(restored-data['final'][:i+1])))
        assert err<1.e-12,(seed,world,j,err)
        metrics['max_w'] = max(metrics['max_w'],err)
        metrics['old_rows'] += i
        if packed:
            final = pool(logs)
            e = float(np.max(abs(np.stack([start,final])-data['posterior'][i])))
            assert e<1.e-8
            metrics['max_posterior'] = max(metrics['max_posterior'],e)
            prior = .72*final+.07
        mass = probabilities(logs)@(SIGN!=0)
        for k,word in enumerate(key):
            v = m[0,k*6:k*6+6]
            if np.linalg.norm(v)>1.e-11:
                addr = k,int(CHANNEL[word])
                n,gram = bank.get(addr,(0.,np.zeros((6,6))))
                bank[addr] = n+mass[k],gram+mass[k]*np.outer(unit(v),unit(v))
        expected = [fees,hits,sum(steps),steps.count(0.),size,added,reuse,forced,*mass,changes]
        e = float(np.max(abs(np.asarray(expected)-data['rows'][i])))
        assert e<1.e-8,(seed,world,j,expected,data['rows'][i].tolist())
        metrics['max_stat'] = max(metrics['max_stat'],e)
        label = TEST[packed]@target>0.
        gold.append(label)
        count = ((np.stack(states)@TEST[packed].T>0.)==label).sum(1)
        assert np.array_equal(count,data['curves'][i,:fees+1])
        assert (data['curves'][i,fees+1:]==-1).all()
        metrics['curves'] += fees+1
        # The cosine of a tensor product factorizes into the product of two cosines.
        x,y = np.array(words).T
        sim = (TEXT[x]@TEXT[x[::5]].T)*(TEXT[y]@TEXT[y[::5]].T)
        select = sim.argmax(1)
        select[::5] = np.arange(i+1)
        metrics['near_ties'] += int(((sim.max(1,keepdims=True)-sim<1.e-12).sum(1)>1).sum())
        matches = (restored[select]@TEST[packed].T>0.).reshape(-1,5,1024)==np.stack(gold)[:,None]
        scores = np.stack((matches[:,0].sum(1),matches[:,1:].sum((1,2))),1)
        assert np.array_equal(scores,data['scores'][i,:i+1]),(seed,world,j,'exam')
        assert np.array_equal(scores[:,0],data['scores'][np.arange(i+1),np.arange(i+1),0])
        metrics['exams'] += (i+1)*5
    assert len(archive)==36
    return metrics


def jobs() -> list:
    series = []
    for script,wx,name in [(A,('partial','stable','both'),'split'),(B,('mixed',),'carry')]:
        meta = json.loads(script.META.read_bytes())
        assert script.lock()==meta['inputs'] and sha(script.FILE)==meta['hash']
        assert list(script.SEEDS)==meta['seeds'] and script.EXAM==meta['exam']
        with np.load(script.FILE,allow_pickle=False) as z:
            for world in wx:
                prefix_name = world+'_'+name+'_'
                items = {k[len(prefix_name):]:z[k] for k in z.files if k.startswith(prefix_name)}
                items['block'] = z[world+'_block']
                for i,seed in enumerate(script.SEEDS):
                    series.append((seed,world,{k:v[i] for k,v in items.items()}))
    return series


def features() -> tuple:
    white,_ = build()
    deck = [panel(script.EXAM,1024)@white for script in (A,B)]
    with np.load(A.b.lang.FILE,allow_pickle=False) as f:
        score = f['scores']
    return white,deck,score


def main() -> None:
    tasks = jobs()
    result = dict(digests={k.name:sha(k) for k in
                          (Path(__file__),A.META,A.FILE,B.META,B.FILE,A.b.lang.FILE)})
    with ProcessPoolExecutor(max_workers=2,initializer=initialize,initargs=features()) as pool:
        for i,(task,row) in enumerate(zip(tasks,pool.map(execute,tasks),strict=True)):
            world = task[1]
            group = result.setdefault(world,dict(people=0))
            group['people'] += 1
            for k,v in row.items():
                group[k] = max(v,group.get(k,0)) if k.startswith('max_') else v+group.get(k,0)
            if i%8==7:
                print(i+1,world,flush=True)
    for world in ('partial','stable','both','mixed'):
        s = result[world]
        s['mean_payload'] = s.pop('final_bytes')/s['people']
        print(world,s)
    if OUT.exists():
        assert json.loads(OUT.read_text())==result
    else:
        with OUT.open('x') as f:
            json.dump(result,f,indent=2,allow_nan=False)


if __name__=='__main__':
    main()
