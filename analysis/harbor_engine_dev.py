"""Development grid on historical E33 boards only, without any new GTP requests."""
from __future__ import annotations

import json

import numpy as np

from experiments import prism_engine as old
from experiments.dune_engine import DATA, AT
from mqr.studies.arc_engine import L,R
from mqr.studies.reef_engine import GoBoard, DIST, CONTACT, NEAR

SCALES = np.array([1.,2.,5.,10.,20.,40.])
K = np.exp(-DIST[None,:,:]/SCALES[:,None,None])
A = CONTACT/CONTACT.sum(1)[:,None]


def field(board):
    s = np.asarray(board.board,float)
    special = np.zeros((100,4))
    done = set()
    for p in np.flatnonzero(s):
        if p in done:
            continue
        group,libs = board._group_and_liberties(board.board,int(p))
        done.update(group)
        special[list(group)] = s[p]*np.array([len(libs)==1,len(libs)==2,
                                               min(5,len(libs))/5.,np.log1p(len(group))])
    weighted = (K@s)
    frac = weighted/(1.+K@np.abs(s))
    diffuse = weighted/np.sqrt(K.sum(2))
    feat = (K@special)/np.sqrt(K.sum(2))[:,:,None]
    return np.column_stack((NEAR@s/4.,s,frac.T,diffuse.T,feat.transpose(1,0,2).reshape(100,-1),special))


def both(history,points):
    b = GoBoard(10)
    for p in history:
        b.play(p)
    x = field(b)
    return np.stack((x[points], (A@x)[points]))


def load():
    raw = json.loads(old.OUT.read_text())
    profiles = []
    for stream in raw['streams'].values():
        sequence = []
        for g in stream['paths']['source']+stream['paths']['bridge']:
            if g['task']==0 or g['review']:
                continue
            for t,e in zip(AT,g['events']):
                if e['buy']:
                    x = both(g['history'][:t],e['choices'])[g['task']-1]
                    rank = np.array(e['ranks'])
                    y = np.sign(rank[R]-rank[L])
                    sequence.append((g['task']-1,x[R]-x[L],y))
        profiles.append(sequence)
    bank = [row for trio in raw['tests'].values() for row in trio]
    xs = np.array([both(r['history'],r['choices']) for r in bank]).transpose(1,0,2,3)
    ranks = np.array([r['ranks'][1:] for r in bank]).transpose(1,0,2)
    labels = np.sign(ranks[:,:,R]-ranks[:,:,L])
    return profiles,xs,labels


def score(data,d,reg):
    paths,xs,ys = data
    results = []
    for path in paths:
        t = path[-1][0]
        hist = []
        for fresh in (True,False):
            H = reg*np.eye(d)
            rhs = H[0].copy()
            predictions = []
            for j,(task,f,y) in enumerate(path):
                if j<24 and fresh:
                    continue
                if j in (24,28,32):
                    predictions.append(np.linalg.solve(H,rhs))
                f = f[:,:d]
                H += f.T@f/120
                rhs += y@f/120
            predictions.append(np.linalg.solve(H,rhs))
            z = xs[t,:,:,:d]@np.array(predictions).T
            ok = (z[:,R,:]>z[:,L,:])==(ys[t,:,:,None]>0)
            hist.append(ok.mean((0,1)))
        results.append((t,np.array(hist)))
    return np.array([np.mean([h for u,h in results if u==t],0) for t in (0,1)])


if __name__=='__main__':
    data = load()
    for d in (8,14,38,42):
        for reg in (.1,1.,4.,16.,64.):
            p = score(data,d,reg)
            print(d,reg,np.round(p.mean(0),4).tolist(),'zero and final by task',np.round(p[:,1,::3],4).tolist(),flush=True)
