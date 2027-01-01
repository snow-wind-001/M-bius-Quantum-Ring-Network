"""E35 development only. Search calibrated spatial features on the E34 archive."""
from __future__ import annotations

import json
import numpy as np

from experiments import harbor_engine as old
from experiments.dune_engine import AT
from mqr.studies.arc_engine import L, R
from mqr.studies.harbor_engine import features, AVERAGE, KERNEL
from mqr.studies.reef_engine import EDGE, CONTACT, DIST, GoBoard, Delay


def enriched(b, d):
    x = features(b,d)
    s = np.array(b.board,float)
    e = 1.-np.abs(s)
    f = x[:,2:8]
    close = CONTACT@s
    alive = np.zeros(100)
    for i in np.flatnonzero(s):
        _,libs = b._group_and_liberties(b.board,int(i))
        alive[i] = s[i]*min(3,len(libs))/3.
    diff = KERNEL[1:4]@s
    adj = CONTACT@alive
    features1 = np.column_stack([alive,close,adj,CONTACT@np.abs(s),e,1.*(EDGE==0),
                                 np.tanh(diff.T),np.tanh(2*diff.T),np.tanh(.5*diff.T)])
    scores = np.column_stack([f[:,[0,2,4]],np.tanh(.7*diff.T),adj/3])
    features2 = np.column_stack([scores*t[:,None] for t in
                                (e,1.*(EDGE==0),np.minimum(EDGE,2)/2.,CONTACT@np.abs(s)/4.)])
    pressure = alive.copy()
    wave = []
    for j in range(10):
        pressure = alive+e*(AVERAGE@pressure)
        if j in (0,1,3,5,9): wave.extend([pressure,np.tanh(3*pressure)])
    extra = np.column_stack([*wave,KERNEL[2]@alive/4.,KERNEL[1]@alive/3.,
                             np.tanh(2.*AVERAGE@alive)])
    return np.column_stack((x,features1,features2,extra))


def point(history,ids):
    b,d = GoBoard(10),Delay(8)
    for p in history:
        b.play(p)
        d.push(p)
    x = enriched(b,d)
    return np.stack([x[ids],(AVERAGE@x)[ids]])


def load():
    raw = json.loads(old.OUT.read_text())
    paths = []
    for seed in old.SEEDS:
        row = raw['streams'][str(seed)]
        chain = []
        for g in row['paths']['common']+row['paths']['passive']:
            if g['task']==0:continue
            for t,e in zip(AT,g['events']):
                if e['buy']:
                    x = point(g['history'][:t],e['pool'][:16])
                    y = np.array(e['ranks'])
                    chain.append((x,y[R]-y[L]))
        paths.append((row['order'][0]-1,np.array([x for x,_ in chain]),np.array([y for _,y in chain])))
    bank = [r for v in raw['tests'].values() for r in v]
    exam = np.array([point(r['history'],r['choices']) for r in bank]).transpose(1,0,2,3).copy()
    labels = np.array([v['ranks'][1:] for v in bank]).transpose(1,0,2)
    return paths,exam,labels[:,:,R]>labels[:,:,L]


def solve(z,y,reg,prior,method):
    f = (z[:,R]-z[:,L]).reshape(-1,z.shape[-1])
    labels = np.sign(y).ravel()
    h = reg.copy()
    rhs = h@prior
    if method=='ridge':
        h += f.T@f/120
        rhs += labels@f/120
        return np.linalg.solve(h,rhs),h
    w = prior.copy()
    for _ in range(15):
        p = 1./(1.+np.exp((4*(f@w)*labels).clip(-80,80)))
        coeff = p*(1.-p)
        h = reg+(f.T*coeff)@f/120
        w += .45*np.linalg.solve(h,rhs-reg@w+((labels*p)@f)/480)
    return w,h


def score(data,dim,lam,method,prec,blend):
    paths,test,labels = data
    vs = []
    for s,x,y in paths:
        t = 1-s
        x = x[...,:dim]
        reg = np.eye(dim)*lam
        prior = np.eye(dim)[0]
        v,h = solve(x[:24,s],y[:24],reg,prior,method)
        u,hh = solve(x[24:,t],y[24:],reg+prec*(h-reg),v,method)
        z = []
        for j,w in ((s,v),(t,u)):
            f = test[j,:,:,:dim]+blend*(test[j,:,:,:dim]-test[1-j,:,:,:dim])
            scores = f@w
            z.append((scores[:,R]>scores[:,L])==labels[j])
        c = labels[0]!=labels[1]
        both = z[0]&z[1]
        vs.append([z[0].mean(),z[1].mean(),z[1][c].mean(),both[c].mean(),both[~c].mean(),z[1][~c].mean()])
    return np.array(vs)


if __name__=='__main__':
    data = load()
    print(data[1].shape,flush=True)
    for method in ('ridge','logit'):
        for dim in (50,65,93,106):
            for lam in ((.1,1.,4.) if method=='ridge' else (.002,.01,.05)):
                v = score(data,dim,lam,method,.3,0.)
                print(method,dim,lam,(100*v.mean(0)).round(2), (100*v[1::2,1].mean()).round(2),flush=True)


def difference(data,reg=.01,scale=.45,delta=.5,prec=1.,share=.0,extra=0):
    paths,test,labels=data
    dim=test.shape[-1]
    mul=np.r_[np.ones(50),np.full(dim-50,scale)]
    vs=[]
    for s,x,y in paths:
        t=1-s
        x=x*mul
        prior=np.eye(dim)[0]
        H=np.eye(dim)*reg
        w,G=solve(x[:24,s],y[:24],H,prior,'logit')
        c=slice(0,extra)
        z=x[24:,t]
        z=np.concatenate([z,delta*(z-x[24:,s])[:,:,c]],axis=2)
        H2=np.eye(z.shape[-1])*reg
        H2[:dim,:dim] += prec*(G-H)
        u,_=solve(z,y[24:],H2,np.r_[w,np.zeros(extra)],'logit')
        current=w+share*(u[:dim]-w)
        old=(test[s]*mul)@current
        new=(test[t]*mul)@u[:dim]+delta*((test[t]-test[s])*mul)[:,:,c]@u[dim:]
        score0=(test[t]*mul)@w
        a=(old[:,R]>old[:,L])==labels[s]
        b=(new[:,R]>new[:,L])==labels[t]
        base=(score0[:,R]>score0[:,L])==labels[t]
        cf=labels[0]!=labels[1]
        vs.append([a.mean(),b.mean(),b[cf].mean(),(a&b)[cf].mean(),(a&b)[~cf].mean(),b[~cf].mean(),base.mean()])
    return np.array(vs)
