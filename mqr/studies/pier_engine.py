"""E35. A weakly moving shared readout and a protected new spatial contrast."""
from __future__ import annotations

import numpy as np

from mqr.studies.arc_engine import L, R, require
from mqr.studies.harbor_engine import AVERAGE, KERNEL, features, prior
from mqr.studies.reef_engine import EDGE, CONTACT

D, K, REG = 106, 14, .01
RESTART = ('cold','full','matched')
NO_EXTRA = ('plain','off')
LIVE = ('main','plain','cold','full','legacy')
SHADOW = ('matched','off','free','muted','copy')


def inputs(b, delay, points: list) -> np.ndarray:
    """[O/N,16,106] spatial views. All inputs are public before any action."""
    x = features(b,delay)
    s = np.asarray(b.board,float)
    e = 1.-np.abs(s)
    alive = np.zeros(100)
    for i in np.flatnonzero(s):
        if alive[i]==0.:
            group,libs = b._group_and_liberties(b.board,int(i))
            alive[list(group)] = s[i]*min(3,len(libs))/3.
    smooth = KERNEL[1:4]@s
    adj = CONTACT@alive
    density = CONTACT@np.abs(s)
    edge = 1.*(EDGE==0)
    local = np.column_stack([alive,CONTACT@s,adj,density,e,edge,np.tanh(smooth.T),
                             np.tanh(2*smooth.T),np.tanh(.5*smooth.T)])
    scores = np.column_stack([x[:,[2,4,6]],np.tanh(.7*smooth.T),adj/3])
    gates = [scores*t[:,None] for t in (e,edge,np.minimum(EDGE,2)/2.,density/4.)]
    pressure = alive.copy()
    wave = []
    for j in range(10):
        pressure = alive+e*(AVERAGE@pressure)
        if j in (0,1,3,5,9):
            wave.extend([pressure,np.tanh(3*pressure)])
    extra = np.column_stack([local,*gates,*wave,KERNEL[2]@alive/4.,KERNEL[1]@alive/3.,
                             np.tanh(2.*AVERAGE@alive)])
    x = np.column_stack([x,.45*extra])
    require(x.shape==(100,D) and len(set(points))==16,'geometry')
    return np.stack((x[points],(AVERAGE@x)[points]))


def design(views: np.ndarray, task: int, d: int) -> np.ndarray:
    """Build task features for one or more cards, shape [...,2,16,106]."""
    require(task in (1,2) and d in (D,D+K,50),'task or dimension')
    x = views[...,task-1,:,:]
    if d<=D:
        return x[...,:d]
    gap = x[...,:K]-views[...,2-task,:,:K]
    return np.concatenate((x,2.*gap),axis=-1)


def gradient(w: np.ndarray, center: np.ndarray, base: np.ndarray,
             f: np.ndarray, y: np.ndarray) -> tuple:
    """Gradient and Hessian for softplus(-4 y f w)/1920 per strict pair."""
    p = 1./(1.+np.exp((4.*(f@w)*y).clip(-80.,80.)))
    g = base@(w-center)-((y*p)@f)/480.
    h = base+(f.T*(p*(1.-p)))@f/120.
    return g,h


class Pupil:
    """Damped Newton updates from paid cards, with a constrained shared subspace."""

    def __init__(self, mode: str = 'main'):
        require(mode in (*LIVE,*SHADOW) and mode!='legacy','mode')
        self.mode = mode
        self.center = prior(D)
        self.w = self.center.copy()
        self.base = REG*np.eye(D)
        self.cards = []
        self.fixed = np.empty((0,D))
        self.old = None
        self.peak = self.size()
        self.drift = 0.
        self.updates = 0
        self.residuals = []

    def size(self) -> int:
        """Count persistent dense arrays and card payloads only."""
        return (sum(a.nbytes for a in (self.center,self.base,self.w,self.fixed))
                +sum(a.nbytes+b.nbytes for a,b in self.cards)
                +(self.old.nbytes if self.old is not None else 0))

    def weights(self, recall: bool = False) -> np.ndarray:
        """Old predictions track half the shared displacement, never the new residual."""
        if not recall:
            return self.w
        require(self.old is not None,'unknown task')
        if self.mode in RESTART:
            return self.old
        return .5*(self.old+self.w[:D])

    def rows(self, views: np.ndarray, task: int, recall: bool = False) -> np.ndarray:
        x = design(views,task,len(self.weights(recall)))
        if self.mode=='muted':
            x = x.copy()
            x[...,38:50] = 0.
        return x

    def pairs(self) -> tuple:
        x = np.stack([a for a,_ in self.cards])
        r = np.stack([b for _,b in self.cards]).astype(int)
        y = np.sign(r[:,R]-r[:,L])
        keep = y!=0
        return (x[:,R]-x[:,L])[keep],y[keep].astype(float)

    def transition(self) -> None:
        require(self.old is None and len(self.cards)>0,'unexpected switch')
        self.old = self.w.copy()
        f,y = self.pairs()
        _,h = gradient(self.w,self.center,self.base,f,y)
        d = D if self.mode in NO_EXTRA else D+K
        self.fixed = np.empty((0,d))
        self.center = np.r_[self.old,np.zeros(d-D)]
        self.base = REG*np.eye(d)
        if self.mode in RESTART:
            self.center = prior(d)
        else:
            if self.mode!='copy':
                self.base[:D,:D] = h
            if self.mode!='free':
                eligible = [x[1]-x[0] for x,r in self.cards
                            if ((x[1]-x[0])@self.old)*(int(r[1])-int(r[0]))>0.]
                for v in sorted(eligible,key=lambda z:abs(z@self.old)):
                    test = np.vstack((self.fixed,np.r_[v,np.zeros(d-D)]))
                    if np.linalg.cond(test)<1.e4:
                        self.fixed = test
                    if len(self.fixed)==3:
                        break
        self.w = self.center.copy()
        self.cards.clear()
        self.peak = max(self.peak,self.size())

    def learn(self, x: np.ndarray, ranks: list) -> float:
        """Consume exactly one post-action rank vector. No extra costs for inner iterations."""
        require(x.shape==(16,len(self.w)) and len(ranks)==16 and
                all(type(r) is int and 0<=r<16 for r in ranks) and
                set(ranks)==set(range(max(ranks)+1)),'rank card')
        self.cards.append((x.copy(),np.array(ranks,np.uint8)))
        self.peak = max(self.peak,self.size())
        if max(ranks)==0:
            return 0.
        f,y = self.pairs()
        prev = self.w
        # Reinitialize at this task's center, so the inner budget is fixed for every snapshot.
        w = self.center.copy()
        c = self.fixed
        for _ in range(15):
            g,h = gradient(w,self.center,self.base,f,y)
            solve = np.linalg.solve(h,np.column_stack((g,c.T)))
            step,rays = solve[:,0],solve[:,1:]
            if len(c):
                step -= rays@np.linalg.solve(c@rays,c@step)
            w -= .45*step
        if len(c):
            self.drift = max(self.drift,float(np.max(np.abs(c@(w-self.center))))/2.)
        require(self.drift<1.e-9 and np.isfinite(w).all(),'unstable solve')
        self.residuals.append(float(np.linalg.norm(step)))
        self.updates += 1
        self.w = w
        return float(np.linalg.norm(w-prev))
