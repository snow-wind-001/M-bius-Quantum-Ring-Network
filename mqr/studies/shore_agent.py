"""E19. Bayesian function composition and protected writes to a shared Qwen readout."""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from math import log

import numpy as np

from mqr.studies.keel_agent import Delay, Offer
from mqr.studies.sound_agent import ballots

SIZE = 8
DIM = 64
MODES = ('compose','local','single','free','queue','all','table','blind','shuffled')
GAIN = log(47/3)


def library(maps: list, depth: int = 2) -> tuple:
    """Use previous argmax functions, with no assumption of bijectivity or algebraic form."""
    if depth not in (0,1,2):
        raise ValueError('Unsupported depth')
    options = {}
    if depth:
        for w,x in maps:
            options.setdefault(tuple(x),(w,))
    if depth==2:
        for w,x in maps:
            for u,y in maps:
                options.setdefault(tuple(y[x]),(w,u))
    return np.array(list(options),dtype=np.uint8).reshape(-1,SIZE),list(options.values())


@dataclass
class Skill:
    """Only the eight integer counts per address and earlier map proposals persist."""
    maps: np.ndarray
    source: list
    wins: np.ndarray
    visits: np.ndarray
    receipts: np.ndarray

    @classmethod
    def begin(cls, maps: list, depth: int) -> Skill:
        guesses,source = library(maps,depth)
        return cls(guesses,source,np.zeros((SIZE,SIZE),dtype=np.int64),
                   np.zeros(SIZE,dtype=np.int64),np.zeros(SIZE,dtype=np.int64))

    def log_prior(self, count: int) -> np.ndarray:
        """Relative to the independent fallback with half of the total mass."""
        return np.full(count,-log(count))

    def posterior(self) -> tuple[np.ndarray,np.ndarray]:
        """Exact row marginals for the fixed mixture prior. Last component is fully novel."""
        z = np.exp(GAIN*(self.wins-self.wins.max(1,keepdims=True)))
        free = z/z.sum(1,keepdims=True)
        count = len(self.maps)
        if not count:
            return free,np.ones(1)
        # Relative per-row evidence against the uniform model.
        lift = .08+.92*SIZE*free[np.arange(SIZE),self.maps]
        scale = np.append(np.log(lift).sum(1)+self.log_prior(count),0.)
        weights = np.exp(scale-scale.max())
        weights /= weights.sum()
        # Sum only the sparse excess over a uniform component.
        factors = weights[:-1,None]/lift
        result = free*(weights[-1]+.08*factors.sum(0))[:,None]
        np.add.at(result,(np.arange(SIZE),self.maps),.92*SIZE*factors*free[np.arange(SIZE),self.maps])
        return result,weights


def direction(key: np.ndarray, old: np.ndarray) -> np.ndarray:
    """Minimum length vector with unit response on key and zero on all old normalized rows."""
    h = key.copy()
    if len(old):
        u,_ = np.linalg.qr(old.T,mode='reduced')
        for _ in range(2):
            h -= u@(u.T@h)
    value = float(h@key)
    if not value>1.e-9:
        raise ValueError('名称表示空间不足或名称冲突，请更换一个代号')
    return h/value


class Student:
    """Online [64,64] linear map on frozen name features. Observe only purchased verdicts."""
    def __init__(self, mode: str = 'compose'):
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.delay = Delay(SIZE,mode=='queue')
        self.names,self.book = {},{}
        self.weights = np.zeros((SIZE*SIZE,DIM))
        self.active,self.dual,self.pending = None,None,None
        self.moves = self.paid = self.writes = 0
        self.step = self.cross = self.peak = 0.
        self.changes = self.restarts = 0

    def clear_board(self) -> None:
        if self.pending is not None:
            raise ValueError('Pending decision')
        self.delay = Delay(SIZE,self.mode=='queue')

    def observe(self, position: int) -> None:
        self.delay.push(position)

    def read(self, name: str) -> np.ndarray:
        """Recover probabilities via the actual shared parameter matrix."""
        if name not in self.names:
            raise ValueError('Unknown name')
        x = (self.weights@self.names[name]).reshape(SIZE,SIZE).clip(0.)
        sums = x.sum(1,keepdims=True)
        return np.divide(x,sums,out=np.full_like(x,1/SIZE),where=sums>1.e-12)

    def archive(self) -> list:
        return [(w,np.round(self.read(w),10).argmax(1)) for w in self.names]

    def _write(self, name: str, target: np.ndarray, row: int | None) -> None:
        value = (self.weights@self.names[name]).reshape(SIZE,SIZE)
        diff = target-value
        update = diff.reshape(-1,1)*self.dual
        step = np.linalg.norm(update)
        if not np.isfinite(step):
            raise ArithmeticError('Bad readout update')
        if self.mode!='free' and self.peak*abs(diff).max()>1.e-8:
            raise ArithmeticError('Unprotected old behavior')
        proposal = self.weights+update
        if not np.isfinite(proposal).all():
            raise ArithmeticError('Nonfinite readout')
        realized = proposal@self.names[name]
        if not np.allclose(realized,target.ravel(),atol=1.e-8,rtol=0):
            raise ArithmeticError('Unstable new response')
        if self.mode!='free' and len(self.names)>1:
            # Guard against cancellation in a poorly conditioned name basis.
            old = np.stack([v for w,v in self.names.items() if w!=name])
            if not np.allclose(proposal@old.T,self.weights@old.T,atol=1.e-8,rtol=0):
                raise ArithmeticError('Unprotected old response')
        self.weights = proposal
        self.writes += 1
        self.step += float(step)
        if row is not None:
            self.cross += float(abs(diff).sum()-abs(diff[row]).sum())

    def new_skill(self, archive: list, depth: int) -> Skill:
        return Skill.begin(archive,depth)

    def activate(self, name: str, key: np.ndarray) -> None:
        """Initialize a new model from learned weights, or wake an existing one."""
        if self.pending is not None:
            raise ValueError('Pending decision')
        if not isinstance(name,str) or not name.strip():
            raise ValueError('Missing code')
        if self.active==name:
            return
        old = np.array([x for k,x in self.names.items() if k!=name]).reshape(-1,DIM)
        if name in self.names:
            x = self.names[name]
        else:
            if len(self.names)>=DIM:
                raise ValueError('当前读出空间已满，已有记录保持不变')
            x = np.asarray(key,dtype=float)
            if x.shape!=(DIM,) or not np.isfinite(x).all() or np.linalg.norm(x)<1.e-10:
                raise ValueError('Bad name representation')
            x = x/np.linalg.norm(x)
            if self.mode=='table':
                x = np.eye(DIM)[len(self.names)]
        dual = x if self.mode=='free' else direction(x,old)
        peak = max(self.peak,float(np.abs(old@dual).max(initial=0)))
        if self.mode!='free' and (peak>1.e-8 or abs(dual@x-1)>1.e-8):
            raise ValueError('名称过于相似，已有记录保持不变')
        if name not in self.names:
            archive = self.archive()
            if self.mode=='shuffled':
                archive = [(w,np.roll(y,1)) for w,y in archive]
            depth = 0 if self.mode=='local' else 1 if self.mode=='single' else 2
            # Prepare new registry entries and the routing decision off to the side.
            draft = copy(self)
            draft.active,draft.dual,draft.peak = name,dual,peak
            draft.book = {**self.book,name:draft.new_skill(archive,depth)}
            draft.names = {**self.names,name:x}
            draft._write(name,draft.book[name].posterior()[0],None)
            draft.changes += 1
            self.__dict__.update(draft.__dict__)
        else:
            self.active,self.dual,self.peak = name,dual,peak
            self.restarts += 1

    def offer(self, name: str, key: np.ndarray, index: int, far: bool, pair: tuple[int,int]) -> Offer:
        if self.pending is not None or type(index) is not int or not 0<=index<SIZE or type(far) is not bool:
            raise ValueError('Invalid or pending request')
        seen,mask = self.delay.features(pair)
        if seen!=65535:
            raise ValueError('Eight past moves required')
        self.activate(name,key)
        options = ballots(mask,SIZE)[int(far and self.mode!='blind')::2]
        p = round(float(self.read(name)[index]@options),10)
        choice = int(p>.5)
        review = int(self.book[name].visits[index])%8==0
        buy = self.mode=='all' or review or .04<p<.96
        self.pending = name,index,options,choice,buy
        return Offer(choice,buy,'audit' if review else 'split' if buy else 'reuse',len(self.book[name].maps))

    def settle(self, correct: bool | None, *, skip: bool = False) -> None:
        if self.pending is None:
            raise ValueError('No pending purchase')
        name,index,options,choice,buy = self.pending
        if skip and (not buy or correct is not None):
            raise ValueError('Not skippable')
        if (buy and not skip and type(correct) is not bool) or (not buy and correct is not None):
            raise ValueError('Wrong receipt')
        skill = self.book[name]
        if buy and not skip:
            y = choice^int(not correct)
            skill.wins[index] += options==y
            try:
                self._write(name,skill.posterior()[0],index)
            except Exception:
                skill.wins[index] -= options==y
                raise
            self.paid += 1
            skill.receipts[index] += 1
        self.pending = None
        skill.visits[index] += 1
        self.moves += 1

    def payload(self) -> dict:
        """Numeric arrays only, excluding transient tensors, strings, and Python structures."""
        return dict(weights=self.weights.nbytes,keys=sum(x.nbytes for x in self.names.values()),
                    dual=0 if self.dual is None else self.dual.nbytes,
                    maps=sum(x.maps.nbytes for x in self.book.values()),
                    statistics=sum(s.wins.nbytes+s.visits.nbytes+s.receipts.nbytes for s in self.book.values()))
