"""E21. Paid causal tests for reusing a rule, adding a readout or widening a ring."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from itertools import combinations
from math import log

import numpy as np

from mqr.studies.shore_go import DIST, State

MODES = ('short','medium','full','grow','queue','cold','linear','stay')
TRI = tuple(combinations(range(8),3))
TERMS = np.array(TRI,dtype=np.int8).T
COUNT = 64+2*len(TRI)
CLASS = np.repeat([1,3,4,2],[16,16,32,COUNT-64]).astype(np.int8)
PRIOR = np.repeat([.2/16,.15/16,.15/32,.2/(COUNT-64)],[16,16,32,COUNT-64])
THRESHOLD = log(64.)
MIN_GAIN = 2


def width(code: int) -> int:
    """Minimum suffix length tier for an atomic read or a short triple."""
    if not 0<=code<COUNT:
        raise ValueError('Unknown readout')
    return 8 if code<16 or code>=64 else 16 if code<32 else 32


def signed(point: int, pair: tuple[int,int]) -> int:
    """One bit for the nearer menu action. Its complement denotes farther."""
    a,b = pair
    return int((DIST[point][b],b)<(DIST[point][a],a))


def features(bits: int) -> np.ndarray:
    """Compute [176] signed single-lag and parity outputs from currently visible votes."""
    votes = np.empty(COUNT,dtype=bool)
    votes[:64] = np.unpackbits(np.frombuffer(bits.to_bytes(8,'little'),dtype=np.uint8),bitorder='little')
    a,b,c = TERMS
    near = votes[:16:2]
    votes[64::2] = near[a]^near[b]^near[c]
    votes[65::2] = ~votes[64::2]
    return votes


def value(code: int, bits: int) -> int:
    if code<64:
        return (bits>>code)&1
    i,j,k = TRI[(code-64)//2]
    return ((bits>>(2*i))^(bits>>(2*j))^(bits>>(2*k))^code)&1


class Contest:
    """A single precommitted prior over all candidates. Missing sensors provide no evidence."""
    def __init__(self, saved: set[int], linear: bool):
        self.rank = CLASS.copy()
        prior = PRIOR.copy()
        if saved:
            idx = sorted(saved)
            prior[idx] += .30/len(idx)
            self.rank[idx] = 0
        self.score = np.log(prior)
        if linear:
            self.score[64:] = -np.inf
        self.gain = np.zeros(COUNT,dtype=np.int16)
        self.relative = np.zeros(COUNT,dtype=np.int16)
        self.paid = self.since = 0

    def size(self) -> int:
        return self.rank.nbytes+self.score.nbytes+self.gain.nbytes+self.relative.nbytes

    def commit(self, bits: int, visible: int) -> tuple:
        """Freeze all cheaper comparisons BEFORE learning the paid result."""
        votes = features(bits)
        active = np.ones(COUNT,dtype=bool)
        active[:64] = np.unpackbits(np.frombuffer(visible.to_bytes(8,'little'),
                                                dtype=np.uint8),bitorder='little')
        scores = np.where(active,self.score,-np.inf)
        reference = np.zeros(5,dtype=bool)
        for rank in range(1,5):
            alternatives = np.where(self.rank<rank,scores,-np.inf)
            j = int(alternatives.argmax())
            if np.isfinite(alternatives[j]):
                reference[rank] = votes[j]
        return votes,active,reference

    def update(self, stored: tuple, answer: int) -> tuple[int,bool]:
        votes,active,reference = stored
        self.paid += 1
        self.since += 1
        correct = (votes==answer).astype(np.int16)
        self.score += np.where(active,np.where(correct,log(1.88),log(.12)),0.)
        self.gain += active*(correct-int(answer==0))
        self.relative += active*(correct-(reference[self.rank]==answer))
        k = int(np.where(active,self.score,-np.inf).argmax())
        ok = self.score[k]>=THRESHOLD and min(self.gain[k],self.relative[k])>=MIN_GAIN
        return k,bool(ok)


@dataclass(frozen=True)
class Decision:
    choice: int
    buy: bool
    cold: bool


class Selective:
    """An opaque name arrives only after 32 observations. No board, task or future menu."""
    def __init__(self, mode: str):
        if mode not in MODES:
            raise ValueError('Unknown mode')
        self.mode = mode
        self.dynamic = mode not in ('short','medium','full')
        self.protected = mode!='cold'
        self.live = {'short':8,'medium':16,'full':32}.get(mode,8)
        self.state = State(self.live,mode=='queue')
        self.pins = {}
        self.values = bytearray()
        self.routes = {}
        self.trial = self.prospect = self.pending = None
        self.running = False
        self.recent = deque(maxlen=8)
        self.cost = Counter()
        self.events = []

    def _change(self, action: str, live: int, allocated: int, name: str) -> None:
        """Reallocate only at an episode boundary. Dormant routes retain necessary sensors."""
        prior = self.state.width
        if live>allocated:
            raise ArithmeticError('Missing active tier')
        pins = {}
        if self.protected:
            for code in self.routes.values():
                if code is not None and width(code)>allocated:
                    pins.setdefault(31-code//2,len(pins))
        if allocated!=prior:
            self.state.resize(allocated)
        self.events.append([self.cost['games'],self.cost['paid'],action,name,
                            self.live,prior,live,allocated,len(pins)])
        self.live,self.pins = live,pins
        self.values = bytearray(len(pins))
        self.recent.clear()

    def start(self) -> None:
        if self.running or self.pending is not None:
            raise ValueError('Finish the previous decision')
        self.state.start()
        self.running = True

    def observe(self, point: int) -> None:
        if not self.running or self.pending is not None:
            raise ValueError('Observation outside prefix')
        t = self.state.filled
        self.state.observe(point)
        if t in self.pins:
            self.values[self.pins[t]] = point+1

    def _visible(self, pair: tuple[int,int]) -> tuple[int,int]:
        bits = self.state.votes(pair)
        mask = (1<<(2*self.state.width))-1
        for j,index in self.pins.items():
            token = self.values[index]
            if not token:
                raise ArithmeticError('Protected observation not captured')
            at = 2*(31-j)
            bits |= (1 if signed(token-1,pair) else 2)<<at
            mask |= 3<<at
        return bits,mask

    def can_serve(self, code: int) -> bool:
        return width(code)<=self.state.width or 31-code//2 in self.pins

    def contest(self) -> Contest:
        old = {c for c in self.routes.values() if c is not None}
        return Contest(old,self.mode=='linear')

    def offer(self, key: str, pair: tuple[int,int]) -> Decision:
        if not self.running or self.pending is not None or not isinstance(key,str) or not key:
            raise ValueError('Missing name or unfinished payment')
        if self.prospect is not None and self.prospect!=key:
            raise ValueError('Unfinished trial')
        bits,mask = self._visible(pair)
        trial = key not in self.routes
        stored = None
        code = self.routes.get(key)
        cold = code is not None and not self.can_serve(code)
        if trial:
            if self.trial is None:
                self.trial = self.contest()
                self.prospect = key
            stored = self.trial.commit(bits,mask)
        action = 0 if code is None or cold else value(code,bits)
        d = Decision(action,trial,cold)
        self.pending = key,d,stored
        self.cost['slots'] += self.state.width+len(self.pins)
        self.cost['live'] += self.live
        self.cost['shadow'] += self.state.width-self.live
        self.cost['pins'] += len(self.pins)
        self.cost['pin_reads'] += int(code is not None and 31-code//2 in self.pins)
        self.cost['peak'] = max(self.cost['peak'],self.state.width+len(self.pins))
        self.cost['writes'] += 32*self.state.width+len(self.pins)
        self.cost['cold'] += int(cold)
        self.cost['solver'] += self.trial.size() if trial else 0
        return d

    def settle(self, correct: bool | None) -> dict | None:
        """No change is observable in the game before its action and request are settled."""
        if self.pending is None:
            raise ValueError('Nothing to settle')
        name,action,stored = self.pending
        if (action.buy and type(correct) is not bool) or (not action.buy and correct is not None):
            raise ValueError('Payment mismatch')
        self.pending,self.running = None,False
        self.cost['games'] += 1
        if not action.buy:
            old = self.routes[name]
            if old is None or not self.dynamic:
                return None
            needed = width(old)
            if needed>self.live:
                self._change('wake',needed,needed,name)
            elif self.mode!='stay':
                self.recent.append(needed)
                if len(self.recent)==self.recent.maxlen and max(self.recent)<self.live:
                    self._change('sleep',max(self.recent),max(self.recent),name)
            return None

        self.recent.clear()
        self.cost['paid'] += 1
        t = self.trial
        k,ok = t.update(stored,action.choice^int(not correct))
        if ok or t.paid==64:
            change = ('reuse','atom','parity','medium','long')[t.rank[k]] if ok else 'freeze'
            code = k if ok else None
            if ok and not self.can_serve(code):
                raise ArithmeticError('Cannot install a hidden rule')
            self.routes[name] = code
            if self.dynamic:
                need = self.live if not ok else max(self.live,width(k))
                if self.live!=need or self.state.width!=need:
                    self._change('install' if need>self.live else 'discard',need,need,name)
            self.prospect = self.trial = None
            return dict(name=name,decision=change,code=code,paid=t.paid,gain=int(t.gain[k]),
                        relative=int(t.relative[k]),log_e=float(t.score[k]))
        if (self.dynamic and self.state.width<32 and t.since>=12
                and (t.score[k]<0. or t.since>=14)):
            self._change('probe',self.live,self.state.width*2,name)
            t.since = 0
        return None

    def diagnostic(self, key: str, complete_bits: int) -> int:
        """Held-out behavior masked to the exact reads available at this instant."""
        k = self.routes.get(key)
        if k is None or not self.can_serve(k):
            return 0
        return value(k,complete_bits)
