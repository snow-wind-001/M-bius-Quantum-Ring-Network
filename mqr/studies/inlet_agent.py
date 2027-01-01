"""E23 joint student. Only public names, utterances, ordered moves and receipts enter."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import json
from math import log
from pathlib import Path

import numpy as np

from mqr.studies.delta_scale import key_vector
from mqr.studies.fjord_scale import INDEX
from mqr.studies.inlet_loop import load
from mqr.studies.inlet_scale import prior
from mqr.studies.shore_agent import direction
from mqr.studies.shore_go import DIST, State

SHAPES = INDEX[::2].copy()
ARMS = ('joint', 'cold', 'flat', 'literal', 'direct', 'cut', 'blind', 'fifo', 'free', 'table', 'fifo_flat', 'free_flat', 'fifo_cold')
NAME_FILE = Path(__file__).resolve().parents[2]/'analysis/results/delta_scale_text.json'
MAX_NAMES = 56
LIMIT = 60
MASKS = np.arange(32, dtype=np.uint64)*2
# Columns are semantic orientations (identity, inverse) in first-major order.
TRUTH = np.array([[((v >> (((v >> 2) ^ (j >> 1)) if not cut else 0)) & 1) ^ (j & 1)
                   for j in range(4)] for cut in (False, True) for v in range(8)], np.uint8)
for a in (TRUTH, MASKS, SHAPES):
    a.setflags(write=False)


@lru_cache(maxsize=1)
def features() -> dict[str, np.ndarray]:
    """Qwen features of public names, independent of the assigned skills."""
    return {k:key_vector(v) for k,v in json.loads(NAME_FILE.read_text())['keys'].items()}


@lru_cache(maxsize=1)
def language() -> dict:
    return load()


def ballots(votes: int) -> np.ndarray:
    """Return one three-bit address per shape, length 1056."""
    bits = ((np.uint64(votes) >> MASKS) & 1).astype(np.uint8)
    a,b,c = bits[SHAPES.T]
    return a+2*b+4*c


def readings(votes: int, q: int) -> list[int]:
    return [(votes >> (2*int(lag))) & 1 for lag in SHAPES[q]]


def chain(text: tuple[str,str], x: list[int], w: np.ndarray, mode: str,
          *, scorer=None, rows=None, trace: dict | None = None) -> int:
    """The first language output is the only selector for the second input."""
    def score(i, bit):
        if mode=='cut' and i==0:
            return 0.
        if mode=='blind':
            return 2*bit-1
        method = 'live' if mode=='cut' else mode
        if scorer is not None:
            return scorer.score(text[i], bit, mode=method)
        return (language() if rows is None else rows)[text[i]][method][bit]
    # One quarter-turn of a signed activation written on axis 0.
    write = w[0]*score(0, x[2])
    h = (0., write)
    route = int(h[1]>0)
    action = int(w[1]*score(1, x[route])>0)
    if trace is not None:
        trace.update(first=text[0], second=text[1], x=x, w=[1 if z>0 else -1 for z in w],
                     route=route, action=action)
    return action


class Race:
    """An ephemeral 1056 x 4 posterior. Old shape incidence affects every step."""
    def __init__(self, base: np.ndarray, slopes: np.ndarray, cut: bool):
        self.cut = cut
        signs = 1/(1+np.exp(-np.clip(slopes, -6., 6.)))
        p,r = signs
        self.mass = base[:,None]*np.array([p*r,p*(1-r),(1-p)*r,(1-p)*(1-r)])
        # Collapse indistinguishable first orientations, including all atomic cases.
        self.split = 1056 if cut else 32
        self.mass[:self.split,:2] += self.mass[:self.split,2:]
        self.mass[:self.split,2:] = 0.
        self.skipped = 0
        self.n = 0
        self.evidence = 0.
        self.path = 0.
        self.best()

    def best(self) -> None:
        self.q,self.j = divmod(int(self.mass.argmax()),4)
        self.confidence = float(self.mass[self.q,self.j])

    def observe(self, votes: int, y: int) -> None:
        correct = TRUTH[ballots(votes)+8*self.cut] == y
        p = float(np.sum(self.mass, where=correct))
        z = .06+.88*p
        self.evidence += log(2*z)
        self.path += .88*p*(1-p)/z  # total variation distance
        self.mass *= (.06+.88*correct)/z
        self.n += 1
        self.best()

    def certified(self, threshold: float = .96) -> bool:
        return self.confidence>=threshold and self.evidence>=log(256.)


@dataclass
class Policy:
    text: tuple[str,str]
    q: int
    j: int
    n: int
    proof: float
    compiled: int | None = None


class Student:
    """Incremental name-conditioned policy. No teaching labels before committing an action."""
    def __init__(self, arm: str = 'joint', *, threshold: float = .96, selective: bool = False,
                 relative: bool = False, distribution=prior):
        if arm not in ARMS:
            raise ValueError(arm)
        if not .5<threshold<1:
            raise ValueError('Invalid threshold')
        self.threshold = threshold
        self.selective = selective or relative
        self.relative = relative
        self.distribution = distribution
        self.arm = arm
        self.mode = arm if arm in ('direct','blind') else 'live'
        self.state = State(32, arm.startswith('fifo'))
        self.keys = features()
        self.rows = dict(language())
        self.W = np.zeros((2,64)) if arm!='table' else None
        self.table = {}
        self.saved: dict[str,Policy] = {}
        self.learning: dict[str,Race] = {}
        self.phrases: dict[str,tuple[str,str]] = {}
        self.offset = Counter()
        self.meter = Counter()
        self.key = self.pending = self.dual = None
        self.protected = np.empty((0,64))
        self.peak_drift = self.path = self.tv = 0.
        self.pending_compaction = []
        self.certified = set()

    def _sign(self, t: str) -> float:
        return 1. if self.mode=='blind' else self.rows[t][self.mode][1]

    def _target(self, j: int) -> np.ndarray:
        vals = self.phrases[self.key]
        return np.array([(-1. if j & b else 1.)*(1. if self._sign(t)>0 else -1.)
                         for t,b in zip(vals,(2,1))])

    def _write(self, j: int) -> None:
        if self.arm=='table':
            self.table[self.key] = self._target(j)
            self.meter['write'] += 1
            return
        residual = self._target(j) - self.W@self.keys[self.key]
        change = residual[:,None]*self.dual
        self.W += change
        self.path += float(np.linalg.norm(change))
        self.meter['write'] += 1
        if self.protected.size:
            self.peak_drift = max(self.peak_drift,float(abs(change@self.protected.T).max()))

    def enter(self, name: str, text: tuple[str,str]) -> None:
        """Enter a game before the opening. A registered name binds the utterance pair."""
        if self.pending is not None or name not in self.keys or len(text)!=2:
            raise ValueError('Pending action or invalid identifier')
        if name in self.phrases and self.phrases[name]!=text:
            raise ValueError('A name denotes a fixed pair of utterances')
        if not all(t in self.rows for t in text):
            raise ValueError('Unknown utterance')
        if name not in self.phrases:
            if len(self.phrases)>=MAX_NAMES:
                raise ValueError('Name capacity reached')
            skills = {v.q for v in self.saved.values()} if self.arm not in ('cold','flat','fifo_flat','free_flat','fifo_cold') else set()
            slope = np.array([self._sign(t) if self.mode!='blind' else 0. for t in text])
            if self.arm not in ('cold','literal','fifo_cold'):
                slope += [np.clip(self.offset[t],-6,6) for t in text]
            self.learning[name] = Race(self.distribution(skills), slope, self.arm=='cut')
            self.phrases[name] = text
            self.meter['trial'] += 1
        self.key = name
        if name in self.learning:
            ready = [t for t in self.phrases if t!=name and
                     (t in self.learning or self.saved[t].compiled is None)]
            self.protected = np.array([self.keys[t] for t in ready]).reshape(-1,64)
            self.dual = (self.keys[name] if self.arm in ('free','free_flat','table') else
                         direction(self.keys[name], self.protected))
            self._write(self.learning[name].j)
            width = 32
        else:
            width = next(n for n in (8,16,32) if max(SHAPES[self.saved[name].q])<n)
            self.meter['wake'] += 1
        if self.arm.startswith('fifo'):
            width = 32
        if width!=self.state.width:
            self.meter['expand' if width>self.state.width else 'shrink'] += 1
            self.state.resize(width)
        self.state.start()

    def push(self, p: int) -> None:
        """Sliding chain. The 33rd and later stones overwrite only the oldest address."""
        if self.key is None:
            raise ValueError('No game')
        if self.state.filled==32:
            self.state.filled = 31
        self.state.observe(p)
        self.meter['writes_bytes'] += self.state.width
        self.meter['stones'] += 1

    def _run(self, key: str, x: list[int], *, scorer=None, trace=None) -> int:
        entry = self.saved.get(key)
        if entry and entry.compiled is not None:
            return (entry.compiled >> (x[0]+2*x[1]+4*x[2])) & 1
        w = self.table[key] if self.arm=='table' else self.W@self.keys[key]
        return chain(self.phrases[key],x,w,
                     'cut' if self.arm=='cut' else self.mode, scorer=scorer, trace=trace, rows=self.rows)

    def shape(self, key: str) -> int:
        return self.saved[key].q if key in self.saved else self.learning[key].q

    def predict(self, key: str, votes: int, **kwargs) -> int:
        return self._run(key,readings(votes,self.shape(key)),**kwargs)

    def act(self, pair: tuple[int,int], *, scorer=None, trace=None) -> tuple[int,bool]:
        if self.pending is not None or self.key is None:
            raise ValueError('Commit the previous action first')
        votes = self.state.votes(pair)
        action = self.predict(self.key, votes, scorer=scorer, trace=trace)
        buy = self.key in self.learning and self.learning[self.key].n<LIMIT
        if buy and self.selective:
            r = self.learning[self.key]
            if r.n>=8:
                minority = TRUTH[ballots(votes)+8*r.cut]!=action
                boundary = min(.04,.10*(1.-r.confidence)) if self.relative else .04
                buy = ((self.relative and r.skipped>=12) or
                       bool(np.sum(r.mass,where=minority)>=boundary))
                r.skipped += int(not buy)
                self.meter['skip'] += int(not buy)
        self.pending = votes,action,buy
        self.meter['actions'] += 1
        self.meter['compiled_actions'] += int(self.key in self.saved and
                                              self.saved[self.key].compiled is not None)
        return action,buy

    def receipt(self, correct: bool | None) -> None:
        if self.pending is None:
            raise ValueError('No action')
        votes,action,buy = self.pending
        if (correct is not None and (not buy or type(correct) is not bool)):
            raise ValueError('Unrequested or invalid verdict')
        self.pending = None
        if correct is None:
            return
        r = self.learning[self.key]
        r.observe(votes, action^int(not correct))
        self._write(r.j)
        self.meter['paid'] += 1
        if r.certified(self.threshold):
            self._promote(r)
        elif r.n==LIMIT:
            self.meter['freeze'] += 1

    def _promote(self, r: Race) -> None:
        key = self.key
        entry = Policy(self.phrases[key],r.q,r.j,r.n,r.evidence)
        self.meter['reuse' if r.q in self.certified else
                   ('atom' if r.q<32 else 'triple')] += 1
        self.certified.add(r.q)
        self.tv += r.path
        self.saved[key] = entry
        del self.learning[key]
        for t,bit in zip(entry.text,(2,1)):
            if bit==2 and r.q<r.split:
                continue
            self.offset[t] += -3 if r.j & bit else 3
        self.pending_compaction.append(key)
        if len(self.pending_compaction)>=8:
            for old in self.pending_compaction:
                self.compact(old)
            self.pending_compaction.clear()

    def compact(self, key: str) -> bool:
        """Remove the route register only if a separately derived byte agrees everywhere."""
        p = self.saved[key]
        if p.compiled is not None:
            return True
        expect = TRUTH[8*(self.arm=='cut'):8+8*(self.arm=='cut'),p.j]
        for i,y in enumerate(expect):
            if self._run(key,[i&1,(i>>1)&1,i>>2])!=y:
                self.meter['refuse'] += 1
                return False
        p.compiled = sum(int(y)<<i for i,y in enumerate(expect))
        self.meter['compact'] += 1
        return True
