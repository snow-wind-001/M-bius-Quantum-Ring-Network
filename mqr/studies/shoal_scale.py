"""E25. Evidence-gated depth, frozen old roles and forward-only shadow histories."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from hashlib import blake2b
import math

import numpy as np

from mqr.studies.lagoon_compact import Compact, quantize
from mqr.studies.shore_go import State

ARMS = ("dynamic","hold","fifo","live","late","small","cold","lookup")
SHIFTS = np.arange(0,64,2,dtype=np.uint64)
SHIFTS.setflags(write=False)
LIMIT = 48
DEPTH = (8,16,32)
COUNT = {8:8,16:16,32:528}


def fingerprint(x: np.ndarray) -> bytes:
    """Recognize an exact cue, with no teacher-side name, text ID or depth."""
    if x.shape != (3,1024):
        raise ValueError("Expected three 1024-dimensional rows")
    return blake2b(quantize(x).tobytes(),digest_size=16).digest()


def family(code: int) -> int:
    return int(code>=8) + int(code>=16)


def locations(code: int) -> tuple[int,...]:
    """Map A, B, MUX to local class indices, -1 for a role not read."""
    if code < 0:
        return (-1,-1,-1)
    if code < 8:
        return (code,-1,-1)
    if code < 16:
        return (-1,code-8,-1)
    z = code-16
    return z//64,(z//8)%8,z%8


def program(kind: int, indices: tuple[int,...]) -> int:
    a,b,c = indices
    return (a,8+b,16+64*a+8*b+c)[kind]


def answer(v: int, code: int) -> int:
    if code<0:
        return 0
    if code<16:
        return (v>>(2*code))&1
    a,b,c = locations(code)
    lag = (a,8+b)[(v>>(48+2*c))&1]
    return (v>>(2*lag))&1


def alternatives(votes: list[int], width: int) -> np.ndarray:
    """[menus, visible hypotheses] bits computed before any verdict."""
    b = (np.asarray(votes,dtype=np.uint64)[:,None] >> SHIFTS[:width]) & 1
    b = b.astype(bool)
    if width < 32:
        return b
    mux = np.where(b[:,None,None,24:],b[:,None,8:16,None],b[:,:8,None,None])
    return np.concatenate((b[:,:16],mux.reshape(len(b),512)),axis=1)


def initial(marginal: np.ndarray | None = None) -> np.ndarray:
    a,b,c = np.full((3,8),.125) if marginal is None else marginal
    return np.concatenate((a,b,(a[:,None,None]*b[None,:,None]*c[None,None,:]).ravel()))/3


@dataclass
class Evidence:
    """The base hypothesis mixture is normalized; missing predictors abstain."""
    mass: np.ndarray
    wins: np.ndarray
    paid: int = 0
    log_e: float = 0.
    width: int = 0
    margin: int = 0

    @classmethod
    def create(cls, marginal: np.ndarray | None = None) -> Evidence:
        return cls(initial(marginal),np.zeros(528,dtype=np.int8))

    def update(self, width: int, bits: np.ndarray, observed: int) -> int | None:
        """Apply exactly one purchased binary label. No counterfactual teacher calls."""
        n = COUNT[width]
        if self.paid>=LIMIT or bits.shape!=(n,) or width<self.width:
            raise ValueError("Invalid candidate bitmap, budget or shadow history")
        if self.width != width:
            self.wins.fill(0)
            self.width = width
        ok = bits==observed
        self.wins[:n] += ok
        self.mass[:n] *= .12+1.76*ok
        z = float(self.mass.sum())
        self.log_e += math.log(z)
        self.mass /= z
        self.paid += 1
        winner = int(self.mass.argmax())
        if winner>=n or self.mass[winner]<.995 or self.log_e<math.log(256.):
            return None
        smaller = (0,8,16)[family(winner)]
        self.margin = int(self.wins[winner]-self.wins[:smaller].max()) if smaller else 0
        return winner if smaller==0 or self.margin>=2 else None


@dataclass
class Trial:
    ev: Evidence
    temperatures: np.ndarray | None

    def size(self) -> int:
        return self.ev.mass.nbytes+self.ev.wins.nbytes+(
            0 if self.temperatures is None else self.temperatures.nbytes)


@dataclass(frozen=True)
class Offer:
    action: int
    ask: int | None
    guess: int | None


class Selector:
    """Public inputs are 3x1024 cues, real moves, six menus and purchased correctness."""
    def __init__(self, arm: str):
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.fixed = arm in ("live","lookup","hold")
        self.exact = arm=="lookup"
        self.channels = [] if self.exact else [Compact() for _ in range(3)]
        self.state = State(32 if self.fixed else 8,arm=="fifo")
        self.trials: dict[bytes,Trial] = {}
        self.book: dict[bytes,int] = {}
        self.owned = 32 if self.fixed else 8
        self.meter = Counter()
        self.pending = None
        self.code = None
        self.step = 16
        self.active = 8

    def prior(self, x: np.ndarray) -> tuple[np.ndarray | None,np.ndarray | None]:
        if self.exact:
            return None,None
        inputs = [c.begin(k) for c,k in zip(self.channels,x)]
        return np.stack([a for a,b in inputs]),np.stack([b for a,b in inputs])

    def read(self, tag: bytes, x: np.ndarray) -> int:
        """Old exact cues contain a family, no class indices, except the lookup arm."""
        kind = self.book[tag]
        if self.exact or kind<0:
            return kind
        indices = tuple(int(c.scores(k[None,:]).argmax()) if kind==2 or i==kind else -1
                        for i,(c,k) in enumerate(zip(self.channels,x)))
        return program(kind,indices)

    def begin(self, x: np.ndarray) -> None:
        """Set capacity prior to the first move. No restoration of past observations."""
        if self.pending is not None or self.step!=16:
            raise ValueError("Finish the current game")
        self.x = x.copy()
        self.tag = fingerprint(x)
        self.step = self.moves = 0
        self.meter["games"] += 1
        previous = self.active
        if self.tag in self.book:
            self.code = self.read(self.tag,x)
            self.active = DEPTH[family(self.code)]
            width = self.active
            self.meter["known"] += 1
            if not self.fixed and self.active>previous:
                self.meter["wake"] += 1
        else:
            self.code = None
            if self.tag not in self.trials:
                priors,temps = self.prior(x)
                self.trials[self.tag] = Trial(Evidence.create(None if self.arm=="cold" else priors),temps)
                self.meter["new"] += 1
            trial = self.trials[self.tag]
            width = 16 if self.arm=="small" else (
                8 if self.arm=="late" and trial.ev.paid==0 else 32)
            self.active = width if self.arm in ("live","lookup") else 8
        if self.fixed:
            width = 32
        if not self.fixed and self.active<previous:
            self.meter["sleep"] += 1
        if width!=self.state.width:
            self.state.resize(width)
            self.meter["resize"] += 1
        self.state.start()
        self._cost()

    def _cost(self) -> None:
        self.meter["max_open"] = max(self.meter["max_open"],len(self.trials))
        t = sum(c.size() for c in self.trials.values())
        self.meter["max_trial"] = max(self.meter["max_trial"],t)
        total = self.stored_bytes()+t+16*len(self.trials)+self.x.nbytes+self.state.width
        self.meter["max_arrays"] = max(total,self.meter["max_arrays"])

    def stored_bytes(self) -> int:
        return sum(c.size() for c in self.channels)+(18 if self.exact else 17)*len(self.book)

    def observe(self, point: int) -> None:
        if self.moves>=64:
            raise ValueError("Game exceeds move budget")
        self.moves += 1
        self.meter["writes"] += 1
        self.meter["slots"] += self.state.width
        self.meter["deployed_slots"] += self.active
        self.meter["shadow_slots"] += (
            self.state.width-self.active if self.code is None else 0)
        if self.state.filled==32:
            self.state.filled = 31
        self.state.observe(point)

    def act(self, menus: list[tuple[int,int]]) -> Offer:
        if (len(menus)!=6 or self.pending is not None or self.step>=16
                or self.moves!=32+2*self.step):
            raise ValueError("A legal choice requires a complete history")
        self.meter["actions"] += 1
        self.step += 1
        first = self.state.votes(menus[0])
        if self.code is not None:
            self.pending = ()
            return Offer(answer(first,self.code),None,None)
        trial = self.trials[self.tag]
        ev = trial.ev
        n = COUNT[self.state.width]
        m = COUNT[self.active]
        action = answer(first,int(ev.mass[:m].argmax()))
        votes = [first]+[self.state.votes(pair) for pair in menus[1:]]
        cand = alternatives(votes,self.state.width)
        p = cand @ ev.mass[:n] + .5*ev.mass[n:].sum()
        j = int(np.abs(p-.5).argmin())
        guess = int(p[j]>.5)
        self.pending = (votes[j],cand[j].copy(),guess)
        self.meter["votes"] += 6*n
        self.meter["shadow_votes"] += 6*(n-m)
        return Offer(action,j,guess)

    def _authorize(self, trial: Trial, code: int) -> bool:
        if self.exact:
            return True
        writes = []
        for i,y in enumerate(locations(code)):
            if y>=0:
                m = self.channels[i]
                proposal = m.propose(self.x[i],y)
                if proposal is None:
                    return False
                writes.append((m,proposal,trial.temperatures[i],y))
        for m,p,probs,y in writes:
            m.commit(p,probs,y)
        return True

    def _release(self, width: int) -> None:
        """Keep the already observed suffix without replay, releasing idle bank(s)."""
        if self.fixed or self.state.width==width:
            return
        if self.state.width<width:
            raise AssertionError("Cannot materialize past moves")
        if self.state.queue:
            self.state.banks = [self.state.banks[0][:width]]
        else:
            del self.state.banks[DEPTH.index(width)+1:]
        self.state.width = width
        self.meter["release"] += 1

    def receipt(self, correct: bool | None) -> None:
        if self.pending is None or self.moves!=32+2*self.step:
            raise ValueError("Receipt before both moves")
        if not self.pending:
            if correct is not None:
                raise ValueError("Unexpected verdict")
            self.pending = None
            return
        if type(correct) is not bool:
            raise ValueError("Exactly one verdict was bought")
        _,responses,guess = self.pending
        self.pending = None
        self.meter["paid"] += 1
        trial = self.trials[self.tag]
        winner = trial.ev.update(self.state.width,responses,guess^int(not correct))
        if winner is None and trial.ev.paid<LIMIT:
            return
        if winner is not None and not self._authorize(trial,winner):
            self.meter["blocked"] += 1
            winner = None
        if winner is None:
            self.meter["freeze"] += 1
            self.book[self.tag] = self.code = -1
            self.active = 8
        else:
            self.code = winner
            self.book[self.tag] = winner if self.exact else family(winner)
            self.active = DEPTH[family(winner)]
            self.meter["accepted"] += 1
            if self.active>self.owned:
                self.meter["expand"] += 1
                self.owned = self.active
            else:
                self.meter["reuse"] += 1
        self._release(self.active)
        del self.trials[self.tag]
        self._cost()

