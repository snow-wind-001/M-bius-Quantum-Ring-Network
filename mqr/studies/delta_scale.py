"""Evidence-gated orthogonally protected name blocks, with reconstructible readouts."""
from __future__ import annotations

from dataclasses import dataclass, field
from math import log

import numpy as np

from mqr.studies.keel_agent import Delay
from mqr.studies.shore_agent import DIM, GAIN, SIZE, direction
from mqr.studies.sound_agent import ballots


def key_vector(x: np.ndarray) -> np.ndarray:
    """FP64 normalized frozen language key [64]."""
    a = np.asarray(x,dtype=np.float64)
    if a.shape!=(DIM,) or not np.isfinite(a).all():
        raise ValueError('Invalid frozen key')
    norm = np.linalg.norm(a)
    if not np.isfinite(norm) or norm<1.e-10:
        raise ValueError('Unusable frozen key')
    return a/norm


def posterior(wins: np.ndarray) -> np.ndarray:
    """Noisy independent-address posterior on the final axis of [8] or [n,8,8]."""
    likelihood = np.exp(GAIN*(wins-wins.max(axis=-1,keepdims=True)))
    return likelihood/likelihood.sum(axis=-1,keepdims=True)


@dataclass
class Counts:
    wins: np.ndarray = field(default_factory=lambda: np.zeros((SIZE,SIZE),dtype=np.int64))
    visits: np.ndarray = field(default_factory=lambda: np.zeros(SIZE,dtype=np.int64))


@dataclass
class Block:
    """Rows of keys never change once allocated. Matrix [64,64] is optional when idle."""
    keys: np.ndarray
    names: list[str]
    matrix: np.ndarray | None


class Blocks:
    """An exact identifier selects a block, then a learned map computes its response."""
    def __init__(self, *, resident: bool = False, max_blocks: int = 8,
                 min_singular: float = 1.e-4):
        if max_blocks<1 or not 0.<min_singular<1.:
            raise ValueError('Bad capacity or conditioning limit')
        self.resident = resident
        self.max_blocks = max_blocks
        self.min_singular = min_singular
        self.locations = {}
        self.blocks = []
        self.stats = {}
        self.slot = None
        self.name = None
        self.dual = None
        self.wakes = self.sleeps = self.updates = self.revisits = 0
        self.max_error = self.max_drift = self.path = 0.

    def references(self, names: list[str]) -> np.ndarray:
        """Reconstruct all [n,64] response rows from the previously purchased counts."""
        scores = np.stack([self.stats[w].wins for w in names])
        return posterior(scores).reshape(len(names),-1)

    @staticmethod
    def _check(actual: np.ndarray, expected: np.ndarray) -> float:
        err = float(np.abs(actual-expected).max(initial=0.))
        if not err<=1.e-9:
            raise ArithmeticError('Rejected unstable response')
        return err

    def _fit(self, keys: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray,float]:
        # keys.T=QR. The minimum Frobenius interpolant solves R.T (WQ).T=targets.
        q,r = np.linalg.qr(keys.T,mode='reduced')
        w = np.linalg.solve(r.T,targets).T@q.T
        return w,self._check(keys@w.T,targets)

    def _focus(self, slot: int, name: str, dual: np.ndarray, error: float) -> None:
        if self.slot is not None and slot!=self.slot and not self.resident:
            self.blocks[self.slot].matrix = None
            self.sleeps += 1
        self.slot,self.name,self.dual = slot,name,dual
        self.max_error = max(self.max_error,error)

    def accept(self, name: str, key: np.ndarray, evidence: Counts) -> None:
        """Commit an already validated skill or reject it without changing the old blocks."""
        if not isinstance(name,str) or not name.strip() or name in self.locations:
            raise ValueError('Missing or registered name')
        x = key_vector(key)
        for i,block in enumerate(self.blocks):
            if len(block.names)>=DIM:
                continue
            keys = np.vstack((block.keys,x))
            if np.linalg.svd(keys,compute_uv=False)[-1]>=self.min_singular:
                names = block.names+[name]
                break
        else:
            if len(self.blocks)>=self.max_blocks:
                raise ValueError('Protected capacity exhausted')
            i,keys,names = len(self.blocks),x[None,:],[name]
        dual = direction(x,keys[:-1])
        current = posterior(evidence.wins).reshape(1,-1)
        if len(names)>1:
            current = np.vstack((self.references(names[:-1]),current))
        w,err = self._fit(keys,current)
        candidate = Block(keys,names,w)
        if i==len(self.blocks):
            self.blocks.append(candidate)
        else:
            self.wakes += int(self.blocks[i].matrix is None)
            self.blocks[i] = candidate
        self.locations[name] = i,len(names)-1
        self.stats[name] = evidence
        self._focus(i,name,dual,err)

    def wake(self, name: str) -> None:
        """Recover a dormant matrix from keys and local posterior statistics without labels."""
        if name not in self.locations:
            raise ValueError('Unknown skill')
        if self.name==name:
            return
        slot,j = self.locations[name]
        block = self.blocks[slot]
        dual = direction(block.keys[j],np.delete(block.keys,j,axis=0))
        expected = self.references(block.names)
        if block.matrix is None:
            w,err = self._fit(block.keys,expected)
            block.matrix = w
            self.wakes += 1
        else:
            err = self._check(block.keys@block.matrix.T,expected)
        self.revisits += 1
        self._focus(slot,name,dual,err)

    def read(self) -> np.ndarray:
        """Return active [8,8] normalized address scores via the actual learned matrix."""
        if self.name is None:
            raise ValueError('No active skill')
        block = self.blocks[self.slot]
        x = block.keys[self.locations[self.name][1]]
        scores = (block.matrix@x).reshape(SIZE,SIZE).clip(0.)
        return scores/scores.sum(1,keepdims=True)

    def update(self, row: int, support: np.ndarray) -> None:
        """One paid observation. The finite check covers every key in the active block."""
        if self.name is None or type(row) is not int or not 0<=row<SIZE:
            raise ValueError('No active request')
        if support.shape!=(SIZE,) or support.dtype!=np.bool_:
            raise ValueError('Invalid posterior increment')
        block = self.blocks[self.slot]
        counters = self.stats[self.name]
        j = self.locations[self.name][1]
        revised = counters.wins.copy()
        revised[row] += support
        y = posterior(revised).ravel()
        old = block.keys@block.matrix.T
        delta = (y-old[j])[:,None]*self.dual
        w = block.matrix+delta
        old[j] = y
        drift = self._check(block.keys@w.T,old)
        block.matrix = w
        counters.wins = revised
        self.max_drift = max(self.max_drift,drift)
        self.path += float(np.linalg.norm(delta))
        self.updates += 1

    def payload(self) -> dict[str,int]:
        """Permanent numeric arrays. Transient QR and Python object memory excluded."""
        return dict(keys=sum(b.keys.nbytes for b in self.blocks),
                    counters=sum(s.wins.nbytes+s.visits.nbytes for s in self.stats.values()),
                    readout=sum(b.matrix.nbytes for b in self.blocks if b.matrix is not None),
                    dual=0 if self.dual is None else self.dual.nbytes)


@dataclass(frozen=True)
class Decision:
    row: int
    votes: np.ndarray
    choice: int
    buy: bool
    preview: int
    probability: float


def act(p: float, visits: int) -> tuple[int,bool]:
    value = round(float(p),10)
    return int(value>.5),visits%8==0 or .04<value<.96


class Learner:
    """One candidate on a consecutive course. No deployment until the evidence gate passes."""
    def __init__(self, *, resident: bool = False, max_blocks: int = 8):
        self.bank = Blocks(resident=resident,max_blocks=max_blocks)
        self.delay = Delay(8)
        self.name = self.key = self.trial = self.pending = None
        self.log_ratio = 0.
        self.gain = self.paid = self.testing = 0

    def start(self, name: str, key: np.ndarray) -> None:
        if self.pending is not None or not isinstance(name,str) or not name.strip():
            raise ValueError('Pending request or missing name')
        if name in self.bank.locations:
            self.bank.wake(name)
            self.trial = self.key = None
        else:
            self.key = key_vector(key)
            self.trial = Counts()
        self.name = name
        self.log_ratio = 0.
        self.gain = 0

    def offer(self, row: int, far: bool, pair: tuple[int,int]) -> Decision:
        if (self.pending is not None or self.name is None or type(row) is not int or
                not 0<=row<SIZE or type(far) is not bool):
            raise ValueError('Inactive or invalid request')
        seen,bits = self.delay.features(pair)
        if seen!=65535:
            raise ValueError('Need eight past observations')
        votes = ballots(bits,SIZE)[int(far)::2]
        if self.trial is not None:
            p = float(posterior(self.trial.wins[row])@votes)
            action,buy = int(votes.sum()>4),True
        else:
            p = float(self.bank.read()[row]@votes)
            action,buy = act(p,int(self.bank.stats[self.name].visits[row]))
        self.pending = Decision(row,votes,action,buy,int(round(p,10)>.5),p)
        return self.pending

    def settle(self, correct: bool | None) -> bool:
        """Return True only for a successful first promotion."""
        d = self.pending
        if d is None or (d.buy and type(correct) is not bool) or (not d.buy and correct is not None):
            raise ValueError('Missing or unexpected payment')
        stats = self.trial if self.trial is not None else self.bank.stats[self.name]
        promote = False
        if d.buy:
            bit = d.choice^int(not correct)
            supporting = d.votes==bit
            if self.trial is not None:
                # Prequential likelihood ratios condition on the same menu and past.
                p = d.probability if bit else 1.-d.probability
                ratio = self.log_ratio+log((.06+.88*p)/(.06+.88*supporting.mean()))
                gain = self.gain+int(d.preview==bit)-int(correct)
                promote = ratio>=log(64.) and gain>=2
                if promote:
                    trial = Counts(stats.wins.copy(),stats.visits.copy())
                    trial.wins[d.row] += supporting
                    self.bank.accept(self.name,self.key,trial)
                    self.trial = self.key = None
                    stats = trial
                else:
                    stats.wins[d.row] += supporting
                self.gain,self.log_ratio = gain,ratio
                self.testing += 1
            else:
                self.bank.update(d.row,supporting)
            self.paid += 1
        stats.visits[d.row] += 1
        self.pending = None
        return promote
