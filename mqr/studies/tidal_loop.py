"""E30. Protect verified responses to delayed one-bit verdicts on color revisions."""
from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
import numpy as np

from mqr.studies.tidal_words import WORDS

VECTORS = np.array(((1., 0.), (.5, sqrt(.75))))
ROT = np.stack((np.eye(2), [[.5, -sqrt(.75)], [sqrt(.75), .5]], [[.5, sqrt(.75)], [-sqrt(.75), .5]]))


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(1.e-10, np.linalg.norm(x, axis=-1, keepdims=True))


def encode(u0: np.ndarray, us: np.ndarray, base: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """One state-specific row per input. Any leading dimensions are batch dimensions."""
    return np.concatenate((unit(u0-base), unit(us-u0-shift)), -1) / sqrt(2.)


def features(data: dict, kind: str) -> np.ndarray:
    """[n,2,2048]. Both signs get the same four unrelated calibration sentences."""
    n = len(WORDS)
    raw = data['neutral'].astype(float)
    x = np.broadcast_to(raw, (len(raw), 2, raw.shape[-1]))
    base = raw[n:].mean(0)
    cue = unit(x[:n]-base)
    if kind == 'outer':
        return np.concatenate((cue, cue*np.array([-1., 1.])[None, :, None]), -1)/sqrt(2.)
    if kind == 'cut':
        return np.concatenate((cue, np.zeros_like(cue)), -1)/sqrt(2.)
    if kind not in ('inject', 'explicit'):
        raise ValueError(kind)
    u = data[kind].astype(float)
    return encode(x[:n], u[:n], base, (u-x)[n:].mean(0))


def rollout(table: np.ndarray, start: int, messages: tuple[int, ...], mode: str = 'ring') -> tuple:
    """Each [2] state is decoded, injected and rotated only after this turn's response."""
    if start not in (0, 1) or mode not in ('ring', 'scalar', 'reset'):
        raise ValueError('Invalid state or intervention')
    h = VECTORS[start].copy()
    current = start
    trace = []
    for key in messages:
        previous = int((VECTORS @ h).argmax()) if mode == 'ring' else current
        if mode == 'reset':
            previous = start
        score = table[key, previous]
        current = int(score > 1.e-9)
        if mode == 'ring':
            h = ROT[current-previous] @ h
        trace.append((previous, float(score), current))
    return current, trace


@dataclass(frozen=True)
class Evidence:
    start: int
    turns: tuple[int, ...]
    end: int


def deduce(ledger: dict, item: Evidence) -> tuple | None:
    """Peel a known prefix and an invertible certified suffix. No access to latent targets."""
    s, seq, y = item.start, item.turns, item.end
    if not seq or s not in (0, 1) or y not in (0, 1):
        raise ValueError('Invalid color transcript')
    for j, key in enumerate(seq):
        if (key, s) not in ledger:
            for k in reversed(seq[j+1:]):
                a, b = ledger.get((k, 0)), ledger.get((k, 1))
                if a is None or b is None or a == b:
                    return None
                y = int(y == b)
            return (key, s), y
        s = ledger[key, s]
    if s != y:
        raise ValueError('Contradictory verdict')
    return None


def close(known: dict, paid: list[Evidence]) -> tuple[dict, list]:
    """Propagate only singleton implications. Check duplicate or conflicting observations."""
    trial = known.copy()
    while True:
        pending, n = [], len(trial)
        for record in paid:
            single = deduce(trial, record)
            if single is not None:
                key, y = single
                trial[key] = y
            else:
                pending.append(record)
        if len(trial) == n:
            # Drop fully resolved observations, keep unresolved multi-command evidence.
            remaining = []
            for e in pending:
                s = e.start
                for x in e.turns:
                    if (x, s) not in trial:
                        remaining.append(e)
                        break
                    s = trial[x, s]
            return trial, remaining
        paid = pending


def project(x: np.ndarray, w: np.ndarray, old: np.ndarray, y: np.ndarray) -> tuple:
    """Least norm protected least squares, including the rank-deficient state-blind control."""
    z = x
    if len(old):
        gram = old @ old.T
        z = x - np.linalg.lstsq(gram, old @ x.T, rcond=1.e-10)[0].T @ old
    delta = z.T @ np.linalg.lstsq(z @ z.T, y - x @ w, rcond=1.e-10)[0]
    updated = w+delta
    drift = float(np.max(np.abs(old @ delta), initial=0))
    if not np.isfinite(updated).all() or drift > 1.e-7:
        raise ArithmeticError('Invalid finite protected step')
    return updated, drift


class Revision:
    """An answer is always committed before the teacher can expose the purchased bit."""

    def __init__(self, values: np.ndarray, protect: bool = True):
        self.x = values
        self.w = np.zeros(values.shape[-1])
        self.scores = self.x @ self.w
        self.protect = protect
        self.known = {}
        self.buffer = []
        self.pending = None
        self.log = []

    def predict(self, start: int, turns: tuple, votes: tuple, mode: str = 'ring') -> tuple:
        """votes[color] in {0,1} is the public nearest option to that color's last play."""
        if self.pending is not None or not turns or tuple(sorted(votes)) != (0, 1):
            raise ValueError('Need a settled turn and a separating pair')
        end, trace = rollout(self.scores, start, turns, mode)
        self.pending = start, turns, end
        return votes[end], trace

    def result(self, verdict: bool | None) -> None:
        if self.pending is None or (verdict is not None and type(verdict) is not bool):
            raise ValueError('Unsolicited or invalid verdict')
        start, turns, end = self.pending
        self.pending = None
        if verdict is not None:
            self.buffer.append(Evidence(start, turns, end if verdict else 1-end))

    def update(self) -> None:
        if self.pending is not None:
            raise ValueError('Open question')
        full, unresolved = close(self.known, self.buffer)
        fresh = [k for k in full if k not in self.known]
        old = np.asarray([self.x[k] for k in self.known]).reshape(-1, self.w.size)
        w = self.w
        if fresh:
            x = np.stack([self.x[k] for k in fresh])
            y = np.array([2*full[k]-1 for k in fresh])
            w, _ = project(x, w, old if self.protect else old[:0], y)
        scores = self.x @ w
        self.log.append(dict(new=len(fresh), unresolved=len(unresolved),
            step=float(np.linalg.norm(w-self.w)), drift=float(np.max(np.abs(old @ (w-self.w)), initial=0)),
            seen=sum(int(scores[k]>1.e-9) == y for k, y in full.items()), total=len(full)))
        self.w, self.scores, self.known, self.buffer = w, scores, full, unresolved
