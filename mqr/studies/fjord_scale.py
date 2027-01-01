"""E22. Sparse online contest over opaque, signed, cross-depth combinations."""
from __future__ import annotations

from collections import Counter
from math import log

import numpy as np

from mqr.studies.estuary_scale import Decision, signed
from mqr.studies.shore_go import State

ARMS = ('transfer', 'flat', 'shift', 'fifo32', 'plain32', 'queue', 'fifo16',
        'cold', 'fresh', 'restart', 'defer')
BANDS = (range(8), range(8, 16), range(16, 32))
COUNT = 64 + 2 * 8 * 8 * 16
STEPS = 48
ALL = np.arange(COUNT, dtype=np.int16)
# Rows [first, middle, last] of the signed alphabet. Atom votes ignore the last two.
INDEX = np.empty((COUNT, 3), dtype=np.int8)
INDEX[:64] = np.broadcast_to((ALL[:64] // 2)[:, None], (64, 3))
INDEX[64:, 0] = (ALL[64:] - 64) // 256
INDEX[64:, 1] = 8 + ((ALL[64:] - 64) // 32) % 8
INDEX[64:, 2] = 16 + ((ALL[64:] - 64) // 2) % 16
POLARITY = (ALL % 2).astype(bool)
for constant in (INDEX, POLARITY, ALL):
    constant.setflags(write=False)


def code_for(lags: tuple[int, ...], sign: int) -> int:
    """Signed atom or tuple of zero-based lags, one per depth band."""
    if sign not in (0, 1):
        raise ValueError('Expected binary polarity')
    if len(lags) == 1 and 0 <= lags[0] < 32:
        return lags[0]*2 + sign
    if len(lags) != 3 or not all(j in band for j, band in zip(lags, BANDS)):
        raise ValueError('Invalid lag tuple')
    a, b, c = lags
    return 64 + a*256 + (b-8)*32 + (c-16)*2 + sign


def lags_of(code: int) -> tuple[int, ...]:
    if not 0 <= code < COUNT:
        raise ValueError('Unknown hypothesis')
    if code < 64:
        return (code//2,)
    a, r = divmod((code-64)//2, 128)
    b, c = divmod(r, 16)
    return a, b+8, c+16


def response(code: int, votes: int) -> int:
    """Scalar deployment with one signed-nearest bit per address."""
    result = code & 1
    for j in lags_of(code):
        result ^= (votes >> (2*j)) & 1
    return result


def support(saved: set[int]) -> set[int]:
    return {j for code in saved for j in lags_of(code)}


def masses(ids: np.ndarray, saved: set[int], policy: str) -> np.ndarray:
    """Unnormalised visible subset of a single prior defined before any receipt."""
    atoms = sorted(k for k in saved if k < 64)
    atom_mass = .25 if atoms else .35
    p = np.where(ids < 64, atom_mass/64, .15/(COUNT-64))
    if atoms:
        p[np.isin(ids, atoms)] += .10/len(atoms)
    seen = support(saved)
    axes = np.zeros(32)
    for band in BANDS:
        observed = seen.intersection(band)
        if not observed or policy in ('flat', 'plain32'):
            observed = set(band)
        elif policy == 'shift':
            observed = {band.start + (j+1-band.start) % len(band) for j in observed}
        axes[sorted(observed)] = 1./len(observed)
    triples = ids >= 64
    a, b, c = INDEX[ids[triples]].T
    p[triples] += .25*axes[a]*axes[b]*axes[c]
    return p


class Race:
    """Only reachable hypotheses hold scores. Previously unseen sensors start at the prior."""
    def __init__(self) -> None:
        self.mask = self.paid = self.atoms = 0
        self.ids = np.empty(0, np.int16)
        self.score = np.empty(0)
        self.gain = np.empty(0, np.int16)
        self.relative = np.empty(0, np.int16)

    def nbytes(self) -> int:
        return sum(a.nbytes for a in (self.ids, self.score, self.gain, self.relative))

    prior = staticmethod(masses)

    def extend(self, mask: int, saved: set[int], policy: str) -> None:
        """Monotone availability within one trial preserves previous scores, without replay."""
        if self.mask & ~mask or not 0 < mask < 2**32:
            raise ValueError('Sensors cannot vanish within a trial')
        if mask == self.mask:
            return
        if mask == 2**32-1:
            ids = ALL.copy()
        else:
            available = np.unpackbits(np.frombuffer(mask.to_bytes(4, 'little'), np.uint8),
                                      bitorder='little').astype(bool)
            ids = ALL[available[INDEX].all(1)]
        target = np.searchsorted(ids, self.ids)
        score = np.log(self.prior(ids, saved, policy))
        gain = np.zeros(len(ids), np.int16)
        relative = np.zeros(len(ids), np.int16)
        score[target], gain[target], relative[target] = self.score, self.gain, self.relative
        self.mask, self.ids = mask, ids
        self.score, self.gain, self.relative = score, gain, relative
        self.atoms = int(np.searchsorted(ids, 64))

    def commit(self, bits: int) -> tuple[np.ndarray, int]:
        """Freeze candidate actions and the best single-address comparator before purchase."""
        x = np.unpackbits(np.frombuffer(bits.to_bytes(8, 'little'), np.uint8),
                          bitorder='little')[::2].astype(bool)
        # Repeating a single address three times leaves its bit unchanged.
        a, b, c = INDEX[self.ids].T
        action = x[a] ^ x[b] ^ x[c] ^ POLARITY[self.ids]
        return action, int(action[self.score[:self.atoms].argmax()])

    def update(self, commitment: tuple[np.ndarray, int], verdict: int) -> tuple[int, bool]:
        actions, atom = commitment
        hits = (actions == verdict).astype(np.int16)
        self.score += np.where(hits, log(1.88), log(.12))
        self.gain += hits-int(verdict == 0)
        self.relative += hits-int(verdict == atom)
        self.paid += 1
        i = int(self.score.argmax())
        ok = self.score[i] >= log(64.) and self.gain[i] >= 2
        if i >= self.atoms:
            ok = ok and self.relative[i] >= 2
        return i, bool(ok)


class Learner:
    """No task ID, cue decomposition or labels other than explicitly purchased receipts."""
    contest = Race

    def __init__(self, policy: str):
        if policy not in ARMS:
            raise ValueError('Unknown policy')
        self.policy = policy
        self.fixed = policy in ('fifo32', 'plain32', 'fifo16')
        self.base = (16 if policy == 'fifo16' else 32) if self.fixed else 8
        self.state = State(self.base, self.fixed or policy == 'queue')
        self.pins = {}
        self.values = bytearray()
        self.routes = {}
        self.trial = self.pending = self.prospect = self.active = None
        self.running = False
        self.cost = Counter()
        self.events = []

    def saved(self) -> set[int]:
        return {code for code in self.routes.values() if code is not None}

    def _resize(self, operation: str, width: int, key: str) -> None:
        """Reserve one byte per distinct learned address not covered by the running cascade."""
        needed = self.saved()
        if self.policy == 'cold':
            active = self.routes.get(self.active)
            needed = set() if active is None else {active}
        pins = sorted(31-j for j in support(needed) if j >= width)
        if self.fixed and pins:
            raise AssertionError('A fixed policy acquired an invisible rule')
        previous = self.state.width
        if previous != width:
            self.state.resize(width)
        self.pins = {t: i for i, t in enumerate(pins)}
        self.values = bytearray(len(pins))
        self.events.append([self.cost['games'], self.cost['paid'], operation, key,
                            previous, width, len(pins)])
        self.cost[operation] += 1

    def can_serve(self, code: int) -> bool:
        return all(j < self.state.width or 31-j in self.pins for j in lags_of(code))

    def start(self) -> None:
        if self.running or self.pending is not None:
            raise ValueError('Unsettled game')
        self.state.start()
        self.running = True

    def observe(self, point: int) -> None:
        if not self.running or self.pending is not None:
            raise ValueError('Out-of-order observation')
        t = self.state.filled
        self.state.observe(point)
        if t in self.pins:
            self.values[self.pins[t]] = point+1

    def _read(self, pair: tuple[int, int]) -> tuple[int, int]:
        votes = self.state.votes(pair)
        visible = (1 << self.state.width)-1
        for t, i in self.pins.items():
            j = 31-t
            votes |= (1 if signed(self.values[i]-1, pair) else 2) << (2*j)
            visible |= 1 << j
        return votes, visible

    def offer(self, name: str, pair: tuple[int, int]) -> Decision:
        """Only the opaque name and menu arrive after all 32 observations."""
        if not self.running or self.pending is not None or not isinstance(name, str) or not name:
            raise ValueError('Invalid query or game state')
        if self.prospect is not None and name != self.prospect:
            raise ValueError('An unfinished name cannot be switched')
        bits, mask = self._read(pair)
        code = self.routes.get(name)
        missing = code is not None and not self.can_serve(code)
        action = 0 if code is None or missing else response(code, bits)
        buy = name not in self.routes
        commitment = None
        c = self.cost
        if buy:
            if self.trial is None:
                self.prospect, self.trial = name, self.contest()
            if self.trial.mask != mask:
                self.trial.extend(mask, self.saved(), self.policy)
            commitment = self.trial.commit(bits)
            c['evaluations'] += len(self.trial.ids)
            c['solver'] += self.trial.nbytes()
            c['solver_peak'] = max(c['solver_peak'], self.trial.nbytes())
            c['votes'] += commitment[0].nbytes
        d = Decision(action, buy, missing)
        self.pending = name, d, commitment
        c['missing'] += int(missing)
        c['slots'] += self.state.width + len(self.pins)
        c['shadow'] += self.state.width-self.base
        c['pins'] += len(self.pins)
        c['peak'] = max(c['peak'], self.state.width+len(self.pins))
        c['writes'] += self.state.width*32 + len(self.pins)
        return d

    def _should_scan(self, correct: bool, i: int) -> bool:
        t = self.trial
        if self.fixed or self.state.width == 32:
            return False
        if self.policy == 'defer' and len(t.ids) > t.atoms:
            return (t.paid >= 12 and t.score[i] < 0.) or t.paid >= 22
        return not correct or t.paid >= 4

    def settle(self, correct: bool | None) -> dict | None:
        """Complete a transaction, with optional one-bit correctness receipt."""
        if self.pending is None:
            raise ValueError('Missing query')
        name, d, commitment = self.pending
        if (d.buy and type(correct) is not bool) or (not d.buy and correct is not None):
            raise ValueError('Wrong payment status')
        self.pending, self.running = None, False
        self.cost['games'] += 1
        if not d.buy:
            if name != self.active and self.routes[name] is not None:
                self.active = name
                self._resize('wake', self.base, name)
            return None
        if name != self.active and self.active is not None:
            self.cost['sleep'] += 1
            self.active = None
        self.cost['paid'] += 1
        t = self.trial
        i, ok = t.update(commitment, int(not correct))
        if ok or t.paid == STEPS:
            code = int(t.ids[i]) if ok else None
            old = self.saved()
            if not ok:
                change = 'freeze'
            elif code in old:
                change = 'reuse'
            elif set(lags_of(code)).difference(range(self.base), support(old)):
                change = 'expand'
            else:
                change = 'readout'
            self.routes[name] = code
            self.active = name if ok else None
            self._resize(change, self.base, name)
            self.prospect = self.trial = None
            return dict(name=name, code=code, decision=change, paid=t.paid,
                        log_e=float(t.score[i]), gain=int(t.gain[i]),
                        relative=int(t.relative[i]), candidates=len(t.ids))
        if self._should_scan(correct, i):
            self._resize('scan', 32, name)
        return None

    def diagnostic(self, key: str, bits: int) -> int:
        code = self.routes.get(key)
        if code is None or not self.can_serve(code):
            return 0
        return response(code, bits)

