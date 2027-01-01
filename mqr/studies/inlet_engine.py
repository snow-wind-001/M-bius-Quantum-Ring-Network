"""E23. Exact inference over speaker conventions and paired query polarity.

Only public spatial probabilities and optional one-bit verdicts enter the student.
"""
from __future__ import annotations

import numpy as np

def checked(condition: bool, name: str) -> None:
    if not condition:
        raise ValueError("Invalid E23 protocol " + name)


USERS = 4
PHRASES = 6
SIGNS = (1 - 2*((np.arange(1024)[:, None] >> np.arange(10)) & 1)).astype(np.int8)
CODES = np.ones((1, 1))
for _ in range(5):
    CODES = np.kron(CODES, [[1., 1.], [1., -1.]])
CODES /= np.sqrt(32.)
MODES = ('graph', 'table', 'matched', 'full', 'speaker', 'rigid', 'no_text', 'direct', 'fixed')


def mixture(probability: float, right_near: float, slot: int) -> float:
    """Probability of selecting the second stone when slot 0 is near with given probability."""
    return .5 + (1 - 2*slot)*(2.*probability-1.)*(right_near-.5)


class Archive:
    """At most 24 (speaker, wording) posterior snapshots on orthogonal addresses."""
    def __init__(self) -> None:
        self.bank = np.zeros(32)
        self.seen = np.zeros(USERS*PHRASES, bool)

    def read(self, key: int) -> float:
        checked(self.seen[key], 'absent command')
        return float(np.clip(.5+.5*(CODES[key] @ self.bank), 0., 1.))

    def register(self, key: int, p: float) -> None:
        checked(0 <= key < len(self.seen) and not self.seen[key] and 0. <= p <= 1., 'archive')
        self.bank += CODES[key]*(2.*p-1.-CODES[key] @ self.bank)
        self.seen[key] = True


class Student:
    """Joint posterior [1024] plus one edge-local pair of likelihoods, no teacher model."""
    def __init__(self, mode: str):
        checked(mode in MODES, 'unknown mode')
        self.mode = mode
        self.graph = mode not in ('table', 'matched', 'full')
        self.q = np.full(len(SIGNS), 1./len(SIGNS))
        self.words = np.zeros(PHRASES, bool)
        self.archive = Archive()
        self.pending = None
        self.key = None

    def begin(self, user: int, phrase: int, margins: np.ndarray, trusted: bool) -> float:
        checked(self.key is None and 0 <= user < USERS and 0 <= phrase < PHRASES, 'bad transition')
        checked(margins.shape == (2,) and np.isfinite(margins).all(), 'missing text')
        self.key = user*PHRASES + phrase
        self.revisit = bool(self.archive.seen[self.key])
        self.paid = 0
        self.stopped = False
        self.seen = 0
        self.likelihood = np.ones(2)
        if self.revisit:
            self.p = self.archive.read(self.key)
            return self.p
        # Raw evidence enters once, on first encounter. Slots are independently permuted.
        delta = np.clip(margins[0]-margins[1], -1.5, 1.5)
        language = 1./(1.+np.exp(-delta))
        if self.mode == 'no_text':
            language = .5
        word = SIGNS[:, USERS+phrase]
        self.eta = 0. if trusted or self.mode == 'rigid' else .125
        if self.mode == 'speaker':
            self.plus = SIGNS[:, user] > 0
            self.eta += (1.-2.*self.eta)*(1.-language)
        else:
            if self.graph and not self.words[phrase]:
                self.q *= np.where(word > 0, language, 1.-language)
                self.q /= self.q.sum()
            self.plus = SIGNS[:, user] == word
        self.words[phrase] = True
        ordinary = self.q[self.plus].sum() if self.graph else .5
        self.prior = float(np.clip(self.eta+(1.-2.*self.eta)*ordinary, 0., 1.))
        self.p = self.prior
        return self.p

    def offer(self, right_near: np.ndarray, slot: int, same: bool | None = None) -> tuple:
        """Input [9] with one unselected action pair and eight possible clarifications."""
        checked(self.key is not None and self.pending is None and slot in (0, 1), 'offer timing')
        checked(right_near.shape == (9,) and ((0. <= right_near) & (right_near <= 1.)).all(),
                'expected nine probabilities')
        checked((self.mode == 'matched') == (type(same) is bool), 'unmatched schedule')
        main = int(mixture(self.p, right_near[0], slot) > .5)
        probe = 0 if self.mode == 'direct' else 1+int(np.argmax(abs(right_near[1:] - .5)))
        near = float(np.clip(right_near[probe], .02, .98))
        response = int(mixture(self.p, near, slot) > .5)
        buy = not self.stopped
        if self.mode == 'matched':
            buy = same
        if self.mode == 'full':
            buy = True
        if self.mode == 'fixed':
            buy = self.seen < 2
        buy = bool(buy and not self.revisit)
        self.pending = buy, response, slot, near
        self.seen += 1
        return main, buy, probe, response

    def settle(self, correct: bool | None) -> None:
        """Only a purchased probe verdict may enter this update."""
        checked(self.pending is not None, 'uncommitted feedback')
        buy, response, slot, near = self.pending
        checked((buy and type(correct) is bool) or (not buy and correct is None), 'fee mismatch')
        if buy:
            y = response ^ int(not correct)
            likelihood = near if y ^ slot else 1.-near
            self.likelihood *= [likelihood, 1.-likelihood]
            a, b = self.likelihood
            self.p = float(a*self.prior / (a*self.prior+b*(1.-self.prior)))
            self.paid += 1
            self.stopped = self.p >= .98 or self.p <= .02
        self.pending = None

    def finish(self) -> float:
        """Collapse the hidden exception once per course, then freeze that route."""
        checked(self.key is not None and self.pending is None and self.seen > 0, 'unfinished')
        step = 0.
        if not self.revisit:
            checked(self.paid > 0, 'unconfirmed route')
            if self.graph:
                a, b = self.likelihood
                direct = np.where(self.plus, a, b)
                reverse = np.where(self.plus, b, a)
                q = self.q * ((1.-self.eta)*direct + self.eta*reverse)
                q /= q.sum()
                step = float(np.linalg.norm(q-self.q))
                self.q = q
            self.archive.register(self.key, self.p)
        self.key = None
        return step
