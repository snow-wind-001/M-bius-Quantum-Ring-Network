"""No tuition. Align historical bilingual receipts only when supported by local observations."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mqr.studies.shoal_engine import Record, check

ARMS = ('guard', 'local', 'reuse', 'four')
SHADOW = ('matched', 'char')
LIMIT = .60


@dataclass(frozen=True)
class Sign:
    key: np.ndarray
    evidence: float


@dataclass(frozen=True)
class Source:
    """Immutable prefix of another user's purchased signs."""
    keys: np.ndarray
    signs: np.ndarray

    @classmethod
    def snapshot(cls, state: 'Account') -> 'Source':
        check(bool(state.paid), 'missing history')
        return cls(np.stack([r.key for r in state.paid]), np.array([r.evidence for r in state.paid]))


@dataclass
class Account:
    sources: list[Source]
    archive: Record = field(default_factory=Record)
    paid: list[Sign] = field(default_factory=list)
    audit: bool = False
    zero_mask: int = 0

    def read(self, text: tuple) -> float:
        """A rounded orthogonal inner product must not break an exact original tie."""
        if self.zero_mask & (1 << self.archive.tags[text]):
            return 0.
        return self.archive.read(text)


def agreements(paid: list[Sign], sources: list[Source]) -> list:
    """Each distinct mutual nearest match counts once. Returns signed overlap evidence."""
    if not paid:
        return []
    x = np.stack([item.key for item in paid])
    values = np.array([item.evidence for item in paid])
    alignment = []
    for source in sources:
        corr = x @ source.keys.T
        j = np.argmax(corr, axis=1)
        i = np.arange(len(paid))
        good = (corr[i, j] >= LIMIT) & (np.argmax(corr, axis=0)[j] == i)
        score = (values*source.signs[j])[good]
        alignment.append((source, score))
    return alignment


def transfer(key: np.ndarray, align: list, mode: str) -> tuple[float, bool, int]:
    """Propose direction and a skip permit. Independent corroboration can veto a skip."""
    if mode == 'local':
        return 0., False, 0
    offers = []
    for source, score in align:
        if len(score) == 0:
            continue
        sim = source.keys @ key
        i = int(np.argmax(sim))
        if sim[i] < LIMIT:
            continue
        sign = float(np.sign(score.sum()))
        consistent = bool(np.all(sign*score > 0.))
        if not sign:
            continue
        signal = float(sign*source.signs[i])
        offers.append((len(score), abs(score.sum()), signal, consistent))
    if not offers:
        return 0., False, 0
    best = max(offers, key=lambda item: (item[0], item[1]))
    if mode == 'reuse':
        return best[2], True, best[0]
    approved = [x for x in offers if x[0] >= 4 and x[3]]
    if not approved:
        return 0., False, best[0]
    winner = max(approved, key=lambda item: (item[0], item[1]))
    if mode == 'four':
        return winner[2], True, winner[0]
    veto = any(x[0] >= 3 and x[3] and x[2]*winner[2] <= 0. for x in offers)
    if veto or abs(winner[2]) < .70:
        return 0., False, winner[0]
    return winner[2], True, winner[0]


class Student:
    """Orthogonal per-user answers and append-only personal receipts, no general answer key."""
    def __init__(self, name: str):
        check(name in ARMS+SHADOW, 'policy')
        self.name = name
        self.mode = {'matched':'local', 'char':'guard'}.get(name, name)
        self.users: dict[int, Account] = {}
        self.pending = None
        self.fee = 0

    def account(self, user: int) -> Account:
        if user not in self.users:
            history = [] if self.mode=='local' else [
                Source.snapshot(x) for x in self.users.values() if x.paid]
            self.users[user] = Account(history)
        return self.users[user]

    def offer(self, user: int, text: tuple, key: np.ndarray, vote: float,
              match: bool | None = None) -> tuple:
        """Blind to novelty, true topic, shared polarity, fee and future role order."""
        check(self.pending is None and 0. <= vote <= 1., 'uncommitted action')
        check((self.name in SHADOW) == (type(match) is bool), 'shadow')
        state = self.account(user)
        old = text in state.archive.tags
        if old:
            bias, buy, n, forced = state.read(text), False, 0, False
        else:
            bias, permit, n = transfer(key, agreements(state.paid, state.sources), self.mode)
            forced = bool(self.mode == 'guard' and state.audit)
            buy = forced or not permit
        if match is not None:
            check(not (old and match), 'unexpected re-billing')
            buy = match
        action = int(bias*(vote-.5)>0.)
        self.pending = user, text, key, vote, action, buy, bias, old
        return action, buy, bias, n, forced

    def settle(self, ok: bool | None) -> None:
        """Consume exactly one binary paid score, or no score for skipped requests."""
        check(self.pending is not None, 'before action')
        user, text, key, vote, action, buy, bias, old = self.pending
        check((buy and type(ok) is bool) or (not buy and ok is None), 'unpaid score')
        state = self.users[user]
        if not old:
            if buy:
                answer = action ^ int(not ok)
                bias = float((2*answer-1)*(2*np.clip(vote, .02, .98)-1))
                state.paid.append(Sign(key, bias))
                self.fee += 1
            state.audit = not buy
            state.archive.write(text, bias)
            if bias == 0.:
                state.zero_mask |= 1 << state.archive.tags[text]
        self.pending = None

    def predict(self, user: int, queries: np.ndarray) -> np.ndarray:
        """Read [tasks,1024] unseen utterances. No blind label can affect future behavior."""
        check(self.pending is None and user in self.users, 'invalid assessment')
        state = self.users[user]
        if not state.paid:
            return np.zeros(len(queries))
        align = agreements(state.paid, state.sources)
        entries = np.stack([x.key for x in state.paid])
        values = np.array([x.evidence for x in state.paid])
        sim = queries @ entries.T
        choice = np.argmax(sim*np.sqrt(abs(values)), axis=1)
        signals = values[choice]
        for i in np.flatnonzero(sim[np.arange(len(queries)), choice] < LIMIT):
            value, accepted, _ = transfer(queries[i], align, self.mode)
            if accepted:
                signals[i] = value
        return signals
