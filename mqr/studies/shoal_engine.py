"""E25. Protected online learning of signed requests from bilingual semantic cues."""
from __future__ import annotations

from dataclasses import dataclass
from zlib import crc32

import numpy as np

ARMS = ('joint', 'simple', 'local', 'late')
SHADOW = ('matched', 'char')
STATES = np.array([1., 0., -1.])
CODE = np.ones((1, 1))
for _ in range(3):
    CODE = np.kron(CODE, [[1., 1.], [1., -1.]])
CODE /= np.sqrt(8.)


def check(ok: bool, why: str) -> None:
    if not ok:
        raise ValueError(why)


def encode(text: tuple[str, str], keys: dict | None) -> np.ndarray:
    """Form one 1024-vector per request. Character mode has no fitted vocabulary."""
    if keys is not None:
        k = keys[text[0]] + keys[text[1]]
    else:
        k = np.zeros(1024)
        for t in text:
            phrase = t.lower()
            for size in range(1, 5):
                for j in range(len(phrase)-size+1):
                    gram = phrase[j:j+size]
                    if gram.strip():
                        k[crc32(gram.encode()) % len(k)] += 1
    check(k.shape == (1024,) and np.linalg.norm(k) > 0., 'invalid semantic key')
    return k/np.linalg.norm(k)


@dataclass(frozen=True)
class Receipt:
    """One [1024] public key, evidence about orientation, and prior base estimate."""
    feature: np.ndarray
    evidence: float
    base: float


class Record:
    """At most eight paid or predicted local signs in an orthogonal snapshot bank."""
    def __init__(self):
        self.tags = {}
        self.bank = np.zeros(8)

    def write(self, text: tuple, value: float) -> None:
        check(text not in self.tags and len(self.tags) < 8 and abs(value) <= 1.0000000001,
              'address conflict')
        idx = len(self.tags)
        self.tags[text] = idx
        axis = CODE[idx]
        self.bank += axis*(value-axis@self.bank)

    def read(self, text: tuple) -> float:
        return float(CODE[self.tags[text]] @ self.bank)


def nearest(query: np.ndarray, entries: list) -> tuple[float, float]:
    """Best supported semantic neighbor. Low cosine leads to a neutral expectation."""
    if not entries:
        return 0., 0.
    sim = np.stack([e.feature for e in entries]) @ query
    ranked = sim*np.sqrt(np.abs([e.evidence for e in entries]))
    k = int(np.argmax(ranked))
    return float(sim[k]), float(entries[k].evidence)


class Student:
    """Frozen past users, continually changing transfer dictionary, private current posterior."""
    def __init__(self, name: str):
        check(name in ARMS + SHADOW, 'arm')
        self.name = name
        self.local = name in ('local', 'matched')
        self.bank: dict[int, Record] = {}
        self.library: list[Receipt] = []
        self.frozen: dict[int, tuple] = {}
        self.user = None
        self.active = self.pending = None
        self.paid = 0

    def enter(self, user: int) -> None:
        """-1 is optional paid training, 0..2 identify new users."""
        check(self.user is None and user not in self.bank and -1 <= user < 3, 'user order')
        check(user >= 0 or self.name not in ('local', 'late'), 'free calibration')
        self.user = user
        self.base_user = user == -1 or (self.name == 'late' and user == 0)
        self.bank[user] = Record()
        self.start = list(self.library)
        self.receipts: list[Receipt] = []
        self.paid = 0

    def polarity(self, receipts: list) -> float:
        """Integrate one common user polarity; zero models independently random signs."""
        if self.local:
            return 0.
        if self.base_user:
            return 1.
        products = [r.base*r.evidence for r in receipts]
        if self.name == 'simple':
            return float(sum(products)/(len(products)+.2))
        q = np.array([.4, .2, .4])
        for product in products:
            q *= 1.+STATES*product
        return float((q[0]-q[2])/q.sum())

    def base(self, key: np.ndarray) -> float:
        sim, signal = nearest(key, self.start)
        return float(.95*np.clip((sim-.40)/.17, 0., 1.)*signal)

    def start_request(self, text: tuple, key: np.ndarray) -> float:
        """Start a new request. Only its wording and embedding are supplied."""
        check(self.user is not None and self.active is None and self.pending is None
              and text not in self.bank[self.user].tags, 'request order')
        self.active = text
        self.feature = key
        self.anchor = self.base(key)
        self.bias = self.value = self.anchor*self.polarity(self.receipts)
        self.evidence = 0.
        self.steps = self.n = 0
        return self.bias

    def offer(self, vote: float, match: bool | None = None) -> tuple:
        """Commit actual binary action and invoice before the GTP ruling."""
        check(self.pending is None and self.active is not None and 0. <= vote <= 1.
              and self.steps < 2, 'bad commitment')
        check((self.name in SHADOW) == (type(match) is bool), 'shadow timing')
        paid = (abs(self.value) < .5 if self.steps == 0 else
                (self.n == 1 and abs(self.value) < .7))
        if match is not None:
            paid = match
        action = int(self.value*(vote-.5) > 0.)
        self.pending = bool(paid), action, float(np.clip(vote, .02, .98))
        self.steps += 1
        return action, bool(paid)

    def settle(self, ok: bool | None) -> None:
        check(self.pending is not None, 'no commitment')
        paid, action, vote = self.pending
        check((paid and type(ok) is bool) or (not paid and ok is None), 'unknown or unpaid')
        if paid:
            target = action ^ int(not ok)
            r = (2*target-1)*(2*vote-1)
            self.evidence = (self.evidence+r)/(1.+self.evidence*r)
            self.value = (self.bias+self.evidence)/(1.+self.bias*self.evidence)
            self.n += 1
            self.paid += 1
        self.pending = None

    def end_request(self) -> None:
        check(self.pending is None and self.active is not None and self.steps > 0, 'request open')
        if self.n:
            self.receipts.append(Receipt(self.feature, self.evidence, self.anchor))
        self.bank[self.user].write(self.active, self.value)
        self.active = None

    def predict(self, query: np.ndarray) -> float:
        """Unseen wording. No label, topic number or future key is required."""
        check(self.user is not None and self.pending is None, 'unsettled prediction')
        evidence = self.receipts.copy()
        if self.active is not None and self.n:
            evidence.append(Receipt(self.feature, self.evidence, self.anchor))
        relation = self.polarity(evidence)
        # Compare current and cross-user candidates, never use skipped guesses as labels.
        past = [] if self.local else [Receipt(r.feature, relation*r.evidence, 0.)
                                      for r in self.start]
        _, signal = nearest(query, evidence+past)
        return signal

    def leave(self) -> None:
        """A paid anchor may enter the next user's dictionary only with independent alignment."""
        check(self.active is None and self.user is not None, 'cannot leave')
        # Store the readout at the user boundary. Keys and immutable previous records
        # are shared by reference. The transfer dictionary may only grow by appending.
        self.frozen[self.user] = (len(self.start), self.polarity(self.receipts),
                                  tuple(self.receipts))
        if not self.local:
            for i, item in enumerate(self.receipts):
                alignment = self.polarity(self.receipts[:i]+self.receipts[i+1:])
                if abs(alignment) >= .55:
                    self.library.append(Receipt(item.feature, alignment*item.evidence, 0.))
        self.user = None

    def frozen_query(self, user: int, query: np.ndarray) -> float:
        """Re-evaluate a novel phrasing against the original prefix and local evidence."""
        end, relation, evidence = self.frozen[user]
        past = [] if self.local else [Receipt(r.feature, relation*r.evidence, 0.)
                                      for r in self.library[:end]]
        return nearest(query, list(evidence)+past)[1]

    def revisit(self, user: int, text: tuple, vote: float) -> tuple:
        check(self.user is None and self.pending is None, 'unexpected revisit')
        return int(self.bank[user].read(text)*(vote-.5) > 0.), False
