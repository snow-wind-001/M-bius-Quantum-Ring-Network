"""E42D. Retrieve all persisted posterior evidence from six-write orthogonal blocks."""
from __future__ import annotations

import numpy as np

from mqr.studies.cove_student import BASIS, Q
from mqr.studies.crossing42_student import ARMS, Student, probability, readout, require
from mqr.studies.strait41_alias import UNIFORM


def packet(code: np.ndarray) -> np.ndarray:
    """Recover six probabilities, a three-vector and its signed margin from eight scalars."""
    if code.shape != (8,) or not np.isfinite(code).all():
        raise ValueError('invalid compact row')
    row = np.empty(10)
    row[:5] = code[:5]
    row[5] = 1. - code[:5].sum()
    require(row[:6].min() >= 0., 'invalid recovered probabilities')
    row[6:9] = code[5:]
    row[9] = row[6:9] @ (row[:3]-row[3:6])
    return row


class Compact(Student):
    """Student interface with one index per name and no persistent probability table.

    Each block has shape [6,8] in float64. The direct control addresses the same
    eight-value records without rotating. inherit=False resets the opening only.
    """

    def __init__(self, policy: str = 'bank', direct: bool = False, *, inherit: bool = True):
        require(policy in ARMS, 'policy')
        self.policy = policy
        self.direct = direct
        self.inherit = inherit
        self.latest: dict[str, int] = {}
        self.aliases: list[str] = []
        self.blocks: list[np.ndarray] = []
        self.active = None
        self.peak = 0
        self.checked = self.clips = self.reversed = 0
        self.minimum = 1.

    def read(self, idx: int) -> np.ndarray:
        """Address a sealed lesson by its zero-based index. Return a fresh ten-value row."""
        return packet(super().read(idx))

    def distribution(self, alias: str) -> np.ndarray:
        """Return the three weights for a name. Only the current lesson has a live posterior."""
        if alias == self.active and self.active is not None:
            p = self.post
        elif alias in self.latest:
            p = self.read(self.latest[alias])
        else:
            return UNIFORM.copy()
        return p[:3] + p[3:6]

    def recall(self, idx: int, method: str = 'safe') -> np.ndarray:
        """Signed readout for a sealed lesson, normally retaining 75% of the anchor margin."""
        row = self.read(idx)
        method = 'fixed' if self.policy == 'solo' else method
        return readout(row, self.distribution(self.aliases[idx]), method)[0]

    def verify(self) -> None:
        """Audit the effective mixture against every available positive anchor."""
        method = 'fixed' if self.policy == 'solo' else 'safe'
        for j, key in enumerate(self.aliases):
            row = self.read(j)
            if row[9] <= 1.e-9:
                continue
            q = self.distribution(key)
            w, share = readout(row, q, method)
            ratio = float(w @ row[6:9] / row[9])
            require(ratio >= .75-1.e-7, 'old behavior')
            self.checked += 1
            self.minimum = min(self.minimum, ratio)
            self.clips += int(method == 'safe' and share < .5-1.e-9)
            self.reversed += int(readout(row, q, 'half')[0] @ row[6:9] < -1.e-10)

    def begin(self, alias: str) -> None:
        require(self.active is None and isinstance(alias, str) and alias, 'open lesson or empty name')
        prior = self.distribution(alias) if self.inherit and self.policy != 'solo' else UNIFORM
        self.active = alias
        self.count = 0
        self.cards = []
        self.post = np.r_[prior, prior]*.5
        self.memory()
        self.verify()

    def update(self, delta: np.ndarray, answer: int) -> list:
        """Use a three-way score difference and one observed choice. Persist only on seal."""
        require(self.active is not None and delta.shape == (3,) and np.isfinite(delta).all()
                and type(answer) is int and answer in (0, 1) and len(self.cards) < 8, 'bad receipt')
        z = (2*answer-1)*delta
        before = self.post
        r = before*probability(z)
        self.post = .997*r/r.sum() + .003/6
        self.cards.append(z)
        require(abs(self.post.sum()-1.) < 1.e-9 and self.post.min() > 0., 'posterior')
        self.memory()
        self.verify()
        return [float(np.linalg.norm(self.post-before)), 1., 0]

    def seal(self) -> None:
        """Append five independent probabilities and the selected signed comparison."""
        require(self.active is not None and len(self.cards) > 0, 'unpaid lesson')
        good = [z for z in self.cards if z @ self.p > 2.e-9]
        normal = min(good, key=lambda z: round(float(z @ self.p), 10)) if good else np.zeros(3)
        item = np.r_[self.post[:5], normal]
        slot = len(self.aliases) % 6
        if slot == 0:
            self.blocks.append(np.zeros((6, 8)))
        if self.direct:
            self.blocks[-1][slot] = item
        else:
            self.blocks[-1] = Q @ self.blocks[-1] + np.outer(BASIS[0], item)
        self.latest[self.active] = len(self.aliases)
        self.aliases.append(self.active)
        self.memory()
        self.active = None
        del self.cards, self.post
        self.verify()

    def memory(self) -> int:
        """Retained floating arrays in bytes, excluding Python metadata and temporaries."""
        amount = sum(v.nbytes for v in self.blocks)
        if self.active is not None:
            amount += self.post.nbytes + sum(v.nbytes for v in self.cards)
        self.peak = max(self.peak, amount)
        return amount
