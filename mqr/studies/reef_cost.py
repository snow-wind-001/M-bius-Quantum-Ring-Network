"""E29. Cost-aware purchases with paid calibration and a finite-horizon geometric surrogate."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from mqr.studies.buoyant_agent import Cue
from mqr.studies.dune_agent import DIST, H, IMAGE, T, single
from mqr.studies.dune_consensus import Consensus

LEVELS = (0.125, 0.5, 0.7, 0.85, 0.94)
PRICES = (0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4, 12.8)
TARGET = 2.85
EPS = 1.e-10


@lru_cache(maxsize=1)
def partition() -> tuple[np.ndarray, np.ndarray]:
    """Return [n] masks and probabilities, modulo swapping the available choices.

    The surrogate samples a reference and unordered pair uniformly on the square.
    Occupancy and dependence between successive real decisions are not modeled.
    """
    a, b = np.triu_indices(100, 1)
    total = np.zeros(256, dtype=np.int64)
    dist = np.asarray(DIST)
    for ref in range(100):
        choices = dist[IMAGE[:, ref]]
        bits = (choices[:, b] < choices[:, a]).astype(np.int64)
        votes = (1 << np.arange(8)) @ bits
        total += np.bincount(np.minimum(votes, 255 ^ votes), minlength=256)
    assert total.sum() == 100 * 4950
    nonempty = np.flatnonzero(total)
    return nonempty, total[nonempty] / total.sum()


@dataclass(frozen=True)
class Plan:
    """[remaining, 256] prior-weighted values; [256] unnormalized posterior masses."""
    value: np.ndarray
    mass: np.ndarray
    price: float
    conditional: float
    mean_errors: float
    mean_paid: float
    unresolved: float

    def pay(self, left: int, mask: int, one: int) -> bool:
        """The current action is already chosen. 'left' counts later decisions."""
        if not 0 <= left < 32 or not 0 < mask <= 255 or one & mask != one:
            raise ValueError('Invalid time or candidate mask')
        nxt = self.value[left]
        return bool(self.mass[mask]+nxt[one]+nxt[mask ^ one]+EPS < nxt[mask])


@lru_cache(maxsize=1)
def subsets() -> tuple[np.ndarray, ...]:
    """Masks [256, n] from the geometry, and membership [256, 8]."""
    pattern, probabilities = partition()
    supports = np.arange(256, dtype=np.int64)
    bits = ((supports[:, None] >> np.arange(8)) & 1)
    hi = supports[:, None] & pattern
    return supports, bits, probabilities, hi, supports[:, None] ^ hi


def solve(k: int, probability: float, price: float) -> Plan:
    """Minimize expected paid bits plus wrong actions times 'price' and terminal penalty.

    Relative weights are q for k and (1-q)/7 for every other transformation.
    The existing action policy commits to k if feasible, else the first feasible map.
    """
    if not 0 <= k < 8 or not .125 <= probability < 1 or not 0 <= price < float('inf'):
        raise ValueError('Invalid program, probability or price')
    support, bits, freq, hi, lo = subsets()
    prior = np.full(8, (1-probability)/7)
    prior[k] = probability
    mass = bits @ prior
    choice = np.where(bits[:, k], k, bits.argmax(axis=1))
    wrong = np.where((hi >> choice[:, None]) & 1, lo, hi)
    mistakes = mass[wrong] @ freq
    other_wrong = (bits.sum(1)-bits[:, k])[wrong] @ freq / 7
    terminal = mass * (bits.sum(1) > 1)
    values = np.empty((33, 256))
    values[0] = terminal*64
    conditional = np.zeros(256)
    decisions = []
    for t in range(1, 33):
        after = values[t-1]
        full = mass[:, None]+after[hi]+after[lo]
        buy = full+EPS < after[:, None]
        decisions.append(buy)
        values[t] = price*mistakes + np.where(buy, full, after[:, None]) @ freq
        conditional = other_wrong + np.where(
            buy, conditional[hi]+conditional[lo], conditional[:, None]) @ freq
    errors = np.zeros(256)
    unresolved = terminal
    for buy in decisions:
        errors = mistakes + np.where(buy, errors[hi]+errors[lo], errors[:, None]) @ freq
        unresolved = np.where(
            buy, unresolved[hi]+unresolved[lo], unresolved[:, None]) @ freq
    value = values[32, 255]
    fee = value - price*errors[255] - 64*unresolved[255]
    values.setflags(write=False)
    mass.setflags(write=False)
    return Plan(values, mass, price, float(conditional[255]), float(errors[255]),
                float(fee), float(unresolved[255]))


@lru_cache(maxsize=80)
def pricing(k: int, probability: float, flat: bool = False) -> Plan:
    """Select the first price attaining the surrogate conditional risk cap if any."""
    for c in ((0.2,) if flat else PRICES):
        plan = solve(k, probability, c)
        if plan.conditional <= TARGET:
            break
    return plan


class Budget(Consensus):
    """Plan the next purchase. Model calibration never alters actions or confirmed labels."""
    def __init__(self, name: str = 'budget'):
        if name not in ('budget', 'static', 'flat', 'budget_queue', 'budget_table'):
            raise ValueError('Unknown purchase strategy')
        self.name = name
        super().__init__(name.replace('budget','vote') if name.startswith('budget') else 'vote')
        self.wins = [0, 0, 0]
        self.trials = [0, 0, 0]
        self.kind = -1
        self.probability = self.confidence = 0.
        self.k = -1

    def begin(self, u: str, v: str, cue: Cue, fixed: int | None = None) -> None:
        """Route reliability comes solely from past treatments with a verified map."""
        super().begin(u, v, cue, fixed)
        self.kind = self.k = -1
        self.probability = self.confidence = 0.
        if len(self.path) > 1 and self.audit[-1][1]:
            votes = self.panel(u, v)
            self.kind = 0 if len(votes) < 2 else (1 if len(set(votes)) == 1 else 2)
            self.k = int(self.prior.reshape(4, 8).sum(0).argmax())
            self.confidence = (3 + self.wins[self.kind]) / (4 + self.trials[self.kind])
            self.probability = (.85 if self.name == 'static' else
                                min(LEVELS, key=lambda p: abs(p-self.confidence)))

    def offer(self, pair: tuple) -> tuple[int, bool]:
        action, buy = super().offer(pair)
        if self.kind < 0 or self.fixed is not None:
            return action, buy
        lag = single(self.mask, H)
        if lag is None:
            return action, buy
        votes = self.pending[0]
        plan = pricing(self.k, self.probability, self.name == 'flat')
        pay = plan.pay(32-self.turn, self.mask >> (8*lag), votes >> (8*lag))
        self.pending = (votes, action, pay)
        self.count['plan_steps'] += 1
        self.count['buy_change'] += int(pay != buy)
        return action, pay

    def finish(self) -> None:
        """Only newly certified relations update the route-success counters."""
        k = single(self.mask, T)
        update = self.kind >= 0 and self.paid > 0 and k is not None
        super().finish()
        if update:
            self.trials[self.kind] += 1
            self.wins[self.kind] += int(k == self.k)

    def payload(self) -> int:
        """Excludes common planning library, separately charged in the experiment."""
        return super().payload() + 6*8 + 2*8 + 2*8
