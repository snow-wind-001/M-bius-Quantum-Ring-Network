"""Unannounced switching from purchased binary receipts. No clock of task boundaries."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mqr.studies.arc_growth import Filter, Ring, digital

BUDGET = 512
LIMIT = 24
THRESHOLD = 50.


@dataclass(frozen=True)
class Policy:
    """Information, admission rule and detection process are shared across policies."""
    memory: str = 'spin'
    belief: str = 'archive'
    allocation: str = 'dynamic'

    def __post_init__(self):
        if (self.memory not in ('spin', 'shift', 'bits')
                or self.belief not in ('archive', 'last', 'uniform')
                or self.allocation not in ('dynamic', 'fixed', 'single')):
            raise ValueError('Unsupported policy')


ARMS = dict(archive=Policy(), scratch=Policy(belief='uniform'), latest=Policy(belief='last'),
            fixed=Policy(allocation='fixed'), single=Policy(allocation='single'),
            shift=Policy(memory='shift'), queue=Policy(memory='bits', allocation='fixed'))


def shift_decoder() -> np.ndarray:
    """Linear minimum-MSE reconstruction from observations [2..23] plus N(0,.25 I)."""
    cov = np.eye(24)
    for c in range(2):
        cov[c::2, c::2] -= 1/12
    cov *= 12/11
    return np.linalg.solve(cov[2:, 2:] + .25*np.eye(22), cov[2:])


def shift_read(band: int, x: np.ndarray, eps: np.ndarray, decoder: np.ndarray) -> np.ndarray:
    """[n,72] sign histories through an ordinary gated 22-lane non-invertible FIFO."""
    h = np.zeros((len(x), 22), dtype='f')
    for j in range(24*band, 24*(band+1)):
        h[:, :-1] = h[:, 1:]
        h[:, -1] = x[:, j]
    return (h + .5*eps[:, band]) @ decoder > 0.


class Memory:
    """Only materialize requested segments, before the query arrives."""

    def __init__(self, policy: Policy):
        self.policy = policy
        self.owned = {0, 1, 2} if policy.allocation == 'fixed' else {0}
        self.digital = policy.memory == 'bits'
        self.rings = {} if self.digital else {k: Ring(k) for k in self.owned}
        self.created = self.histories = self.shadow = self.held = 0
        self.peak = len(self.rings)
        if policy.memory == 'spin':
            self.filter = Filter('spin')
        if policy.memory == 'shift':
            self.decoder = shift_decoder()

    def observe(self, x: np.ndarray, eps: np.ndarray, bands: tuple) -> np.ndarray:
        """Encode exactly one game [1,72], perturbation [1,3,22], no cue."""
        if x.shape != (1, 72) or eps.shape != (1, 3, 22):
            raise ValueError('One causal game required')
        if self.digital:
            return digital(x)[0, list(bands)]
        self.held += len(self.owned)
        self.histories += len(bands)
        out = []
        for k in bands:
            if k not in self.rings:
                self.rings[k] = Ring(k)
                self.created += 1
            self.shadow += int(k not in self.owned)
            if self.policy.memory == 'shift':
                out.append(shift_read(k, x, eps, self.decoder)[0])
            else:
                out.append(self.rings[k].run(self.filter, x, eps)[0])
        self.peak = max(self.peak, len(self.rings))
        return np.stack(out)

    def close(self, route: int | None) -> None:
        """Archive the selected segment or roll back all candidate allocations."""
        if route is not None:
            self.owned.add(route // 24)
        self.rings = {k: r for k, r in self.rings.items() if k in self.owned}


class Learner:
    """An anytime test uses fresh answers only after the detection stopping time."""

    def __init__(self, policy: Policy, budget: int = BUDGET):
        if budget < 0:
            raise ValueError('Negative budget')
        self.policy = policy
        self.count = 24 if policy.allocation == 'single' else 72
        self.archive = np.zeros(self.count, dtype=np.uint16)
        self.route = 0
        self.remaining = budget
        self.pending = None
        self.errors = []
        self.skip = 0
        self.evidence = self.prior() if budget else None
        self.iteration = 0

    def prior(self) -> np.ndarray:
        """A normalized predictable prior over all hypotheses for the upcoming round."""
        flat = np.full(self.count, 1/self.count)
        mass = int(self.archive.sum())
        if self.policy.belief == 'uniform' or not mass:
            return flat
        phases = np.arange(self.count) % 24
        n = self.count // 24
        if self.policy.belief == 'last':
            return .25*flat + .75*(phases == self.route % 24)/n
        freq = self.archive / mass
        offsets = freq.reshape(n, 24).sum(axis=0)
        return .25*flat + .25*freq + .5*offsets[phases]/n

    def request(self) -> tuple[tuple, str]:
        """Declare the physical allocation and purchase intent before the next game."""
        if self.pending is not None:
            raise ValueError('Unsettled decision')
        if self.evidence is not None:
            return tuple(range(self.count//24)), 'fit'
        return (self.route//24,), 'probe' if self.remaining and self.skip == 0 else 'free'

    def offer(self, answers: np.ndarray, cue: int) -> tuple[bool, str]:
        """First see [visible bands,24] signs, then an independent segment-local index."""
        bands, mode = self.request()
        if (answers.shape != (len(bands), 24) or answers.dtype != np.bool_
                or not 0 <= cue < 24):
            raise ValueError('Bad answers or late cue')
        if mode == 'fit':
            votes = np.roll(answers, -int(cue), axis=1).reshape(-1)
            action = bool(self.evidence @ (2.*votes-1.) > 0.)
        else:
            votes = None
            action = bool(answers[0, (cue + self.route) % 24])
        self.pending = (mode, action, votes)
        return action, mode

    def settle(self, correct: bool | None) -> str:
        """Consume one purchased receipt, or None for a free action, without task IDs."""
        if self.pending is None:
            raise ValueError('Need a commitment first')
        mode, action, votes = self.pending
        if (correct is not None if mode == 'free' else type(correct) is not bool):
            raise ValueError('Receipt does not match payment')
        self.pending = None
        if mode == 'free':
            self.skip = max(0, self.skip-1)
            return 'free'
        self.remaining -= 1
        if mode == 'probe':
            self.errors = (self.errors + [not correct])[-4:]
            if sum(self.errors) >= 2:
                if self.remaining:
                    self.evidence = self.prior()
                return 'alarm'
            self.skip = 0 if any(self.errors) else 3
            return 'probe'
        self.evidence *= np.where(votes == (action == correct), 1.9, .1)
        self.iteration += 1
        winner = int(self.evidence.argmax())
        passed = bool(self.evidence[winner] >= THRESHOLD)
        if not passed and self.iteration < LIMIT and self.remaining:
            return 'fit'
        if passed:
            self.route = winner
            self.archive[winner] += 1
        self.evidence = None
        self.iteration = 0
        self.errors.clear()
        self.skip = 3
        return 'admit' if passed else 'freeze'
