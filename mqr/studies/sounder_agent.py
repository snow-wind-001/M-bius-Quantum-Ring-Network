"""Causal selection of teaching priors from paid binary verdicts (E26)."""
from __future__ import annotations

import numpy as np

from mqr.studies.lagoon_agent import choice
from mqr.studies.shoal_pilot import Hints, marginals
from mqr.studies.shoal_reserve import Reserved


EXPERTS = ('off', 'soft', 'near', 'edit')
SHARE = .05
AXES = ((1, 2), (0, 2), (0, 1))


def joint(rows: list[np.ndarray]) -> np.ndarray:
    """Product distribution of three address variables in [0,8)."""
    a, b, c = rows
    return a[:, None, None] * b[None, :, None] * c[None, None, :]


def one_change(rows: list[np.ndarray], rate: float) -> np.ndarray:
    """With probability rate, redraw exactly one coordinate excluding its old value."""
    result = (1. - rate) * joint(rows)
    for i, row in enumerate(rows):
        changed = rows.copy()
        changed[i] = (1. - row) / 7.
        result += rate / 3. * joint(changed)
    return result


def nearest(hints: Hints, key: np.ndarray) -> np.ndarray:
    """Cosine kernel over previously taught sentences, plus uniform pseudo-count."""
    scale = 24. * (hints.basis.keys @ key - .50)
    votes = np.exp(scale) @ hints.targets + 1. / 8
    return .98 * votes / votes.sum() + .02 / 8


def update_credit(weights: np.ndarray, priors: np.ndarray, start: np.ndarray,
                  posterior: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-expert log predictive ratios to the active policy on its actual tape."""
    ratios = priors.reshape(len(weights), -1) @ (posterior / start).ravel()
    if not np.isfinite(ratios).all() or np.min(ratios) <= 0:
        raise ArithmeticError('Unusable receipt likelihood')
    raw = weights * ratios
    if abs(raw.sum() - 1.) > 1.e-9:
        raise ArithmeticError('The experts did not predict the purchased observations')
    return (1. - SHARE) * raw / raw.sum() + SHARE / len(weights), np.log(ratios)


class Selector(Reserved):
    """Condition prior selection on past receipts only. All writes use the E25 gate."""

    def __init__(self, strategy: str = 'learn', backend: str = 'edit'):
        if strategy not in ('learn', 'equal', 'cold', *EXPERTS):
            raise ValueError('Unknown source of predictions')
        if backend not in ('edit', 'queue', 'table'):
            raise ValueError('Unknown memory backend')
        super().__init__('cold' if strategy == 'cold' else backend)
        self.strategy = strategy
        self.hints = [] if strategy in ('off', 'cold') else [Hints() for _ in range(3)]
        self.credit = np.full((2, len(EXPERTS)), 1. / len(EXPERTS))
        self.cap = 48
        self.start = self.proposals = None
        self.record = None

    def _candidates(self, x: np.ndarray, known: list[bool]) -> np.ndarray:
        certified = [self.mass.sum(axis=ax) for ax in AXES]
        soft = certified.copy()
        near = certified.copy()
        for i, (h, row) in enumerate(zip(self.hints, x)):
            if not known[i] and len(h.targets):
                if self.strategy != 'near':
                    soft[i] = .15 * certified[i] + .85 * h.predict(row)
                if self.strategy != 'soft':
                    near[i] = nearest(h, row)
        if self.strategy in ('soft', 'near'):
            return joint(soft if self.strategy == 'soft' else near)[None]
        sharp = []
        for i, (a, b) in enumerate(zip(soft, near)):
            z = certified[i] if known[i] else np.sqrt(a * b)
            z = z**1.7
            sharp.append(.995 * z / z.sum() + .005 / 8)
        edit = one_change(sharp, .45 if all(known) else .2)
        if self.strategy == 'edit':
            return edit[None]
        return np.stack([self.mass, joint(soft), joint(near), edit])

    def begin(self, x: np.ndarray, cap: int = 48) -> None:
        """Open a lesson of at most cap receipts with three [1024] unit cues."""
        if type(cap) is not int or not 1 <= cap <= 48:
            raise ValueError('Invalid purchase limit')
        super().begin(x)
        self.cap = cap
        known = [c.find(row) is not None for c, row in zip(self.channels, x)]
        self.context = int(all(known))
        self.record = dict(context=self.context)
        if not self.hints:
            return
        self.proposals = self._candidates(x, known)
        if len(self.proposals) == 1:
            self.mass = self.proposals[0].copy()
        else:
            weights = self.credit[self.context]
            self.mass = np.einsum('i,ijkl->jkl', weights, self.proposals)
            self.record['before'] = weights.tolist()
        self.start = self.mass.copy()
        self.q = choice(self.mass)

    def _close(self) -> None:
        """Settle auxiliary evidence once, before the posterior is discarded."""
        if self.start is None:
            return
        if self.n:
            if len(self.proposals) > 1:
                w, log_ratio = update_credit(self.credit[self.context], self.proposals,
                                              self.start, self.mass)
                if self.strategy == 'learn':
                    self.credit[self.context] = w
                self.record['ratio'] = log_ratio.tolist()
            for h, row, p in zip(self.hints, self.active, marginals(self.mass, self.start)):
                h.teach(row, p)
        self.proposals = self.start = None

    def _promote(self) -> None:
        self._close()
        super()._promote()

    def finish(self) -> None:
        if self.pending is not None:
            raise ValueError('Settle the pending action first')
        if not self.settled:
            self._close()
        super().finish()
        self.q = tuple(map(int, self.infer(self.active[None])[0]))

    def receipt(self, correct: bool | None) -> None:
        super().receipt(correct)
        if not self.settled and self.n >= self.cap:
            self.finish()

    def size(self) -> int:
        """Readout, hints and live predictions. Add reserve_bytes for held requests."""
        return (super().size() + sum(h.size() for h in self.hints) + self.credit.nbytes
                + sum(a.nbytes for a in (self.start, self.proposals) if a is not None))
