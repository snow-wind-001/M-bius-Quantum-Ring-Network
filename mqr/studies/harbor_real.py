"""E34. Four causal turn slots, contrastive task readouts and protected routing weights."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np


def turn_memory(sequence: np.ndarray, direct: bool = False) -> np.ndarray:
    """[dialogs,time,d] oldest first to [dialogs,4,d] newest first."""
    if sequence.ndim != 3 or sequence.shape[1] < 4:
        raise ValueError("At least four turns required")
    if direct:
        return sequence[:, -1:-5:-1].copy()
    h = np.zeros((len(sequence), 4, sequence.shape[-1]), dtype=sequence.dtype)
    for t in range(sequence.shape[1]):
        h = np.roll(h, 1, axis=1)
        h[:, 0] = sequence[:, t]
    return h


def centres(x: np.ndarray, y: np.ndarray, prior: np.ndarray | None = None) -> np.ndarray:
    """Per class and lag [2,slots,d]. Use no single-sided adaptation."""
    if x.shape[0] != len(y) or not np.all(np.isin(y, [0, 1])):
        raise ValueError("Paid labels only")
    counts = np.bincount(y, minlength=2)
    if counts.min() == 0:
        return prior.copy() if prior is not None else np.zeros((2, *x.shape[1:]))
    out = np.stack([x[y == role].sum(0) for role in (0, 1)])
    if prior is not None:
        out += 2. * prior
        counts += 2
    return out / counts[:, None, None]


def margins(x: np.ndarray, c: np.ndarray) -> np.ndarray:
    """[batch,slots,d] to per-slot signed distance from the midpoint, label zero positive."""
    delta = c[0] - c[1]
    delta /= np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1.e-12)
    return np.einsum("nld,ld->nl", x - c.mean(0), delta)


def evidence(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Average held-pair accuracy over all paid cross-class pairs. A tie gets half credit."""
    classes = [np.flatnonzero(y == k) for k in (0, 1)]
    if min(map(len, classes)) < 2:
        return np.zeros(x.shape[1])
    values = []
    for a, b in product(*classes):
        keep = np.ones(len(x), dtype=bool)
        keep[[a, b]] = False
        c = centres(x[keep], y[keep])
        z = margins(x[[a, b]], c)
        values.append(np.sign(z[0]) - np.sign(z[1]))
    return np.mean(values, axis=0)


def weights(logits: np.ndarray, arm: str) -> np.ndarray:
    """Read a learned lag mixture or an explicitly specified counterfactual."""
    if arm == "uniform":
        return np.ones_like(logits) / len(logits)
    if arm in ("user", "last", "lag2", "lag3"):
        return np.eye(len(logits))[("user", "last", "lag2", "lag3").index(arm)]
    if arm == "pair":
        return np.array([.5, .5, 0., 0.])
    p = np.exp(logits - logits.max())
    return p / p.sum()


@dataclass(frozen=True)
class Archive:
    centre: np.ndarray
    score: np.ndarray
    weights: np.ndarray

    def seal(self) -> None:
        for v in (self.centre, self.score, self.weights):
            v.flags.writeable = False

    def nbytes(self) -> int:
        return self.centre.nbytes + self.score.nbytes + self.weights.nbytes


def prepare(x: np.ndarray, y: np.ndarray, courses: list, arm: str, seed: int) -> list[Archive]:
    """Fit two source lessons. Maintain immutable readouts with the original lag mixtures."""
    rng = np.random.default_rng(seed)
    out = []
    logs = np.zeros(x.shape[1])
    for teaching, _ in courses[:2]:
        labels = y[teaching]
        if arm == "shuffle":
            labels = rng.permutation(labels)
        d = evidence(x[teaching], labels)
        logs += d
        snapshot = Archive(centres(x[teaching], labels), d, weights(logs, arm))
        snapshot.seal()
        out.append(snapshot)
    return out


@dataclass
class Trial:
    predictions: np.ndarray
    mixtures: np.ndarray
    old_before: np.ndarray
    old_after: np.ndarray
    refreshed: np.ndarray
    saved: int
    active: int


def run(x: np.ndarray, y: np.ndarray, courses: list, old: list[Archive], arm: str,
        familiar: bool, budget: int = 8) -> Trial:
    """Use only the paid prefix. Do not select classes or weights with examination labels."""
    teaching, quiz = courses[2 if familiar else 3]
    if not 0 <= budget <= len(teaching):
        raise ValueError("Budget")
    keep = old[:1] if arm == "first" else old[1:] if arm == "second" else old
    history = np.zeros(x.shape[1]) if arm in ("fresh", "centre") else sum(a.score for a in keep)
    prior = None
    if familiar and arm not in ("fresh", "query"):
        prior = np.mean([a.centre for a in keep], axis=0)

    def recall(w: np.ndarray | None = None) -> np.ndarray:
        return np.stack([margins(x[courses[i][1]], a.centre) @ (a.weights if w is None else w)
                         for i, a in enumerate(old)])

    before = recall()
    pred, mix = [], []
    for k in range(budget + 1):
        paid = teaching[:k]
        labels = y[paid]
        values = x[paid]
        c = centres(values, labels, prior)
        w = weights(history + evidence(values, labels), arm)
        pred.append((margins(x[quiz], c) @ w < 0.).astype(int))
        mix.append(w)
    committed = sum(a.nbytes() for a in old)
    return Trial(np.stack(pred), np.stack(mix), before, recall(), recall(w),
                 committed, committed + values.nbytes + labels.nbytes + c.nbytes + w.nbytes)
