"""E32. Coarse-to-fine ordinal feedback with a square-root online filter."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mqr.studies.arc_real import require


def nodes(histogram: np.ndarray) -> np.ndarray:
    """Positive [n,5] masses to root, five in high, three in low, two in bottom."""
    low = histogram[:, :3].sum(1)
    high = histogram[:, 3:].sum(1)
    return np.column_stack((high / (high + low), histogram[:, 4] / high,
                            histogram[:, 2] / low, histogram[:, 1] / histogram[:, :2].sum(1)))


def observations(stars: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """All and only the binary tree nodes on the path to each purchased rating."""
    require(stars.ndim == 1 and np.all((stars >= 1) & (stars <= 5)), "full labels")
    high = stars >= 4
    values = np.column_stack((high, stars == 5, stars == 3, stars == 2))
    used = np.column_stack((np.ones(len(stars), bool), high, ~high, stars <= 2))
    return values, used


@dataclass(frozen=True)
class Moments:
    probabilities: np.ndarray
    residual: np.ndarray
    variance: np.ndarray
    cuts: list
    films: np.ndarray


def public_moments(public: np.ndarray, size: int) -> Moments:
    """Public [user,item,rating,time] rows sorted by user. Remove own item vote for fitting."""
    require(np.all(np.diff(public[:, 0]) >= 0), "public order")
    film, y = public[:, 1], public[:, 2]
    hist = np.zeros((size, 5))
    np.add.at(hist, (film, y - 1), 1.)
    hist += 10 * hist.sum(0) / len(public)
    leave = hist[film]
    leave[np.arange(len(film)), y - 1] -= 1.
    p = nodes(leave)
    a, use = observations(y)
    cuts = [0, *(np.flatnonzero(np.diff(public[:, 0])) + 1).tolist(), len(public)]
    return Moments(nodes(hist), (a - p) * use, p * (1 - p) * use, cuts, film)


def pair_stats(x: np.ndarray, r: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distinct ordered item pairs, using factored sums. First feature is the intercept."""
    require(len(x) > 1 and x.shape[1] >= 1 and v.shape == r.shape == (len(x), 4), "moments")
    blocks = [x[:, :1]] if x.shape[1] == 1 else [x[:, :1], x[:, 1:]]
    norms = [np.square(b).sum(1, keepdims=True) for b in blocks]
    g = np.empty((4, 4, len(blocks), len(blocks)))
    b = np.empty((4, 4, len(blocks)))
    for i, block in enumerate(blocks):
        s = r.T @ block
        b[:, :, i] = s @ s.T - r.T @ (r * norms[i])
        for j in range(i + 1):
            pair = (block[:, :, None] * blocks[j][:, None, :]).reshape(len(x), -1)
            t = v.T @ pair
            prod = t @ t.T - v.T @ (v * norms[i] * norms[j])
            g[:, :, i, j] = g[:, :, j, i] = prod
    size = len(x) * (len(x) - 1)
    return g / size, b / size


def fit_blocks(moments: Moments, table: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-block [4,4] covariance from distinct films. Return PSD blocks and raw fits."""
    groups = 1 if table.shape[1] == 1 else 2
    gram = np.zeros((4, 4, groups, groups))
    rhs = np.zeros((4, 4, groups))
    for i, j in zip(moments.cuts, moments.cuts[1:]):
        if j - i > 1:
            g, b = pair_stats(table[moments.films[i:j]], moments.residual[i:j], moments.variance[i:j])
            gram += g
            rhs += b
    gram += .01 * np.eye(groups)
    raw = np.linalg.solve(gram, rhs[..., None])[..., 0].transpose(2, 0, 1)
    raw = (raw + raw.transpose(0, 2, 1)) / 2
    values, base = np.linalg.eigh(raw)
    return (base * values[:, None, :].clip(0., 4.)) @ base.transpose(0, 2, 1), raw


def covariance(blocks: np.ndarray, width: int, diagonal: bool = False) -> np.ndarray:
    """Question-major parameter coordinates, one independent copy per feature."""
    g = np.zeros((4, width, 4, width))
    for i in range(width):
        a = blocks[int(i > 0)]
        g[:, i, :, i] = np.diag(a.diagonal()) if diagonal else a
    return g.reshape(4 * width, 4 * width)


@dataclass(frozen=True)
class FilterSpec:
    x: np.ndarray
    p: np.ndarray
    prior: np.ndarray


class Student:
    """One independent online state per user. No training labels in the archived readout."""

    def __init__(self, model: FilterSpec, count: int, direct: bool = False) -> None:
        self.model = model
        self.width = model.x.shape[1]
        d = 4 * self.width
        require(model.prior.shape == (d, d), "prior dimension")
        self.direct = direct
        start = model.prior
        if not direct:
            eigen, basis = np.linalg.eigh(start)
            require(eigen.min() >= -1.e-12, "non-PSD")
            start = basis * np.sqrt(np.maximum(0., eigen))
        self.matrix = np.broadcast_to(start, (count, d, d)).copy()
        self.mean = np.zeros((count, d))
        self.phase = 0

    def read(self) -> np.ndarray:
        return np.roll(self.mean, -self.phase, axis=1).reshape(len(self.mean), 4, self.width)

    def _step(self, items: np.ndarray, branch: int, y: np.ndarray, use: np.ndarray) -> None:
        p = self.model.p[items, branch]
        sd = np.sqrt(p * (1. - p))
        z = use * (y - p) / sd
        h = np.zeros_like(self.mean).reshape(len(items), 4, self.width)
        h[:, branch] = (use * sd)[:, None] * self.model.x[items]
        h = np.roll(h.reshape(self.mean.shape), self.phase, axis=1)
        innovation = z - np.einsum("ni,ni->n", self.mean, h)
        a = self.matrix
        if self.direct:
            f = np.einsum("nij,nj->ni", a, h)
            variance = 1 + np.einsum("ni,ni->n", h, f)
            a -= (f / variance[:, None])[:, :, None] * f[:, None, :]
        else:
            # Orthogonal observation/state rotation. Avoid materializing its large square matrix.
            u = np.einsum("nij,ni->nj", a, h)
            f = np.einsum("nij,nj->ni", a, u)
            variance = 1 + np.einsum("ni,ni->n", u, u)
            a -= (f / (variance + np.sqrt(variance))[:, None])[:, :, None] * u[:, None, :]
        self.mean += (innovation / variance)[:, None] * f

    def pay(self, items: np.ndarray, answer: np.ndarray, coarse: bool) -> None:
        """Exactly one old bit or one complete rating arrives for each user."""
        require(items.shape == answer.shape == (len(self.mean),), "billing")
        if coarse:
            require(np.all((answer == 0) | (answer == 1)), "old bit")
            self._step(items, 0, answer, np.ones(len(answer), bool))
        else:
            labels, mask = observations(answer)
            for j in range(4):
                self._step(items, j, labels[:, j], mask[:, j])
        if not self.direct:
            self.matrix = np.roll(self.matrix, 1, axis=1)
            self.mean = np.roll(self.mean, 1, axis=1)
            self.phase = (self.phase + 1) % self.mean.shape[1]


def predict(model: FilterSpec, mean: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """All four probabilities [n,k,4] without knowing the test branch or star."""
    p = model.p[ids]
    shift = np.einsum("nkd,nqd->nkq", model.x[ids], mean)
    score = np.log(p) - np.log1p(-p) + shift
    return 1 / (1 + np.exp(-np.clip(score, -32., 32.)))


def distributions(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Conditional five columns (low and high independently normalized) and joint rating."""
    root, high, three, two = (a[..., j] for j in range(4))
    child = np.stack(((1 - three) * (1 - two), (1 - three) * two, three, 1 - high, high), axis=-1)
    joint = child.copy()
    joint[..., :3] *= 1 - root[..., None]
    joint[..., 3:] *= root[..., None]
    return child, joint


def metrics(node: np.ndarray, truth: np.ndarray) -> dict[str, np.ndarray]:
    """Mean over movies per path. Only the scorer selects which submitted group applies."""
    conditional, joint = distributions(node)
    high = truth >= 4
    takes = (truth - 1)[..., None]
    fine = np.take_along_axis(conditional, takes, axis=-1)[..., 0]
    hit = np.take_along_axis(joint, takes, axis=-1)[..., 0]
    sq = np.square(conditional)
    norm = np.where(high, sq[..., 3:].sum(-1), sq[..., :3].sum(-1))
    chosen = np.where(high, 4 + conditional[..., 3:].argmax(-1), 1 + conditional[..., :3].argmax(-1))
    return dict(fine=((1 + norm) / 2 - fine).mean(-1), fine_acc=(chosen == truth).mean(-1),
                joint=((1 + np.square(joint).sum(-1)) / 2 - hit).mean(-1),
                exact=(joint.argmax(-1) == truth - 1).mean(-1),
                root=np.square(node[..., 0] - high).mean(-1),
                fine_nll=-np.log(fine).mean(-1), joint_nll=-np.log(hit).mean(-1))
