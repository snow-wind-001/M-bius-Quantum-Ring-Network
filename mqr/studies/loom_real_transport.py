"""E32. Separate cross-day covariance from within-day response coupling."""
from __future__ import annotations

import numpy as np

from mqr.studies.arc_real import require
from mqr.studies.loom_real import Moments, Student, distributions


def cross_fit(x: np.ndarray, moments: Moments, pairs: list) -> np.ndarray:
    """Each person's pairs are publication-era row indices, disjoint across the two themes."""
    d = 1 if x.shape[1] == 1 else 2
    g = np.zeros((4, d, d))
    b = np.zeros((4, d))
    for examples in pairs:
        for old, new in examples:
            u = np.repeat(old, len(new))
            v = np.tile(new, len(old))
            h = np.ones((len(u), d))
            if d > 1:
                f = x[moments.films[u], 1:]
                z = x[moments.films[v], 1:]
                h[:, 1] = (f * z).sum(1)
            w = moments.variance[u, :1] * moments.variance[v]
            r = moments.residual[u, :1] * moments.residual[v]
            norm = len(examples) * len(u)
            g += np.einsum("iq,ig,ih->qgh", w, h, h) / norm
            b += r.T @ h / norm
    return np.linalg.solve(g + .01 * np.eye(d), b[..., None])[..., 0].T


def admissible(block: np.ndarray, cross: np.ndarray) -> np.ndarray:
    """Project a [4] cross column to the PSD block's range and satisfy its Schur bound."""
    val, vec = np.linalg.eigh(block)
    keep = val > 1.e-10
    if not keep.any() or block[0, 0] <= 1.e-10:
        return np.zeros_like(cross)
    u = vec[:, keep]
    z = u.T @ cross
    scale = np.sqrt(np.sum(z * z / val[keep]) / block[0, 0])
    return (u @ z) / max(1., scale)


def transport(blocks: np.ndarray, raw: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Map root posterior means into all nodes under a PSD joint working model."""
    valid = np.array([admissible(b, c) for b, c in zip(blocks, raw)])
    t = np.zeros((4 * width, width))
    for j in range(width):
        k = int(j > 0)
        if blocks[k, 0, 0] > 1.e-10:
            t[j::width, j] = valid[k] / blocks[k, 0, 0]
    return t, valid


def transfer(student: Student, mode: str, mapping: np.ndarray) -> Student:
    """Initialize an independent new episode. Preserve old mean and square root unmodified."""
    require(not student.direct, "expected a square-root student")
    n, dim = student.mean.shape
    width = student.width
    out = Student(student.model, n)
    if mode == "fresh":
        return out
    mean = student.read().reshape(n, dim)
    l = np.roll(student.matrix, -student.phase, axis=1)
    if mode == "transport":
        out.mean = mean[:, :width] @ mapping.T
        p = student.model.prior
        root = l[:, :width, :]
        loss = p[:width, :width] - root @ root.transpose(0, 2, 1)
        updated = p - mapping @ loss @ mapping.T
        val, vectors = np.linalg.eigh(updated)
        require(val.min() >= -1.e-10, "negative conditional covariance")
        out.matrix = vectors * np.sqrt(np.maximum(0., val))[:, None, :]
    elif mode == "mean":
        out.mean = mean.copy()
    elif mode == "uncertainty":
        out.matrix = l
    elif mode == "root_mean":
        out.mean[:, :width] = mean[:, :width]
    elif mode == "carry":
        out.mean = mean.copy()
        out.matrix = l
    else:
        raise ValueError("Unknown mode")
    return out


def decomposition(a: np.ndarray, baseline: np.ndarray, truth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact change in half-Brier is movement minus alignment, per replay path."""
    p, _ = distributions(a)
    b, _ = distributions(baseline)
    group = (truth >= 4)[..., None] == (np.arange(1, 6) >= 4)
    y = truth[..., None] == np.arange(1, 6)
    shift = group * (p - b)
    cost = .5 * np.square(shift).sum(-1)
    signal = ((y - b) * shift).sum(-1)
    return cost.mean(-1), signal.mean(-1)
