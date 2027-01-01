"""Optional QR solve for the protected, finite two-key step. No relaxed tolerances."""
from __future__ import annotations

import numpy as np


def fit(w: np.ndarray, old: np.ndarray, rows: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Minimum Euclidean step keeping old @ w.T fixed and fitting new observations."""
    keys = np.vstack((old, rows))
    if len(keys) > keys.shape[1] or not np.isfinite(keys).all():
        raise ValueError('Insufficient independent directions')
    q, r = np.linalg.qr(keys.T, mode='reduced')
    if np.min(np.abs(np.diag(r))) < 1e-10:
        raise ValueError('Unresolved old or new directions')
    # Last two columns of Q span the orthogonalized new queries. Preserve the
    # same minimum projected Gram eigenvalue threshold as the original solver.
    k = len(rows)
    block = r[-k:, -k:]
    if np.linalg.svd(block, compute_uv=False)[-1]**2 < 1e-10:
        raise ValueError('Novel questions too close to the protected span')
    delta = np.linalg.solve(block.T, labels-rows @ w.T).T @ q[:, -k:].T
    if (not np.isfinite(delta).all()
            or np.max(np.abs(old @ delta.T), initial=0.) > 1e-8
            or not np.allclose(rows @ (w+delta).T, labels, atol=1e-8, rtol=0)):
        raise ArithmeticError('Nonfinite or drifting protected QR update')
    return delta
