"""A 16-exposure orthogonal history and a finite user-specific kernel update."""
from __future__ import annotations

import numpy as np


def checked(condition: bool, name: str) -> None:
    if not condition:
        raise ValueError("Invalid MovieLens protocol: "+name)


def write_ring(x: np.ndarray, clock: np.ndarray, feedback: np.ndarray,
               bought: np.ndarray, direct: bool = False) -> np.ndarray:
    """[users,16,d] visible features, times, paid residuals (zero if missing), mask."""
    checked(x.ndim == 3 and x.shape[1] == 16 and
            x.shape[:2] == clock.shape == feedback.shape == bought.shape and
            bought.dtype.kind == "b" and np.all(feedback[~bought] == 0)
            and np.all(np.diff(clock, axis=1) >= 0), "history")
    if direct:
        return np.concatenate((x, clock[..., None], feedback[..., None], bought[..., None]), axis=2)
    h = np.zeros((*x.shape[:2], x.shape[-1]+3), dtype=float)
    for j in range(16):
        # One tick of the orthogonal permutation. No wraparound before tick 17.
        h = np.roll(h, 1, axis=1)
        h[:, 0, :-3] += x[:, j]
        h[:, 0, -3] = clock[:, j]
        h[:, 0, -2] = feedback[:, j]
        h[:, 0, -1] = bought[:, j]
    return h[:, ::-1]


def diagonal(dim: int, params: tuple) -> np.ndarray:
    """Intercept, normalized public genres, and eight collaborative coordinates."""
    a, b, c, _, _ = params
    checked(dim > 9 and min(a, b, c) >= 0, "feature width or negative prior")
    return np.r_[a, np.full(dim-9, b), np.full(8, c)]


def covariance(x: np.ndarray, time: np.ndarray, params: tuple) -> np.ndarray:
    """Positive semidefinite covariance over the support, normalized noise variance one."""
    _, _, _, decay, seconds = params
    checked(seconds > 0 and decay >= 0, "time covariance")
    gram = (x*diagonal(x.shape[2], params)) @ x.transpose(0, 2, 1)
    if decay:
        gram += decay*np.exp(-np.abs(time[:, :, None]-time[:, None, :])/seconds)
    return gram


def novelty(x: np.ndarray, clock: np.ndarray, params: tuple) -> np.ndarray:
    """Prefix-only latent variance at the first exposure of each pair. No user ratings."""
    # In the Cholesky factor of I+K, each conditional diagonal sees only earlier rows.
    # Use an explicitly causal recurrence to avoid even computing a future kernel block.
    n, t = clock.shape
    checked(t == 16 and x.shape[:2] == (n, t), "purchase opportunity count")
    var = []
    for k in range(0, t, 2):
        gram = covariance(x[:, :k+1], clock[:, :k+1], params)
        lower = np.linalg.cholesky(gram+np.eye(k+1))
        var.append(lower[:, -1, -1]**2-1.)
    return np.stack(var, axis=1)


def buy_pairs(first: np.ndarray) -> np.ndarray:
    """A declined first request implies one purchase at the next opportunity."""
    checked(first.ndim == 2 and first.shape[1] == 8 and first.dtype.kind == "b", "pair decisions")
    return np.stack((first, ~first), axis=2).reshape(-1, 16)


def personalize(history: np.ndarray, params: tuple, reverse: bool = False) -> np.ndarray:
    """Finite kernel ridge update. Return d+1 coefficients valid at and beyond time 16."""
    purchased = history[:, :, -1] == 1
    checked(purchased.sum(axis=1).min() == purchased.sum(axis=1).max()
            and purchased.any(), "unequal or zero purchase counts")
    n, _, width = history.shape
    x = history[:, :, :-3][purchased].reshape(n, -1, width-3)
    times = history[:, :, -3][purchased].reshape(n, -1)
    y = history[:, :, -2][purchased].reshape(n, -1)
    if reverse:
        times = times[:, ::-1]
    gram = covariance(x, times, params)
    alpha = np.linalg.solve(gram+np.eye(gram.shape[1]), y[..., None])[:, :, 0]
    coef = np.sum(alpha[..., None]*x, 1)*diagonal(width-3, params)
    _, _, _, decay, seconds = params
    age = history[:, -1:, -3]-times
    recency = decay*np.sum(alpha*np.exp(-age/seconds), 1)
    return np.column_stack((coef, recency))


def online(history: np.ndarray, params: tuple) -> np.ndarray:
    """One rank-one posterior update per paid mark. No observations past the current tick."""
    n, t, width = history.shape
    weights = np.r_[diagonal(width-3, params), params[3]]
    mean = np.zeros((n, len(weights)))
    cov = np.tile(np.diag(weights), (n, 1, 1))
    for j in range(t):
        row = history[:, j]
        if j:
            dt = row[:, -3]-history[:, j-1, -3]
            checked(np.all(dt >= 0), "noncausal transition")
            rho = np.exp(-dt/params[-1])
            mean[:, -1] *= rho
            cov[:, -1, :] *= rho[:, None]
            cov[:, :, -1] *= rho[:, None]
            cov[:, -1, -1] += params[3]*(1.-rho*rho)
        direction = np.column_stack((row[:, :-3], np.ones(n)))
        v = np.einsum("nij,nj->ni", cov, direction)
        gain = v*(row[:, -1]/(1.+np.sum(v*direction, axis=1)))[:, None]
        mean += gain*(row[:, -2]-np.sum(direction*mean, axis=1))[:, None]
        cov -= gain[:, :, None]*v[:, None, :]
    return mean


def predict(coef: np.ndarray, query: np.ndarray, prior: np.ndarray,
            delay: np.ndarray, params: tuple) -> np.ndarray:
    """Each query uses only its movie features, frozen population prior, elapsed time and state."""
    checked(delay.shape == query.shape[:2] == prior.shape and np.all(delay >= 0), "query clocks")
    residual = np.einsum("nd,nqd->nq", coef[:, :-1], query)
    residual += coef[:, -1:]*np.exp(-delay/params[-1])
    return np.clip(prior+residual, 0., 1.)


def publish(w: np.ndarray, earlier: np.ndarray, key: np.ndarray, coef: np.ndarray,
            protect: bool) -> np.ndarray:
    """Minimum-norm rank-one correction enforcing the requested old-key constraints."""
    z = key.copy()
    if protect and len(earlier):
        z -= earlier.T @ np.linalg.solve(earlier @ earlier.T, earlier @ key)
    scale = key @ z
    checked(scale > 1e-10, "dependent user key")
    return w+np.outer(coef-w @ key, z/scale)


def public_check(coefs: np.ndarray, order: np.ndarray,
                 features: np.ndarray, prior: np.ndarray) -> dict:
    """Public means pre-existing movie features. Never emit scores or individual records."""
    n, width = coefs.shape
    capacity, dimension = 32, 48
    rng = np.random.default_rng(15191)
    query = np.column_stack((features, np.ones(len(features))))
    arms = ("orthogonal", "free", "table")
    report = {k: dict(changed=0, max_drift=0., abs_error=0., max_step=0.) for k in arms}
    comparisons = 0
    for offset in range(0, n, capacity):
        subset = coefs[order[offset:offset+capacity]]
        keys = np.column_stack((np.ones(len(subset)), rng.normal(size=(len(subset), dimension-1))))
        keys /= np.linalg.norm(keys, axis=1, keepdims=True)
        weights = {k: np.zeros((width, dimension)) for k in arms[:2]}
        table = np.zeros((capacity, width))
        for j, (key, coef) in enumerate(zip(keys, subset, strict=True)):
            table[j] = coef
            comparisons += j*len(query)
            ref = np.clip(prior+subset[:j] @ query.T, 0, 1)
            for arm in arms:
                if arm == "table":
                    result = table[:j]
                else:
                    w = weights[arm]
                    updated = publish(w, keys[:j], key, coef, arm == "orthogonal")
                    checked(np.allclose(updated @ key, coef, rtol=0, atol=1e-10), "new user fit")
                    weights[arm] = updated
                    step = float(np.linalg.norm(updated-w))
                    report[arm]["max_step"] = max(report[arm]["max_step"], step)
                    result = keys[:j] @ updated.T
                    if arm == "orthogonal":
                        checked(np.allclose(result, subset[:j], rtol=0, atol=1e-9), "old coefficients")
                if j:
                    pred = np.clip(prior+result @ query.T, 0, 1)
                    drift = np.abs(pred-ref)
                    info = report[arm]
                    info["changed"] += int(np.sum((pred >= .5) != (ref >= .5)))
                    info["max_drift"] = max(info["max_drift"], float(np.max(drift)))
                    info["abs_error"] += float(drift.sum())
    for info in report.values():
        info["action_rate"] = info["changed"]/comparisons
        info["mean_drift"] = info.pop("abs_error")/comparisons
    return dict(users=n, checks=comparisons, capacity=capacity, width=dimension,
                matrix_bytes=width*dimension*8, key_bytes=capacity*dimension*8,
                table_bytes=capacity*width*8, results=report)
