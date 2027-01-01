"""E31 return. Estimate a prior from paid history, then correct its residual only once."""
from __future__ import annotations

import numpy as np

from mqr.studies.arc_real import (
    BLOCKS, GROUPS, Batch, Catalog, CHEAP, Store, bits, design, require, vector,
)


def archive(batch: Batch, table: Catalog, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct the first deployment from its 26 paid bits only, no quiz flags."""
    memory = Store(len(batch.task), 35)
    saved = Store(len(batch.task), 35)
    for j, k in enumerate(CHEAP):
        key = batch.task[:, j]
        memory.enter(key, table.evidence(batch.teaching[:, j, :k], key))
        saved.enter(key, vector(memory.read(), key, weights))
    return memory.read(), saved.read()


def by_task(rows: np.ndarray, task: np.ndarray) -> np.ndarray:
    """Gather [n,4,k,4] rows in verdict order, never mix individuals."""
    return rows[np.arange(len(task))[:, None], task.argsort(1)]


def mask(key: str, d: int = 4) -> np.ndarray:
    require(key in ("all", "scalar", "no_title"), "feature mask")
    idx = np.arange(d)
    if key == "scalar":
        return idx[idx % 4 == 0]
    if key == "no_title":
        return idx[idx % 4 != 3]
    return idx


def fit_prior(batch: Batch, history: np.ndarray, table: Catalog, key: str) -> np.ndarray:
    """[n,4,35] first-cycle evidence to [4,4,4] target/source/group prior weights."""
    exam = by_task(batch.exam, batch.task)
    w = np.zeros((4, 16))
    idx = mask(key, 16)
    for t in range(4):
        rows = exam[:, t]
        tasks = np.full(len(rows), t)
        i = rows[:, :, 1]
        x = design(history, table.x[i]).reshape(-1, 16)[:, idx]
        y = (bits(rows, tasks) - table.prior[i, t]).ravel()
        w[t, idx] = np.linalg.solve(x.T @ x + rows.shape[1] * np.eye(len(idx)), x.T @ y)
    return w.reshape(4, 4, 4)


def bounded_gain(raw: np.ndarray, k: int) -> np.ndarray:
    """Per-task nonnegative gain. k times the sum over feature groups is at most one."""
    require(raw.ndim == 2 and raw.shape[1] == 4 and k > 0, "gain")
    positive = np.maximum(raw, 0.)
    return positive / np.maximum(1., k * positive.sum(1, keepdims=True))


def fit_gain(batch: Batch, table: Catalog, key: str, where: slice) -> np.ndarray:
    """Per-group diagonal gain from first-cycle donor tasks, prior initialized to zero."""
    teaching = by_task(batch.teaching, batch.task)[:, :, where]
    exam = by_task(batch.exam, batch.task)
    w = np.zeros((4, 4))
    idx = mask(key)
    for t in range(4):
        rows = exam[:, t]
        tasks = np.full(len(rows), t)
        i = rows[:, :, 1]
        h = table.evidence(teaching[:, t], tasks)
        f = table.x[i]
        x = np.stack([np.einsum("nd,nkd->nk", h[:, b], f[:, :, b]) for b in BLOCKS], axis=2)
        x = x.reshape(-1, 4)[:, idx]
        y = (bits(rows, tasks) - table.prior[i, t]).ravel()
        w[t, idx] = np.linalg.solve(x.T @ x + rows.shape[1] * np.eye(len(idx)), x.T @ y)
    return bounded_gain(w, teaching.shape[2])


def correct(prior: np.ndarray, x: np.ndarray, residual: np.ndarray, gain: np.ndarray,
            static: bool = False) -> np.ndarray:
    """[n,k,35] features, [n,k] paid residuals, [n,4] gains. No holdout inputs."""
    require(np.all(gain >= 0.) and np.max(gain.sum(1)) * x.shape[1] <= 1. + 1.e-12, "unstable")
    innovation = residual if static else residual - np.einsum("nkd,nd->nk", x, prior)
    return prior + gain[:, GROUPS] * np.einsum("nkd,nk->nd", x, innovation)


def deploy(batch: Batch, table: Catalog, history: np.ndarray, w: np.ndarray,
           gain: np.ndarray, where: slice, mode: str) -> tuple[np.ndarray, np.ndarray]:
    """Buy exactly one prefix/suffix per new task. Seal each refreshed readout separately."""
    require(mode in ("correct", "fresh", "static"), "policy")
    saved = Store(len(history), 35)
    quiz = []
    for j in range(4):
        task = batch.task[:, j]
        paid = batch.teaching[:, j, where]
        items = paid[:, :, 1]
        initial = vector(history, task, w) if mode != "fresh" else np.zeros((len(history), 35))
        r = bits(paid, task) - table.prior[items, task[:, None]]
        final = correct(initial, table.x[items], r, gain[task], static=mode == "static")
        saved.enter(task, final)
        quiz.append(table.score(batch.exam[:, j, :, 1], task, final))
    return np.stack(quiz, axis=1), revisit(batch, table, saved.read())


def revisit(batch: Batch, table: Catalog, frozen: np.ndarray) -> np.ndarray:
    """Read [n,4,35] frozen snapshots at independent revisit inputs."""
    return np.stack([table.score(batch.revisit[:, j, :, 1], task, frozen[batch.index, task])
                     for j, task in enumerate(batch.order.T)], axis=1)
