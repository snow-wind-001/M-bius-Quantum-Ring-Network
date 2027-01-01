"""E31. A four-course signed transfer model for binary, paid feedback."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


NAMES = ("four_up", "exactly_three", "exactly_four", "three_or_four")
TRUTH = np.array([[0, 0, 0, 1, 1], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0],
                  [0, 0, 1, 1, 0]], dtype=float)
ADDRESS = np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1],
                    [1, -1, -1, 1]], dtype=float) / 2
BLOCKS = (slice(0, 1), slice(1, 19), slice(19, 27), slice(27, 35))
GROUPS = np.repeat(np.arange(4), [1, 18, 8, 8])
COSTS = (0, 2, 4, 6, 8)
CHEAP = (8, 6, 6, 6)
FULL = (8, 8, 8, 8)


def require(condition: bool, note: str) -> None:
    if not condition:
        raise ValueError("E31 replay invariant failed: " + note)


def bits(rows: np.ndarray, task: np.ndarray) -> np.ndarray:
    """Decode only one requested binary verdict per row. Rows are [users,n,4]."""
    stars = rows[:, :, 2]
    require(np.all((1 <= stars) & (stars <= 5)), "rating out of range")
    return TRUTH[task[:, None], stars - 1]


def timeline(rows: np.ndarray) -> list[np.ndarray]:
    """Return [8 support,8 exam] x4 then four revisits of 4, skipping boundary ties."""
    require(np.all(np.diff(rows[:, 3]) >= 0), "unsorted calendar")
    pieces = []
    for count in (8, 8) * 4 + (4,) * 4:
        if len(rows) < count:
            break
        pieces.append(rows[:count])
        rows = rows[np.searchsorted(rows[:, 3], rows[count - 1, 3], side="right"):]
    return pieces


@dataclass(frozen=True)
class Batch:
    teaching: np.ndarray
    exam: np.ndarray
    task: np.ndarray
    index: np.ndarray
    revisit: np.ndarray
    order: np.ndarray

    @classmethod
    def make(cls, users: list[np.ndarray], seed: int) -> tuple[Batch, dict]:
        """Select by times and coverage only. A user contributes at most one sequence."""
        pieces = [timeline(u) for u in users]
        valid = [p for p in pieces if len(p) >= 8]
        idx = np.array([i for i, p in enumerate(valid) if len(p) == 12], dtype=int)
        require(len(valid) > 0, "no complete lessons")
        for p in valid:
            a = np.concatenate(p)
            require(np.unique(a[:, 0]).size == 1 and np.unique(a[:, 1]).size == len(a),
                    "mixed users or repeated items")
            require(all(x[-1, 3] < y[0, 3] for x, y in zip(p, p[1:])), "same-second spill")
        first = np.array([p[:8] for p in valid])
        ids = first[:, 0, 0, 0]
        require(len(np.unique(ids)) == len(ids) and np.all(np.diff(ids) > 0), "user order")
        later = np.array([valid[j][8:] for j in idx], dtype=np.int64).reshape(-1, 4, 4, 4)
        rng = np.random.default_rng(seed)
        task = rng.random((len(valid), 4)).argsort(1)
        order = rng.random((len(idx), 4)).argsort(1)
        obj = cls(first[:, ::2], first[:, 1::2], task, idx, later, order)
        return obj, dict(candidates=len(users), complete=len(valid), returners=len(idx),
                         by_block=[sum(len(p) > i for p in pieces) for i in range(12)])


@dataclass(frozen=True)
class Catalog:
    x: np.ndarray
    prior: np.ndarray

    def evidence(self, paid: np.ndarray, task: np.ndarray) -> np.ndarray:
        """Paid rows only, [users,k,4] to residual sums [users,d]."""
        i = paid[:, :, 1]
        residual = bits(paid, task) - self.prior[i, task[:, None]]
        return np.einsum("nk,nkd->nd", residual, self.x[i])

    def score(self, items: np.ndarray, task: np.ndarray, vector: np.ndarray) -> np.ndarray:
        """Forecast without any labels, [users,k] movie IDs and [users,d] coefficients."""
        p = self.prior[items, task[:, None]]
        return (p + np.einsum("nkd,nd->nk", self.x[items], vector)).clip(0., 1.)


class Store:
    """[users,4,d] phase-coded memory with a single-write contract per address."""

    def __init__(self, n: int, d: int, direct: bool = False) -> None:
        self.direct = direct
        self.h = np.zeros((n, 4, d))
        self.written = np.zeros((n, 4), dtype=bool)
        self.phase = 0

    def basis(self) -> np.ndarray:
        return np.eye(4) if self.direct else np.roll(ADDRESS, self.phase, axis=1)

    def enter(self, task: np.ndarray, value: np.ndarray) -> None:
        require(task.shape == (len(self.h),) and value.shape == self.h.shape[::2], "write shape")
        require(np.all((task >= 0) & (task < 4)), "address")
        index = np.arange(len(task))
        require(not np.any(self.written[index, task]), "address already used")
        self.written[index, task] = True
        if self.direct:
            self.h[index, task] = value
        else:
            self.phase += 1
            self.h = np.roll(self.h, 1, axis=1)
            self.h += self.basis()[task, :, None] * value[:, None, :]

    def read(self) -> np.ndarray:
        return self.h.copy() if self.direct else (self.basis() @ self.h) * self.written[..., None]


def augmented(old: np.ndarray, task: np.ndarray, evidence: np.ndarray) -> np.ndarray:
    """Fork a hypothetical current lesson without mutating the paid history."""
    result = old.copy()
    result[np.arange(len(task)), task] = evidence
    return result


def design(history: np.ndarray, query: np.ndarray) -> np.ndarray:
    """[n,4,35] history and [n,k,35] queries to [n,k,16] source-by-block kernels."""
    return np.stack([np.einsum("nsd,nkd->nks", history[:, :, block], query[:, :, block])
                     for block in BLOCKS], axis=-1).reshape(len(query), query.shape[1], 16)


def vector(history: np.ndarray, task: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """[users,4,d] histories to one [users,d] vector, learned source/target signs."""
    scales = weights[task][:, :, GROUPS[:history.shape[-1]]]
    return np.einsum("nsd,nsd->nd", history, scales)


def fit(batch: Batch, table: Catalog) -> dict[str, np.ndarray]:
    """Fit readouts from donor exams only. Each donor lesson has total weight one."""
    n = len(batch.task)
    g = np.zeros((4, 16, 16))
    r = np.zeros((4, 16))
    for schedule in (CHEAP, FULL):
        store = Store(n, 35)
        for j, cost in enumerate(schedule):
            task = batch.task[:, j]
            exam = batch.exam[:, j]
            items = exam[:, :, 1]
            residual = bits(exam, task) - table.prior[items, task[:, None]]
            for k in COSTS:
                current = table.evidence(batch.teaching[:, j, :k], task)
                features = design(augmented(store.read(), task, current), table.x[items])
                for target in range(4):
                    use = task == target
                    x = features[use].reshape(-1, 16)
                    y = residual[use].ravel()
                    g[target] += x.T @ x
                    r[target] += x.T @ y
            store.enter(task, table.evidence(batch.teaching[:, j, :cost], task))
    models = {}
    penalty = 2 * len(COSTS) * batch.exam.shape[2]
    for key in ("all", "fresh", "scalar", "no_title"):
        w = np.zeros((4, 16))
        for t in range(4):
            idx = np.arange(16)
            if key == "fresh":
                idx = idx[idx // 4 == t]
            if key == "scalar":
                idx = idx[idx % 4 == 0]
            if key == "no_title":
                idx = idx[idx % 4 != 3]
            s = g[t][np.ix_(idx, idx)] + penalty * np.eye(len(idx))
            w[t, idx] = np.linalg.solve(s, r[t, idx])
        models[key] = w.reshape(4, 4, 4)
    return models


@dataclass(frozen=True)
class Replay:
    predictions: np.ndarray
    old: np.ndarray
    refreshed: np.ndarray
    drift: float
    lost: float
    state_bytes: int


def replay(batch: Batch, table: Catalog, weights: np.ndarray, schedule: tuple[int, ...],
           direct: bool = False) -> Replay:
    """One paid branch, no quiz labels. A frozen recall and a diagnostic refresh."""
    require(len(schedule) == 4 and all(k in COSTS for k in schedule), "schedule")
    n, d = len(batch.task), table.x.shape[1]
    memory = Store(n, d, direct)
    saved = Store(n, d, direct)
    scores = []
    worst = 0.
    lost = 0.
    for j, cost in enumerate(schedule):
        task = batch.task[:, j]
        memory.enter(task, table.evidence(batch.teaching[:, j, :cost], task))
        current = vector(memory.read(), task, weights)
        saved.enter(task, current)
        scores.append(table.score(batch.exam[:, j, :, 1], task, current))
        frozen = saved.read()
        for i in range(j + 1):
            key = batch.task[:, i]
            old = table.score(batch.exam[:, i, :, 1], key, frozen[np.arange(n), key])
            worst = max(worst, float(np.max(np.abs(old - scores[i]))))
            lost = max(lost, float(((old >= .5) != (scores[i] >= .5)).mean()))
    old = np.empty((len(batch.index), 4, 4))
    refreshed = np.empty_like(old)
    history = memory.read()[batch.index]
    for j in range(4):
        key = batch.order[:, j]
        items = batch.revisit[:, j, :, 1]
        old[:, j] = table.score(items, key, frozen[batch.index, key])
        refreshed[:, j] = table.score(items, key, vector(history, key, weights))
    payload = sum(store.h[0].nbytes + store.written[0].nbytes for store in (memory, saved))
    return Replay(np.stack(scores, axis=1), old, refreshed, worst, lost, int(payload))


def trajectory(batch: Batch, table: Catalog, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Separate counterfactuals. Never feed an alternate purchase into the deployed branch."""
    n = len(batch.task)
    predictions = np.empty((n, 4, len(COSTS), 8))
    dose = np.empty((n, 4, 8))
    paid = []
    for j, cost in enumerate(CHEAP):
        key = batch.task[:, j]
        items = batch.exam[:, j, :, 1]
        previous = np.zeros((n, 4, 35))
        for depth in range(j + 1):
            if depth:
                t, value = paid[-depth]
                previous[np.arange(n), t] = value
            if j == 3:
                own = table.evidence(batch.teaching[:, j, :cost], key)
                proposed = augmented(previous, key, own)
                dose[:, depth] = table.score(items, key, vector(proposed, key, weights))
        for step, k in enumerate(COSTS):
            own = table.evidence(batch.teaching[:, j, :k], key)
            proposed = augmented(previous, key, own)
            predictions[:, j, step] = table.score(items, key, vector(proposed, key, weights))
        paid.append((key, table.evidence(batch.teaching[:, j, :cost], key)))
    return predictions, dose
