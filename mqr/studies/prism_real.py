"""E33. Signed task composition and a protected low-rank online update."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import blake2s
import re

import numpy as np


CODES = np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1],
                  [1, -1, -1, 1]], dtype=float) / 2


class Memory:
    """Four one-write addresses. Cyclic phase advances after each committed vector."""

    def __init__(self, width: int, direct: bool = False) -> None:
        self.direct = direct
        self.phase = 0
        self.h = np.zeros((4, width))
        self.used = np.zeros(4, dtype=bool)

    def write(self, key: int, value: np.ndarray) -> None:
        if key not in range(4) or self.used[key] or value.shape != (self.h.shape[1],):
            raise ValueError("Duplicate or invalid address")
        if self.direct:
            self.h[key] = value
        else:
            self.phase = (self.phase + 1) % 4
            self.h = np.roll(self.h, 1, axis=0)
            self.h += np.roll(CODES[key], self.phase)[:, None] * value
        self.used[key] = True

    def read(self, key: int) -> np.ndarray:
        if key not in range(4) or not self.used[key]:
            raise ValueError("Unallocated")
        return self.h[key].copy() if self.direct else np.roll(CODES[key], self.phase) @ self.h


class Online:
    """Mean [d], covariance represented as I - UᵀU. One rank-one row per paid answer."""

    def __init__(self, mean: np.ndarray, basis: np.ndarray | None = None) -> None:
        self.m = mean.copy()
        self.u = np.zeros((0, len(mean))) if basis is None else np.sqrt(.5) * basis

    def update(self, x: np.ndarray, y: float) -> None:
        if y not in (-1., 1.) or x.shape != self.m.shape:
            raise ValueError("Binary reward required")
        g = x - self.u.T @ (self.u @ x)
        scale = 1. + x @ g
        if scale < 1. - 1.e-12:
            raise ValueError("Negative variance")
        self.m += g * ((y - x @ self.m) / scale)
        self.u = np.vstack((self.u, g / np.sqrt(scale)))

    def size(self) -> int:
        return self.m.nbytes + self.u.nbytes


def basis_of(rows: np.ndarray) -> np.ndarray:
    """Return an orthonormal row basis. Ignore null singular directions."""
    _, s, v = np.linalg.svd(rows, full_matrices=False)
    return v[s > 1.e-10]


def fit_binary(x: np.ndarray, y: np.ndarray) -> Online:
    """Old lesson labels are zero/one. The first category is the positive one."""
    student = Online(np.zeros(x.shape[1]))
    for row, label in zip(x, y, strict=True):
        student.update(row, 1. - 2. * label)
    return student


def lexical(examples: list, width: int = 4096) -> np.ndarray:
    """Unsupervised lexical control with role-specific words and character trigrams."""
    x = np.zeros((len(examples), width))
    for i, turns in enumerate(examples):
        for speaker, text in enumerate(turns):
            low = " ".join(re.findall(r"\w+", text.lower()))
            parts = ["w" + s for s in low.split()] + ["c" + low[j:j + 3] for j in range(len(low) - 2)]
            for token in parts:
                value = int.from_bytes(blake2s(f"{speaker}{token}".encode(), digest_size=4).digest(), "little")
                x[i, value % width] += 1 if value < 2 ** 31 else -1
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.e-12)


def start_new(memory: Memory, mode: str, anchors: tuple) -> tuple[Online, Online]:
    """The fine classifier starts at zero in every arm. No old direction labels exist."""
    a, b = memory.read(0), memory.read(1)
    if mode == "anchors":
        return fit_binary(*anchors), Online(np.zeros_like(a))
    rows = np.stack([a, b])
    if mode in ("first", "second"):
        rows = rows[:1] if mode == "first" else rows[1:]
    geometry = None if mode in ("fresh", "mean") else basis_of(rows)
    init = np.zeros_like(a) if mode in ("fresh", "geometry") else rows.mean(0)
    return Online(init, geometry), Online(np.zeros_like(a), geometry)


def classify(coarse: np.ndarray, fine: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    address = np.where(q @ fine >= 0., 1, 2)
    return np.where(q @ coarse >= 0., 0, address), address


@dataclass
class Replay:
    target: np.ndarray
    direction: np.ndarray
    old_before: np.ndarray
    old_after: np.ndarray
    worst_drift: float
    updates: int
    working_bytes: int
    final_bytes: int


def replay(x: np.ndarray, y: np.ndarray, stream: list, mode: str, seed: int, paid: int = 8) -> Replay:
    """Replay two complete old lessons and a bounded prefix. Quiz labels are never accessed."""
    if mode not in ("transfer", "fresh", "mean", "geometry", "first", "second", "anchors",
                    "shuffle", "direct"):
        raise ValueError("Unknown arm")
    if not 0 <= paid <= len(stream[2][0]):
        raise ValueError("Cost")
    rng = np.random.default_rng(seed)
    mem = Memory(x.shape[1], mode == "direct")
    original, kept = [], []
    committed = mem.h.nbytes + mem.used.nbytes
    peak = committed
    for j in range(2):
        support, exam = stream[j]
        labels = y[support]
        if mode == "shuffle":
            labels = rng.permutation(labels)
        if mode == "anchors":
            kept.append(support[labels == j])
        model = fit_binary(x[support], labels)
        peak = max(peak, committed + model.size())
        original.append(x[exam] @ model.m)
        mem.write(j, model.m)
        del model
    anchors = ()
    if mode == "anchors":
        ids = np.concatenate(kept)
        anchors = (x[ids], y[ids])
        peak = max(peak, committed + sum(a.nbytes for a in anchors) + (len(ids) + 1) * x.shape[1] * 8)
    coarse, fine = start_new(mem, mode, anchors)
    del anchors
    support, exam = stream[2]
    updates = sum(len(stream[j][0]) for j in range(2))
    predictions, directions = [], []
    for i in range(paid + 1):
        if i:
            item = support[i - 1]
            label = int(y[item])
            if label not in (0, 1, 2):
                raise ValueError("Invalid paid feedback")
            coarse.update(x[item], 1. if label == 0 else -1.)
            updates += 1
            if label:
                fine.update(x[item], 1. if label == 1 else -1.)
                updates += 1
        peak = max(peak, committed + coarse.size() + fine.size())
        a, b = classify(coarse.m, fine.m, x[exam])
        predictions.append(a)
        directions.append(b)
    mem.write(2, coarse.m)
    mem.write(3, fine.m)
    current = np.stack([x[stream[j][1]] @ mem.read(j) for j in range(2)])
    return Replay(np.stack(predictions), np.stack(directions), np.stack(original), current,
                  float(np.abs(current - original).max()), updates, int(peak), int(committed))
