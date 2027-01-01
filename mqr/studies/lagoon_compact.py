"""E24. Dual coordinates of a protected semantic readout with rowwise int8 keys."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mqr.studies.lagoon_agent import DIM, EYE, TEMP, Readout, Student
from mqr.studies.lagoon_guard import StudentWithGuard


def quantize(x: np.ndarray) -> np.ndarray:
    """Encode [...,1024] nonzero float rows independently."""
    scale = np.max(np.abs(x), axis=-1, keepdims=True)
    if x.shape[-1] != DIM or not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError("Invalid semantic key")
    return np.rint((x / scale) * 127).astype(np.int8)


def normalize(k: np.ndarray) -> np.ndarray:
    """Reconstruct normalized float64 rows from int8 before arithmetic."""
    x = k.astype(np.float64)
    x /= np.linalg.norm(x, axis=-1, keepdims=True)
    return x


def quantized(x: np.ndarray) -> np.ndarray:
    return normalize(quantize(x))


class RoundedStudent(StudentWithGuard):
    """Original orthogonal calculation on the same rounded input stream."""
    def begin(self, x: np.ndarray) -> None:
        super().begin(quantized(x))

    def stored(self, X: np.ndarray) -> np.ndarray:
        return super().stored(quantized(X))


@dataclass
class Change:
    keys: np.ndarray
    z: np.ndarray
    norm: float
    length: float
    drift: float


class Compact(Readout):
    """Store int8 [n,d] keys and float64 [n,8] dual coefficients without a Gram cache."""
    def __init__(self, arm: str = "semantic"):
        if arm != "semantic":
            raise ValueError(arm)
        super().__init__(arm)
        self.keys = np.empty((0,DIM), np.int8)
        self.z = np.empty((0,8), np.float64)

    clean_zero = True

    def clean(self, rows: np.ndarray) -> np.ndarray:
        if self.clean_zero:
            rows[abs(rows) <= 1.e-12] = 0.
        return rows

    def size(self) -> int:
        return self.keys.nbytes + self.z.nbytes + self.weights.nbytes

    def scores(self, x: np.ndarray) -> np.ndarray:
        return self.clean((quantized(x) @ normalize(self.keys).T) @ self.z)

    def propose(self, x: np.ndarray, label: int | None) -> Change | None:
        """None label means preserve the current score without a feedback update."""
        raw = quantize(x)
        u = normalize(raw)
        k = normalize(self.keys)
        cross = k @ u
        old = self.clean(cross @ self.z)
        try:
            a = np.linalg.solve(k @ k.T, cross)
        except np.linalg.LinAlgError:
            return None
        d = u - a @ k
        norm = float(np.linalg.norm(d))
        if not np.isfinite(norm):
            return None
        if norm < 1.e-6:
            if label is not None and int(old.argmax()) != label:
                return None
            return Change(self.keys, self.z, 0., 0., 0.)
        delta = np.zeros(8) if label is None else EYE[label] - old
        c = delta / (norm * norm)
        z = np.vstack((self.z - a[:, None] * c, c))
        keys = np.vstack((self.keys, raw))
        full = normalize(keys)
        # Audit each old key and the incoming one, before touching the live state.
        before = self.clean((k @ k.T) @ self.z)
        after = self.clean((full @ full.T) @ z)
        target = np.vstack((before, old + delta))
        drift = float(np.max(np.abs(after-target)))
        if (not drift <= 1.e-8 or
                not np.array_equal(before.argmax(1), after[:-1].argmax(1)) or
                (label is None and old.argmax() != after[-1].argmax())):
            return None
        return Change(keys, z, norm, float(np.linalg.norm(c)*norm), drift)

    def commit(self, proposal: Change, probs: np.ndarray | None, label: int | None) -> None:
        if label is not None:
            credit = self.weights * probs[:, label]
            self.weights = .95 * credit / credit.sum() + .05 / len(TEMP)
            self.certified += 1
        if proposal.norm:
            self.min_residual = min(self.min_residual, proposal.norm)
        self.keys, self.z = proposal.keys, proposal.z
        self.path += proposal.length
        self.cross = max(self.cross, proposal.drift)


class CompactStudent(StudentWithGuard):
    """Same semantic controller. Commit only after all three independent checks."""
    def __init__(self, arm: str = "semantic"):
        super().__init__(arm)
        self.channels = [Compact(arm) for _ in self.channels]

    def finish(self) -> None:
        reserve = not self.settled
        Student.finish(self)
        if reserve:
            offers = [m.propose(x, None) for m,x in zip(self.channels,self.active)]
            if any(p is None for p in offers):
                self.meter["guard_failure"] += 1
                return
            for m,p in zip(self.channels,offers):
                m.commit(p,None,None)
                self.meter["constraints"] += int(p.norm > 0)



class StrictStudent(CompactStudent):
    """Keep raw argmax comparisons as the pre-fix diagnostic."""
    def __init__(self, arm: str = "semantic"):
        super().__init__(arm)
        for m in self.channels:
            m.clean_zero = False
