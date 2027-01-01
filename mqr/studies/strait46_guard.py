"""Shared online readout with one verifiable behavior per six-slot ring entry."""

from __future__ import annotations

import numpy as np

from mqr.studies.cove_student import BASIS, Q

MODES = ('plain', 'scale', 'replay', 'project', 'lift')
PROTECTED = ('project', 'lift')
WIDTH = 14
PACKET = WIDTH + 4
TOL = 1.e-10


def _check(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def key(alias: int, explicit: int, number: int | None = None) -> np.ndarray:
    """Unit [14] address from public classes and an optional one-based lesson ID."""
    _check(alias in range(3) and explicit in range(3), 'invalid public class')
    if number is not None:
        _check(number in range(1, 19), 'invalid course number')
    phase = number if number is not None else 3*alias+explicit+1
    angles = 2*np.pi*phase*np.arange(1, 5)/19.
    return np.r_[np.eye(3)[alias], np.eye(3)[explicit],
                 np.cos(angles)/2, np.sin(angles)/2]/np.sqrt(3.)


def readout(x: np.ndarray) -> np.ndarray:
    """Return the [3,42] linear readout for a unit [14] key."""
    _check(x.shape == (WIDTH,) and abs(x@x-1.) < 1.e-12, 'expected a unit key')
    return np.kron(np.eye(3), x)


def condition(p: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Update the within-lesson [6] target only after seeing a signed [3] reply."""
    _check(p.shape == (6,) and abs(p.sum()-1.) < 1.e-12 and p.min() >= 0.,
           'invalid posterior')
    _check(z.shape == (3,) and np.isfinite(z).all(), 'invalid contrast')
    mass = p*(.5+.47*np.tanh(6.*np.r_[z, -z]))
    return .997*mass/mass.sum()+.003/6


class Anchors:
    """A packed context, signed contrast and scalar margin, never the old weights."""

    def __init__(self, direct: bool = False):
        self.direct = direct
        self.blocks: list[np.ndarray] = []
        self.count = 0

    def rows(self) -> np.ndarray:
        """Decode all [count,18] records in chronological order."""
        if not self.blocks:
            return np.empty((0, PACKET))
        out = []
        for i, block in enumerate(self.blocks):
            size = min(6, self.count-6*i)
            out.append(block[:size] if self.direct else BASIS[:size][::-1] @ block)
        return np.vstack(out)

    def write(self, x: np.ndarray, z: np.ndarray, margin: float) -> None:
        """Append one record, checking old and new rows before committing the block."""
        _check(x.shape == (WIDTH,) and abs(x@x-1.) < 1.e-12, 'invalid key')
        _check(z.shape == (3,) and np.isfinite(margin)
               and ((margin == 0. and not np.any(z))
                    or (margin > 1.e-7 and abs(z@z-1.) < 1.e-12)), 'invalid anchor')
        packet = np.r_[x, z, margin]
        k = self.count % 6
        old = self.blocks[-1] if k else np.zeros((6, PACKET))
        if self.direct:
            candidate = old.copy()
            candidate[k] = packet
        else:
            candidate = Q @ old + np.outer(BASIS[0], packet)
            expected = np.vstack([BASIS[:k][::-1] @ old, packet])
            _check(np.max(np.abs(BASIS[:k+1][::-1] @ candidate-expected)) < 1.e-12,
                   'ring write drifted')
        if k:
            self.blocks[-1] = candidate
        else:
            self.blocks.append(candidate)
        self.count += 1

    def constraints(self) -> tuple[np.ndarray, np.ndarray]:
        """Each nonempty record yields one row [42] and one target logit."""
        rows = self.rows()
        active = rows[rows[:, -1] > 5.e-8]
        a = active[:, WIDTH:-1, None]*active[:, None, :WIDTH]
        return a.reshape(len(active), WIDTH*3), active[:, -1]


def tangent(operator: np.ndarray, a: np.ndarray) -> tuple[np.ndarray, int]:
    """Compute K P without materializing the 42-by-42 nullspace projector P."""
    if not len(a):
        return operator.copy(), 0
    _, s, vt = np.linalg.svd(a, full_matrices=False)
    basis = vt[s > TOL]
    return operator-(operator@basis.T)@basis, len(basis)


def proposal(mode: str, theta: np.ndarray, k: np.ndarray, residual: np.ndarray,
             a: np.ndarray, margins: np.ndarray) -> tuple[np.ndarray, int, bool]:
    """Bounded parameter step for a row-isometric [3,42] current operator."""
    _check(mode in MODES, 'unknown update rule')
    step = k.T@residual
    radius = np.linalg.norm(step)
    rank = -1
    if mode == 'replay':
        replayed = theta+step
        for row, margin in zip(a, margins, strict=True):
            replayed += (margin-row@replayed)*row
        step = replayed-theta
    elif mode in ('scale', 'project', 'lift'):
        kp, rank = tangent(k, a)
        projected = kp.T@residual
        if mode == 'scale':
            step *= np.linalg.norm(projected)/max(radius, 1.e-30)
        elif mode == 'project':
            step = projected
        else:
            u, s, vt = np.linalg.svd(kp, full_matrices=False)
            kept = s > 1.e-7
            step = vt[kept].T @ ((u[:, kept].T@residual)/s[kept])
            step, _ = tangent(step[None], a)
            step = step[0]
    magnitude = np.linalg.norm(step)
    capped = bool(magnitude > radius+TOL)
    if magnitude > radius:
        step *= radius/magnitude
    change = k@step
    if change@change > 2*(residual@change):
        step *= max(0., (residual@change)/(change@change))
    if np.linalg.norm(step) <= TOL:
        step[:] = 0.
    return step, rank, capped


class Shared:
    """One 42-parameter learner. No inference method can read an archived answer."""

    def __init__(self, mode: str, direct: bool = False):
        _check(mode in MODES, 'unknown learner')
        self.mode = mode
        self.theta = np.zeros(3*WIDTH)
        self.anchors = Anchors(direct)
        self.active = False
        self.peak = self.theta.nbytes

    def begin(self, x: np.ndarray) -> None:
        """Open a fresh local estimator while preserving the shared readout."""
        _check(not self.active, 'lesson still open')
        self.k = readout(x)
        self.post = np.full(6, 1./6)
        self.cards: list[np.ndarray] = []
        self.active = True
        self._memory()

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict three coefficients using just the current parameters and public key."""
        return readout(x)@self.theta

    def _memory(self) -> None:
        amount = self.theta.nbytes + sum(block.nbytes for block in self.anchors.blocks)
        if self.active:
            amount += self.k.nbytes+self.post.nbytes+sum(v.nbytes for v in self.cards)
        self.peak = max(self.peak, amount)

    def update(self, delta: np.ndarray, answer: int) -> dict:
        """Take one [3] comparison after commitment. Validate constraints before mutation."""
        _check(self.active and len(self.cards) < 4 and answer in (0, 1), 'invalid receipt')
        z = (2*answer-1)*delta
        new = condition(self.post, z)
        residual = new[:3]-new[3:]-self.k@self.theta
        a, margins = self.anchors.constraints()
        raw = self.k.T@residual
        step, rank, capped = proposal(self.mode, self.theta, self.k, residual, a, margins)
        candidate = self.theta+step
        final = np.linalg.norm(residual-self.k@step)
        _check(final <= np.linalg.norm(residual)+1.e-12, 'new target moved away')
        old = a@candidate
        drift = float(np.max(np.abs(old-margins), initial=0.))
        if self.mode in PROTECTED:
            _check(drift < 1.e-8 and (old > 0.).all(), 'unverified update')
        self.theta = candidate
        self.post = new
        self.cards.append(z)
        self._memory()
        return dict(norm=float(np.linalg.norm(step)), raw=float(np.linalg.norm(raw)),
                    conflict=int((a@(candidate-step+raw) <= 0.).sum()), active=len(a),
                    rank=rank, capped=int(capped), reversed=int((old <= 0.).sum()),
                    drift=drift, residual=float(final))

    def close(self) -> float:
        """Keep the smallest strictly positive normalized margin paid for this lesson."""
        _check(self.active and len(self.cards) > 0, 'no paid answer')
        current = self.k@self.theta
        directions = [z/np.linalg.norm(z) for z in self.cards if np.linalg.norm(z) > TOL]
        viable = [a for a in directions if a@current > 1.e-7]
        chosen = min(viable, key=lambda a: round(float(a@current), 10)) if viable else np.zeros(3)
        margin = float(chosen@current)
        self.anchors.write(self.k[0, :WIDTH], chosen, margin)
        self._memory()
        self.active = False
        del self.k, self.cards, self.post
        return margin
