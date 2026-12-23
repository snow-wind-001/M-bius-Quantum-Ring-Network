"""Functional Fourier rings. Explicit recurrent adjoints and finite margin transactions."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from mqr.go_cone import project_halfspaces
from mqr.studies.go22_stream import WIDTH, decode

ARMS = ("free", "veto", "guard", "wide", "fixed", "pool", "naive", "dynamic", "linked",
        "decay", "compensated", "register", "mixed_free", "mixed_veto", "mixed")
ADAPTIVE = ("pool", "naive", "dynamic", "linked")
UNPROTECTED = ("free", "mixed_free")
LINKED = ("linked", "mixed_free", "mixed_veto", "mixed")
DT = torch.float64
OMEGA = torch.arange(1, 6, 2, dtype=DT) * (math.pi / 6)
LAGS = torch.arange(5, -1, -1, dtype=DT)
PHASE = LAGS[:, None] * OMEGA
C = PHASE.cos() / math.sqrt(3)
S = PHASE.sin() / math.sqrt(3)
N_FEATURES = 48
LINK = math.pi / 12


@dataclass(frozen=True)
class View:
    """Public events, chronological within each address, with time until query."""

    signs: torch.Tensor
    ages: torch.Tensor
    keys: torch.Tensor

    def __len__(self) -> int:
        return len(self.keys)

    def select(self, idx) -> View:
        return View(self.signs[idx], self.ages[idx], self.keys[idx])

    @staticmethod
    def combine(parts: list[View]) -> View:
        return View(*(torch.cat([getattr(p, k) for p in parts]) for k in ("signs", "ages", "keys")))


def observe(moves: torch.Tensor, keys: torch.Tensor, delay: int | torch.Tensor = 0) -> View:
    """The public low bit of the query swaps local addresses, never the answer sign."""
    if keys.shape != (len(moves),) or keys.is_floating_point() or ((keys < 0) | (keys > 3)).any():
        raise ValueError("Expected one public key in 0..3 per observation")
    signs, times = decode(moves)
    swap = (keys % 2).bool()[:, None, None]
    delay = torch.as_tensor(delay).expand(len(moves))
    if (delay < 0).any() or delay.is_floating_point():
        raise ValueError("Delay must be a nonnegative integer number of silent steps")
    return View(torch.where(swap, signs.flip(1), signs).double(),
                WIDTH - 1 - torch.where(swap, times.flip(1), times) + delay[:, None, None], keys.long())


def basis(theta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Real plane powers for [2] frequency offsets, synthesized in the initial basis.

    State for one address is six real numbers in three planes. Each public visit
    rotates its prior state then adds b*(1,0,1,0,1,0)/sqrt(3). Scalar retention
    on every ply commutes with the rotations. No timestamp channel reaches the readout.
    """
    phases = PHASE[None] + theta[:, None, None] * LAGS[None, :, None]
    c, s = phases.cos() / math.sqrt(3), phases.sin() / math.sqrt(3)
    return c @ C.T + s @ S.T, LAGS[None, :, None] * (c @ S.T - s @ C.T)


def features(view: View, theta: torch.Tensor, arm: str) -> tuple[torch.Tensor, torch.Tensor]:
    """[N,2,6] decoded states and their per-address angle derivatives."""
    h = view.signs
    if arm == "register":
        return h, torch.zeros_like(h)
    if arm in ("decay", "compensated"):
        h = h * (0.97 ** view.ages.double())
    rot, d_rot = basis(theta)
    values = torch.bmm(h.transpose(0, 1), rot).transpose(0, 1)
    deriv = torch.bmm(h.transpose(0, 1), d_rot).transpose(0, 1)
    if arm == "compensated":
        # Sign decoding uses the binary prior after synthesis. No event times needed.
        return values.sign(), torch.zeros_like(values)
    return values, deriv


def interactions(values: torch.Tensor) -> torch.Tensor:
    p = values[:, 0, :, None] * values[:, 1, None, :]
    return torch.cat([values.flatten(1), p.flatten(1)], dim=1)


class Student:
    """One scalar function per slot, four public offsets, shared or private recurrence.

    A single memory with three independent readouts ('wide') controls for increasing
    the rank of the readout alone. Private slots retain their parameters while idle.
    """

    link_angle = LINK
    polarity = None
    shared_memory = False

    def __init__(self, arm: str, *, link_angle: float = LINK):
        if arm not in ARMS:
            raise ValueError(arm)
        if not 0 <= link_angle <= math.pi / 2:
            raise ValueError("Mixing angle must be in [0, pi/2]")
        self.link_angle = link_angle
        self.arm = arm
        fixed = arm not in ("free", "guard", "veto", *ADAPTIVE)
        self.issued = 3 if fixed else 1
        self.routes = [0, 0, 1, 2] if fixed else [0] * 4
        self.version = 0
        self.bias = torch.zeros(4, dtype=DT)
        self.weights = torch.zeros(3 if fixed or arm == "pool" else 1, N_FEATURES, dtype=DT)
        self.theta = torch.zeros(1 if arm == "wide" else len(self.weights), 2, dtype=DT)
        self.active = 0

    def copy(self) -> Student:
        result = Student(self.arm, link_angle=self.link_angle)
        result.shared_memory = self.shared_memory
        result.version, result.routes = self.version, self.routes.copy()
        if self.polarity is not None:
            result.polarity = self.polarity.copy()
        result.issued, result.active = self.issued, self.active
        result.bias, result.weights, result.theta = self.bias.clone(), self.weights.clone(), self.theta.clone()
        return result

    def grow(self, key: int) -> None:
        """Mount a new working slot on a shadow only. No learning occurs here."""
        if self.arm not in ADAPTIVE or self.issued >= 3:
            raise ValueError("No further slot available")
        if len(self.weights) == self.issued:
            self.weights = torch.cat([self.weights, torch.zeros_like(self.weights[:1])])
            if not self.shared_memory:
                self.theta = torch.cat([self.theta, torch.zeros_like(self.theta[:1])])
        self.routes[key] = self.issued
        self.issued += 1

    def vector(self) -> torch.Tensor:
        return torch.cat([self.bias, self.weights.flatten(), self.theta.flatten()])

    def install(self, params: torch.Tensor) -> None:
        self.bias.copy_(params[:4])
        self.weights.copy_(params[4:4 + self.weights.numel()].view_as(self.weights))
        self.theta.copy_(params[4 + self.weights.numel():].view_as(self.theta))

    def resident_bytes(self) -> int:
        # Parameter tensors + compact route IDs. Plain SGD has no persistent moments.
        return 8 * (4 + self.weights.numel() + self.theta.numel()) + len(self.routes) + (
            4 if self.polarity is not None else 0)

    def evaluate(self, view: View, *, jac: bool = False, cut: bool = False) -> tuple:
        """Return logits, exact current-parameter normals and readout term counts.

        For linked slots an orthogonal plane rotation mixes the base and expert
        scalar responses before thresholding. Only the expert-side output is read.
        """
        route = torch.tensor(self.routes)[view.keys]
        value = self.bias[view.keys]
        matrix = torch.zeros(len(view), self.vector().numel(), dtype=DT) if jac else None
        if jac:
            matrix.scatter_(1, view.keys[:, None], 1.0)
        terms = 0
        shared = features(view, self.theta[0], self.arm) if self.shared_memory else None
        for i in range(self.issued):
            coeff = (route == i).to(DT)
            if self.arm in LINKED and not cut:
                if i == 0:
                    coeff += (route != 0).to(DT) * math.sin(self.link_angle)
                else:
                    coeff *= math.cos(self.link_angle)
            used = coeff != 0
            if not bool(used.any()):
                continue
            terms += int(used.sum())
            k = 0 if self.arm == "wide" or self.shared_memory else i
            if shared is None:
                v, derivative = features(view.select(used), self.theta[k], self.arm)
            else:
                v, derivative = shared[0][used], shared[1][used]
            if self.arm == "decay":
                # Fixed gain for an age of 32 plies. No per-example age at readout.
                v = v / (0.97 ** 32)
                derivative = derivative / (0.97 ** 32)
            w = self.weights[i]
            design = interactions(v)
            value[used] += (design @ w) * coeff[used]
            if jac:
                a = 4 + i * N_FEATURES
                matrix[used, a:a + N_FEATURES] = design * coeff[used, None]
                cross = w[12:].reshape(6, 6)
                adj = torch.stack((w[:6] + v[:, 1] @ cross.T, w[6:12] + v[:, 0] @ cross), 1)
                b = 4 + self.weights.numel() + 2 * k
                matrix[used, b:b + 2] += (adj * derivative).sum(-1) * coeff[used, None]
        if self.polarity is not None:
            direction = torch.tensor(self.polarity, dtype=DT)[view.keys]
            value *= direction
            if jac:
                matrix *= direction[:, None]
        return value, matrix, terms


@dataclass(frozen=True)
class Guard:
    """Immutable past data, signs and fixed positive lower bounds."""

    view: View
    y: torch.Tensor
    floor: torch.Tensor
    initial_jacobian: torch.Tensor | None = None
    readout_only: bool = False
    weight_by_link: bool = False

    def __post_init__(self) -> None:
        shape = (len(self.view),)
        if (not len(self.view) or self.y.shape != shape or self.floor.shape != shape
                or not (self.y.abs() == 1).all() or not torch.isfinite(self.floor).all()
                or not (self.floor > 0).all()):
            raise ValueError("Each saved action requires a binary sign and a positive floor")

    def slack(self, model: Student) -> torch.Tensor:
        return model.evaluate(self.view)[0] * self.y - self.floor


def update(model: Student, view: View, y: torch.Tensor, guard: Guard | None,
           replay: tuple[View, torch.Tensor] | None = None) -> dict:
    """One proximal squared-error step, with optional fresh projection and finite recheck."""
    if len(view) != 16 or y.shape != (16,) or not bool((y.abs() == 1).all()):
        raise ValueError("A transaction needs sixteen binary signs")
    if replay is not None:
        past, old_y = replay
        if len(past) != 4 or old_y.shape != (4,) or not (old_y.abs() == 1).all():
            raise ValueError("Budget is four replay examples")
        view, y = View.combine([view, past]), torch.cat([y, old_y])
    pre, j, terms = model.evaluate(view, jac=True)
    before = model.vector()
    error = (pre - y).clamp(-2, 2)
    grad = j.T @ error / len(y)
    off = 4 + model.weights.numel()
    # Coordinates are scaled separately. Only touched slot weights are regularized.
    delta = -0.48 * grad
    delta[:4] *= 0.15
    delta[off:] = -0.002 * grad[off:]
    # Do not apply a full-window penalty to a parked slot seen only in replay.
    usage = j[:, 4:off].reshape(len(y), -1, N_FEATURES).abs().sum(2).gt(0)
    mass = usage.double()
    if guard is not None and guard.weight_by_link and model.arm in LINKED:
        # Diagnostic control: a weakly mixed branch receives a smaller L1 penalty.
        linked = torch.tensor(model.routes)[view.keys] != 0
        mass[linked, 0] *= math.sin(model.link_angle) ** 2
        mass[linked, 1:] *= math.cos(model.link_angle) ** 2
    strength = mass.mean(0).repeat_interleave(N_FEATURES)
    w = before[4:off] + delta[4:off]
    shrink = w.sign() * (w.abs() - 0.48 * 0.32 * strength).clamp_min(0)
    delta[4:off] = shrink - before[4:off]
    raw = float(delta.norm())
    active = violation = backtracks = normal_bytes = 0
    converged = True
    protected = guard is not None and model.arm not in UNPROTECTED
    if guard is not None:
        old, normals, nt = model.evaluate(guard.view, jac=model.arm not in (*UNPROTECTED, "veto", "mixed_veto"))
        terms += nt
        slack = old * guard.y - guard.floor
        if protected and float(slack.min()) < -1e-8:
            raise ValueError("Infeasible old route")
        if normals is not None:
            if guard.initial_jacobian is not None:
                if guard.initial_jacobian.shape != normals.shape:
                    raise ValueError("Initial normals require the same layout")
                normals = guard.initial_jacobian.clone()
            if guard.readout_only:
                normals[:, off:] = 0
            normals *= guard.y[:, None]
            normal_bytes = normals.numel() * normals.element_size()
            if bool((normals @ delta < -slack).any()):
                # Small interior reserve for second-order drift. Zero stays feasible.
                delta, info = project_halfspaces(delta, normals, -0.95 * slack.clamp_min(0),
                                                 tolerance=1e-7, max_sweeps=96)
                active, converged = info["active"], info["converged"]
    accepted = False
    trial = model.copy()
    min_slack = None
    for backtracks in range(13):
        step = delta / (2**backtracks)
        if float(step.norm()) <= 1e-9:
            break
        trial.install(before + step)
        if guard is not None:
            old, _, nt = trial.evaluate(guard.view)
            terms += nt
            dist = old * guard.y - guard.floor
            min_slack = float(dist.min())
            violation = int((dist < -1e-8).sum())
            if protected and violation:
                continue
        if torch.isfinite(step).all():
            model.install(before + step)
            model.version += 1
            accepted = True
            break
    if not accepted and guard is not None:
        dist = guard.slack(model)
        terms += len(guard.view)
        min_slack = float(dist.min())
        violation = int((dist < -1e-8).sum())
    return dict(accepted=accepted, raw=raw, step=float((model.vector() - before).norm()),
                projected=int(active > 0), active=active, converged=converged,
                backtracks=backtracks, slack=min_slack, violations=violation,
                correct=int(((pre[:16] > 0) == (y[:16] > 0)).sum()),
                normal_bytes=normal_bytes, terms=terms, replay=len(y) - 16)
