"""Task-blind transactions for the finite-support E6 delayed-symbol drill.

A learner receives signs, then delayed labels. Route indices refer only to its own
archive. No task code, target position, return flag or expected operation enters.
"""
from __future__ import annotations

import copy
import itertools
import json
from dataclasses import dataclass, fields, is_dataclass

import numpy as np

WORDS = np.array(list(itertools.product((-1., 1.), repeat=3)))
POLICIES = ("small", "fixed", "pool", "elastic", "angles", "lookup")
PALETTE = ("minus", "plus")
RANK = ("reuse", "wake", "edit", "readout", "retune", "grow")
TOL = 1e-9


def rotation(kind: str) -> np.ndarray:
    """Two-coordinate orthogonal recurrence, including reflections."""
    if kind in PALETTE:
        return np.array([[0., 1. if kind == "plus" else -1.], [1., 0.]])
    angle = np.deg2rad({"r45": 45, "r60": 60, "r75": 75}[kind])
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def encode(x: np.ndarray, kind: str) -> np.ndarray:
    """Write an (N,3) word stream from zero. The decoder sees only the terminal state."""
    return _encode(x, rotation(kind))


def _encode(x: np.ndarray, q: np.ndarray) -> np.ndarray:
    h = np.zeros((len(x), 2))
    for symbol in x.T:
        h = h @ q.T
        h[:, 0] += symbol
    return h.round(12)


def _validate(x: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    values = np.asarray(x, dtype=np.float64)
    if values.shape != shape or not np.all(np.abs(values) == 1):
        raise ValueError(f"Expected signed data of shape {shape}")
    return values.copy()


def sign(x: np.ndarray) -> np.ndarray:
    """Threshold a scalar score. Very small values are treated as ties."""
    return np.where(x > TOL, 1., -1.)


def _pack(obj):
    if isinstance(obj, np.ndarray):
        return {"_array": obj.tolist(), "dtype": obj.dtype.str}
    if is_dataclass(obj):
        return {"_class": type(obj).__name__, **{f.name: getattr(obj, f.name) for f in fields(obj)}}
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(type(obj))


def _dump(obj) -> bytes:
    return json.dumps(obj, default=_pack, allow_nan=False, separators=(",", ":")).encode()


@dataclass
class Skill:
    slots: list[int]
    w: np.ndarray
    reference: np.ndarray | None = None


@dataclass
class Model:
    policy: str
    rings: list[str | None]
    matrices: list[np.ndarray | None]
    skills: list[Skill]
    active: int = -1
    version: int = 0

    @classmethod
    def initial(cls, policy: str) -> Model:
        if policy not in POLICIES:
            raise ValueError(policy)
        modes = ["r45"] if policy == "lookup" else list(PALETTE) if policy in ("fixed", "pool") else ["minus"]
        return cls(policy, modes, [rotation(mode) for mode in modes], [])

    def _set_slot(self, slot: int, mode: str | None) -> None:
        """Allocate or release a physical orthogonal matrix, keeping route indices stable."""
        matrix = rotation(mode) if mode is not None else None
        if slot == len(self.rings):
            self.rings.append(mode)
            self.matrices.append(matrix)
        else:
            self.rings[slot] = mode
            self.matrices[slot] = matrix

    def slots(self) -> list[int]:
        return [i for i, mode in enumerate(self.rings) if mode is not None]

    def awake(self) -> set[int]:
        if self.policy == "fixed":
            return set(self.slots())
        return set(self.skills[self.active].slots) if self.active >= 0 else set()

    def design(self, x: np.ndarray, slots: list[int], meter: dict | None = None) -> np.ndarray:
        """No raw symbols go around the ring. A lookup head uses only its 2D code."""
        active = self.slots() if self.policy == "fixed" else slots
        states = {slot: _encode(x, self.matrices[slot]) for slot in active}
        if meter is not None:
            meter["rotations"] += len(active)*len(x)*3
        if self.policy == "lookup":
            return np.all(states[slots[0]][:, None, :] == DICTIONARY[None, :, :], axis=2).astype(float)
        return np.column_stack([np.ones(len(x))] + [states[s] for s in slots])

    def score(self, x: np.ndarray, route: int | None = None, meter: dict | None = None) -> np.ndarray:
        route = self.active if route is None else route
        if route < 0:
            return np.zeros(len(x))
        skill = self.skills[route]
        if meter is not None:
            meter["readout_macs"] += len(x)*skill.w.size
        return self.design(x, skill.slots, meter) @ skill.w

    def slack(self, meter: dict | None = None) -> float:
        """Recheck every stored decision against its original positive margin."""
        remaining = []
        for i, skill in enumerate(self.skills):
            if skill.reference is not None:
                f = self.score(WORDS, i, meter)
                remaining.append(np.min(sign(skill.reference)*f - .35*np.abs(skill.reference)))
        return float(min(remaining, default=0.))

    def bytes(self) -> int:
        """Numeric payload, including rotation matrices, lookup centres and saved margins."""
        total = sum(q.nbytes for q in self.matrices if q is not None)
        total += DICTIONARY.nbytes if self.policy == "lookup" else 0
        return total + sum(s.w.nbytes + (0 if s.reference is None else s.reference.nbytes)
                           for s in self.skills)


DICTIONARY = encode(WORDS, "r45")


@dataclass
class Trial:
    op: str
    model: Model
    gram: np.ndarray | None = None
    rhs: np.ndarray | None = None
    design: np.ndarray | None = None
    monitor: np.ndarray | None = None
    safe: bool = True
    attempts: int = 0
    projected: int = 0
    accepted: int = 0
    length: float = 0.

    def prepare(self, x: np.ndarray, meter: dict) -> None:
        if not self.safe or self.gram is None:
            return
        self.design = self.model.design(x, self.model.skills[self.model.active].slots, meter)

    def learn(self, y: np.ndarray, meter: dict) -> None:
        """Cumulative ridge, with exact current old-score normals for an in-place edit."""
        if self.design is None:
            return
        x = self.design
        self.design = None
        self.gram += x.T @ x
        self.rhs += x.T @ y
        self.attempts += 1
        meter["solves"] += 1
        k = len(self.rhs)
        meter["gram_macs"] += len(x)*(k*k+k)
        skill = self.model.skills[self.model.active]
        target = np.linalg.solve(self.gram + .1*np.eye(k), self.rhs)
        delta = target - skill.w
        if skill.reference is not None:
            full = self.model.design(WORDS, skill.slots, meter)
            normals = sign(skill.reference)[:, None]*full
            floor = .35*np.abs(skill.reference)
            threatened = normals @ target < floor
            if threatened.any():
                self.projected += 1
                active = normals[threatened]
                meter["pinv"] += 1
                delta -= np.linalg.pinv(active) @ (active @ delta)
            for _ in range(14):
                if (normals @ (skill.w + delta) >= floor-1e-11).all():
                    break
                delta *= .5
            else:
                return
        if not np.isfinite(delta).all():
            self.safe = False
            return
        size = float(np.linalg.norm(delta))
        if size > 1e-10:
            skill.w += delta
            self.accepted += 1
            self.length += size
        self.safe = self.model.slack(meter) >= -1e-10

    def bytes(self) -> int:
        return self.model.bytes() + self.optimizer_bytes() + sum(a.nbytes for a in
            (self.design, self.monitor) if a is not None)

    def optimizer_bytes(self) -> int:
        return sum(a.nbytes for a in (self.gram, self.rhs) if a is not None)


def _new(trial: Model, slots: list[int], op: str) -> Trial:
    k = 8 if trial.policy == "lookup" else 1+2*len(slots)
    trial.active = len(trial.skills)
    trial.skills.append(Skill(slots, np.zeros(k)))
    return Trial(op, trial, np.zeros((k, k)), np.zeros(k))


def alternatives(base: Model, meter: dict) -> list[Trial]:
    """Build a full candidate menu before observing the first example of this phase."""
    choices = []
    for i, skill in enumerate(base.skills):
        trial = copy.deepcopy(base)
        trial.active = i
        if i == base.active:
            k = skill.w.size
            choices.append(Trial("edit", trial, np.zeros((k, k)), np.zeros(k)))
        else:
            choices.append(Trial("reuse" if set(skill.slots) <= base.awake() else "wake", trial))
    available = base.slots()
    for n in range(1, len(available)+1):
        for ids in itertools.combinations(available, n):
            choices.append(_new(copy.deepcopy(base), list(ids), "readout"))
    if base.policy in ("small", "elastic", "angles") and len(available) == 1:
        palette = PALETTE + (("r45", "r60", "r75") if base.policy == "angles" else ())
        for mode in palette:
            if mode in base.rings:
                continue
            trial = copy.deepcopy(base)
            trial._set_slot(available[0], mode)
            for skill in trial.skills:
                matrix = trial.design(WORDS, skill.slots, meter)
                skill.w = np.linalg.lstsq(matrix, skill.reference, rcond=1e-12)[0]
                meter["solves"] += 1
            candidate = _new(trial, available, "retune")
            candidate.safe = trial.slack(meter) >= -1e-10
            choices.append(candidate)
            if base.policy == "elastic":
                expanded = copy.deepcopy(base)
                idx = expanded.rings.index(None) if None in expanded.rings else len(expanded.rings)
                expanded._set_slot(idx, mode)
                choices.append(_new(expanded, expanded.slots(), "grow"))
    return choices


@dataclass(frozen=True)
class Review:
    """Versioned ablation evidence. Sign-off is procedural, not an identity service."""
    version: int
    slot: int
    signature: str
    checked: int
    slack: float
    passed: bool
    reviewer: str = ""


def _decode(row: dict):
    if "_array" in row:
        return np.asarray(row["_array"], dtype=row["dtype"])
    if "_class" in row:
        kind = row.pop("_class")
        return {c.__name__: c for c in (Model, Skill, Trial, Review)}[kind](**row)
    return row


class Relay:
    """One sequential learner. All issued predictions must settle before publication."""

    def __init__(self, policy: str = "elastic") -> None:
        self.model = Model.initial(policy)
        self.review: Review | None = None
        self.trials: list[Trial] = []
        self.stage = "idle"
        self.window = 0
        self.meter = {}
        self.baseline = None
        self.pending = None
        self.snapshot = None

    def checkpoint(self) -> bytes:
        """Durable JSON including the optimizer, transaction stage and pending predictions."""
        return _dump(dict(schema=1, state=self.__dict__))

    @classmethod
    def restore(cls, blob: bytes) -> Relay:
        """Restore a local checkpoint written by this class, including unsettled feedback."""
        data = json.loads(blob, object_hook=_decode)
        if data["schema"] != 1:
            raise ValueError("Unknown checkpoint version")
        relay = cls()
        relay.__dict__.update(data["state"])
        relay._unchanged()
        return relay

    def _unchanged(self) -> None:
        if self.snapshot is not None and _dump(self.model).decode() != self.snapshot:
            raise RuntimeError("Live model changed during a shadow transaction")

    def begin(self) -> None:
        if self.stage != "idle":
            raise RuntimeError("Previous transaction is still open")
        self.review = None
        self.snapshot = _dump(self.model).decode()
        self.meter = dict(rotations=0, readout_macs=0, gram_macs=0, solves=0, pinv=0,
                          peak=0, shadow_peak=0, live_rotations=0, teach=0, monitor=0,
                          rollback_bytes=len(self.snapshot))
        self.window = 0
        self.trials = alternatives(self.model, self.meter)
        self.meter["optimizer_bytes"] = sum(c.optimizer_bytes() for c in self.trials)
        self.stage = "predict"
        self._peak()

    def _peak(self) -> None:
        arrays = sum(a.nbytes for a in (self.pending, self.baseline) if a is not None)
        shadow = sum(c.bytes() for c in self.trials)
        used = self.model.bytes() + shadow + arrays + len(self.snapshot)
        self.meter["shadow_peak"] = max(self.meter["shadow_peak"], shadow)
        self.meter["peak"] = max(self.meter["peak"], used)

    def predict(self, words: np.ndarray) -> np.ndarray:
        """Commit 16 online answers and prepare features without reading labels."""
        if self.stage != "predict":
            raise RuntimeError("Need previous feedback or a new phase")
        self._unchanged()
        x = _validate(words, (16, 3))
        before = self.meter["rotations"]
        self.pending = sign(self.model.score(x, meter=self.meter))
        self.meter["live_rotations"] += self.meter["rotations"] - before
        for branch in self.trials:
            branch.prepare(x, self.meter)
        self.stage = "feedback"
        self._peak()
        return self.pending.copy()

    def feedback(self, answers: np.ndarray) -> None:
        if self.stage != "feedback":
            raise RuntimeError("No committed predictions awaiting teaching")
        y = _validate(answers, (16,))
        for branch in self.trials:
            branch.learn(y, self.meter)
        self.meter["teach"] += len(y)
        self.pending = None
        self.window += 1
        self.stage = "monitor" if self.window == 4 else "predict"

    def inspect(self, words: np.ndarray) -> None:
        """Commit all panel predictions before receiving the 64 monitoring answers."""
        if self.stage != "monitor":
            raise RuntimeError("Four teaching windows required")
        x = _validate(words, (64, 3))
        if not np.all(np.all(x[:, None, :] == WORDS[None, :, :], axis=2).sum(axis=0) == 8):
            raise ValueError("Each of the eight words must appear exactly eight times")
        self._unchanged()
        self.baseline = sign(self.model.score(x, meter=self.meter))
        for trial in self.trials:
            if trial.safe:
                trial.monitor = sign(trial.model.score(x, meter=self.meter))
        self.stage = "decide"
        self._peak()

    def decide(self, answers: np.ndarray) -> dict:
        if self.stage != "decide":
            raise RuntimeError("No unseen panel predictions to settle")
        self._unchanged()
        y = _validate(answers, (64,))
        self.meter["monitor"] += len(y)
        baseline = float((self.baseline == y).mean())
        candidates, details = [], []
        for j, trial in enumerate(self.trials):
            if trial.safe:
                trial.safe = trial.model.slack(self.meter) >= -1e-10
                if trial.gram is not None:
                    margins = trial.model.score(WORDS, meter=self.meter)
                    trial.safe &= bool(trial.accepted and (np.abs(margins) > 1e-7).all())
            score = float((trial.monitor == y).mean()) if trial.monitor is not None else None
            row = dict(op=trial.op, safe=trial.safe, score=score, attempts=trial.attempts,
                       projected=trial.projected, accepted=trial.accepted, length=trial.length,
                       modes=trial.model.rings.copy(), slots=trial.model.skills[trial.model.active].slots)
            details.append(row)
            if trial.safe:
                candidates.append(j)
        best_small = max([baseline] + [details[j]["score"] for j in candidates
                                      if self.trials[j].op != "grow"])
        viable = [j for j in candidates if details[j]["score"] >= .875 and
                  details[j]["score"] >= (best_small if self.trials[j].op == "grow" else baseline)+.125]
        old = self.model.awake()
        published = "continue" if baseline >= .875 else "frozen"
        winner = None
        if viable:
            winner = min(viable, key=lambda j: (-details[j]["score"], RANK.index(self.trials[j].op),
                                                self.trials[j].model.bytes(), j))
            candidate = self.trials[winner]
            new = candidate.model
            skill = new.skills[new.active]
            if skill.reference is None:
                skill.reference = new.score(WORDS, meter=self.meter)
            if new.slack(self.meter) < -1e-10:
                raise RuntimeError("Failed final protection check")
            self._peak()
            new.version += 1
            published = candidate.op
            self.model = new
        report = dict(op=published, winner=winner, baseline=baseline, best_small=best_small,
                      sleep=sorted(old-self.model.awake()), activated=sorted(self.model.awake()-old),
                      candidates=details, meter=self.meter.copy(), states=len(self.model.slots()),
                      active=len(self.model.awake()), bytes=self.model.bytes(), heads=len(self.model.skills),
                      readout_params=sum(s.w.size for s in self.model.skills),
                      active_params=self.model.skills[self.model.active].w.size if self.model.active >= 0 else 0,
                      protection_bytes=sum(s.reference.nbytes for s in self.model.skills))
        self._finish()
        return report

    def _finish(self) -> None:
        self.trials = []
        self.snapshot = self.pending = self.baseline = None
        self.stage = "idle"

    def abort(self) -> None:
        """Drop all pending mutations and restore the complete serving snapshot."""
        if self.snapshot is None:
            raise RuntimeError("No pending transaction")
        self.model = json.loads(self.snapshot, object_hook=_decode)
        self._finish()

    def _ablation(self, slot: int, meter: dict) -> tuple[Model, Review]:
        if self.stage != "idle" or slot not in self.model.slots() or slot in self.model.awake():
            raise ValueError("Only a dormant ring outside an update can be retired")
        if len(self.model.slots()) < 2 or self.model.policy == "lookup":
            raise ValueError("Cannot release the last ring")
        candidate = copy.deepcopy(self.model)
        candidate._set_slot(slot, None)
        for skill in candidate.skills:
            if slot in skill.slots:
                i = skill.slots.index(slot)
                skill.w = np.delete(skill.w, (2*i+1, 2*i+2))
                skill.slots.remove(slot)
        slack = candidate.slack(meter)
        evidence = Review(self.model.version, slot, _dump(self.model).decode(),
                          8*len(self.model.skills), slack, bool(self.model.skills and slack >= -1e-10))
        return candidate, evidence

    def propose_close(self, slot: int) -> Review:
        """Run the actual all-skill no-ring intervention. Failing evidence cannot authorize release."""
        _, self.review = self._ablation(slot, self.meter)
        return self.review

    def approve(self, evidence: Review, reviewer: str) -> Review:
        """Require the submitted evidence to be current and recheck it before sign-off."""
        if not reviewer.strip() or evidence != self.review or evidence.reviewer or not evidence.passed:
            raise ValueError("Missing, failed or stale ablation review")
        _, fresh = self._ablation(evidence.slot, self.meter)
        if fresh != evidence:
            raise ValueError("Serving state changed")
        self.review = Review(**{**evidence.__dict__, "reviewer": reviewer})
        return self.review

    def release(self, signed: Review) -> None:
        """Atomically retire a ring only on matching signed, still-valid ablation evidence."""
        if signed != self.review or not signed.reviewer or not signed.passed:
            raise ValueError("Review not signed or already obsolete")
        candidate, fresh = self._ablation(signed.slot, self.meter)
        if fresh != Review(**{**signed.__dict__, "reviewer": ""}):
            raise ValueError("Ablation recheck failed")
        candidate.version += 1
        self.model = candidate
        self.review = None
