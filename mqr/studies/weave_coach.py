"""Single-action external E9 lessons. Keep serving the last durable boundary."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import os
from pathlib import Path
from secrets import token_hex
from tempfile import NamedTemporaryFile
from typing import Callable

import numpy as np

from mqr.studies.compose_coach import observe_moves
from mqr.studies.compose_student import snapshot_query
from mqr.studies.factor_checkpoint import load as load_book
from mqr.studies.relay_student import Query
from mqr.studies.weave_checkpoint import dump, load
from mqr.studies.weave_student import Lesson, Memory
from mqr.studies.weave_named import Named, NamedLesson

POLICIES = ("watch", "active", "moment", "banks")


def _mode(memory: Memory) -> str:
    return 'banks' if isinstance(memory, Named) else memory.mode


def resume(payload: bytes, version: str, *, base: bool = False,
           mode: str | None = None, seed: int | None = None) -> Memory:
    """Import E8 as a new E9 study or preserve policy and RNG on an E9 restart."""
    if seed is not None and (type(seed) is not int or seed < 0):
        raise ValueError("Use a nonnegative integer seed")
    if base:
        if mode is not None and mode not in POLICIES:
            raise ValueError("Select watch, active, moment or banks for a new study")
        book = load_book(payload, version)
        if mode == "banks":
            return Named(book, seed=9801 if seed is None else seed)
        return Memory(book, mode=mode if mode is not None else "watch",
                      seed=9801 if seed is None else seed, capacity=32)
    memory = load(payload, version)
    if ((mode is not None and _mode(memory) != mode)
            or (seed is not None and memory.seed != seed)):
        raise ValueError("Keep the stored seed and policy when continuing E9")
    return memory


def _verify_file(path: Path, previous: bytes | None) -> None:
    if path.suffix != ".e9" or path.is_symlink() or not path.parent.is_dir():
        raise ValueError("Use a regular .e9 file in an existing directory")
    if previous is None:
        if path.exists():
            raise ValueError("Choose a new output file")
    elif not path.is_file() or hashlib.sha256(path.read_bytes()).digest() != previous:
        raise ValueError("Previous publication removed or modified externally")


def _install(path: Path, blob: bytes, previous: bytes | None) -> None:
    """Create once, then replace only this session's own unmodified output."""
    _verify_file(path, previous)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(blob)
            f.flush()
            os.fsync(f.fileno())
            if previous is None:
                os.link(tmp, path)
            else:
                _verify_file(path, previous)
                os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def _sync_directory(path: Path) -> None:
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class Coach:
    """Serve immutable old bindings while an isolated six-window lesson is open."""

    def __init__(self, memory: Memory, event: np.ndarray, version: str, *,
                 capacity: int | None = None):
        if (not isinstance(version, str) or not version or not isinstance(event, np.ndarray)
                or event.shape != (2, 100, memory.book.base.width) or event.dtype.kind != "f"
                or not np.isfinite(event).all()):
            raise ValueError("Invalid event table or feature version")
        self.memory = deepcopy(memory)
        self.event = event.copy()
        self.version = version
        self.initial_capacity = memory.capacity
        self.trial: Lesson | None = None
        self._commitment: str | None = None
        self._output: Path | None = None
        self._previous: bytes | None = None
        self._unsynced = False
        if capacity is not None:
            if type(capacity) is not int or not memory.capacity <= capacity <= 128:
                raise ValueError("Capacity can only increase, up to 128 pairs")
            if capacity > memory.capacity and 2*capacity-len(memory.c) > self._free_rank():
                raise ValueError("Insufficient independent cue coordinates")
            self.memory.capacity = capacity
        dump(self.memory, version)

    def _free_rank(self) -> int:
        keys = self.memory.c
        return keys.shape[1] - (int(np.linalg.matrix_rank(keys)) if len(keys) else 0)

    @staticmethod
    def _total(m: Memory) -> int:
        return m.book.base.paid + m.book.base.follow_paid + m.book.paid + m.paid

    def status(self) -> dict:
        """Committed billing, remaining coordinates and separate uncommitted costs."""
        m, trial = self.memory, self.trial
        free, pairs = self._free_rank(), len(m.c)//2
        return dict(mode=_mode(m), seed=m.seed, capacity_before=self.initial_capacity,
                    capacity=m.capacity, keys=len(m.c), pairs=pairs, rank_left=free,
                    available=min(m.capacity-pairs, free//2), lessons=len(m.receipts),
                    base_primary=m.book.base.paid, base_follow=m.book.base.follow_paid,
                    factor_primary=m.book.paid, primary=m.paid, total=self._total(m),
                    lesson="open" if trial is not None else "idle",
                    settled=len(trial.rows) if trial else 0, sync_pending=self._unsynced,
                    pending=trial is not None and trial.pending is not None,
                    commitment=self.commitment,
                    trial_paid=trial.student.paid-m.paid if trial else 0)

    @property
    def commitment(self) -> str | None:
        """Opaque reference for teachers that correlate asynchronous action receipts."""
        return self._commitment

    def begin(self) -> dict:
        """Start on a copy, with the next RNG position from the committed ledger."""
        if self.trial is not None:
            raise RuntimeError("Settle and publish the open lesson first")
        if self.status()["available"] < 1:
            raise RuntimeError("No room for another pair of cues")
        cls = NamedLesson if isinstance(self.memory, Named) else Lesson
        self.trial = cls(deepcopy(self.memory))
        return self.status()

    def action(self, histories: list, q: Query, *, teach: bool = False, text: str = "",
               verify: Callable[[np.ndarray], None] | None = None) -> tuple[np.ndarray, list[int]]:
        """Predict from the serving snapshot or commit 16 choices after vocabulary checks."""
        lesson = self.trial
        if teach and (lesson is None or lesson.pending is not None or lesson.result is not None
                      or len(histories) != 16):
            raise RuntimeError("Need a fresh 16-row window in an open lesson")
        base = self.memory.book.base
        q = snapshot_query(q, base.keys)
        gate = base.search.selected
        state = observe_moves(self.event, histories, (gate,))[gate]
        if not teach:
            scores = (self.memory.response(state, q, text) if isinstance(self.memory, Named)
                      else self.memory.score(state, q))
            if verify is not None:
                verify(scores.copy())
            return scores, []
        if lesson.first is not None:
            first = lesson.first
            if len(lesson.rows) < 5:
                if (not np.array_equal(first.cue, q.cue) or first.bias != q.bias
                        or first.scale != q.scale):
                    raise ValueError("Repeat the identical question for the first five windows")
            elif np.linalg.norm(first.cue-q.cue) < 1e-6:
                raise ValueError("Use a new paraphrase for the final window")
        # Isolate RNG advances, even when a vocabulary check raises after sampling.
        candidate = deepcopy(lesson)
        student = candidate.student
        if student.original(q) or np.any(np.linalg.norm(student.c[:, 1:]-q.cue, axis=1) < 1e-6):
            raise ValueError("This wording already has a protected binding. Use predict")
        ids = student.indices(state)
        scores, mask = (candidate.offer(ids, q, text) if isinstance(candidate, NamedLesson)
                        else candidate.action(ids, q))
        if verify is not None:
            verify(scores.copy())
        self.trial, self._commitment = candidate, token_hex(16)
        return scores, np.flatnonzero(mask).tolist()

    def feedback(self, correct: list[bool], *, commitment: str | None = None) -> dict:
        """Consume exactly one Boolean per requested action, including the empty list."""
        if self.trial is None or self.trial.pending is None:
            raise RuntimeError("No outstanding commitment")
        if commitment is not None and commitment != self.commitment:
            raise ValueError("Feedback does not match the outstanding commitment")
        candidate = deepcopy(self.trial)
        row = candidate.feedback(correct)
        self.trial, self._commitment = candidate, None
        return dict(window=len(candidate.rows), paid=row["n"], correct=row["hits"],
                    trial_paid=candidate.student.paid-self.memory.paid,
                    total=self._total(candidate.student), ready=candidate.result is not None)

    def publish(self, path: Path) -> dict:
        """Durably settle all six windows, retaining paid evidence even on a freeze."""
        trial = self.trial
        if trial is None or trial.pending is not None or trial.result is None or len(trial.rows) != 6:
            raise RuntimeError("Complete six windows first")
        path = path.absolute()
        if self._output is not None and path != self._output:
            raise ValueError("Keep one dedicated output for this session")
        d = trial.result
        if (trial.student.paid != self.memory.paid+d["paid"]
                or sum(r["n"] for r in trial.rows) != d["paid"]):
            raise RuntimeError("Payment receipt mismatch")
        blob = dump(trial.student, self.version)
        digest = hashlib.sha256(blob).digest()
        if self._unsynced:
            _verify_file(path, self._previous)
            if digest != self._previous:
                raise RuntimeError("Trial changed during pending directory sync")
        else:
            _install(path, blob, self._previous)
            self._output, self._previous, self._unsynced = path, digest, True
        # If the directory sync fails, retry this step without another write or payment.
        _sync_directory(path)
        self.memory, self.trial, self._unsynced = trial.student, None, False
        return dict(self.status(), operation=d["action"], labels=d["paid"],
                    policy_event=d.get("operation"), bank=d.get("destination"), banks=d.get("banks"),
                    validation_hits=d["hits"], fit_errors=d["errors"], reset=d["reset"],
                    drift=d["drift"], step=d["step"], checkpoint_bytes=len(blob))
