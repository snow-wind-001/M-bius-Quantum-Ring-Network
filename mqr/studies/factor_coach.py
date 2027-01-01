"""Single-action E8 teaching. The serving Book changes only at durable publication."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Callable

import numpy as np

from mqr.studies.compose_coach import observe_moves, resume as resume_base
from mqr.studies.compose_student import snapshot_query
from mqr.studies.factor_checkpoint import dump, load
from mqr.studies.factor_student import Book, Lesson
from mqr.studies.relay_student import Query


def resume(payload: bytes, version: str, *, base_version: str | None = None) -> Book:
    """Open E8 or import a verified E7 base with an initially empty composition map."""
    if base_version is None:
        return load(payload, version)
    base = resume_base(payload, base_version)
    return Book(base, capacity=min(20, (len(base.keys[0])+1)//2))


def _write(path: Path, blob: bytes, previous: bytes | None) -> None:
    """Create without overwriting, then update only this session's last publication."""
    if path.suffix != ".e8" or path.is_symlink():
        raise ValueError("Choose a new regular .e8 checkpoint")
    if previous is None:
        if path.exists():
            raise ValueError("Output already exists")
    elif not path.is_file() or hashlib.sha256(path.read_bytes()).digest() != previous:
        raise ValueError("The previous checkpoint was removed or modified externally")
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(blob)
            f.flush()
            os.fsync(f.fileno())
            if previous is None:
                os.link(tmp, path)
            else:
                os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def _sync_directory(path: Path) -> None:
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


class Coach:
    """A frozen serving snapshot and at most one isolated four-window lesson."""

    def __init__(self, book: Book, event: np.ndarray, version: str, *,
                 capacity: int | None = None, seed: int = 8801):
        if (not isinstance(version, str) or not version or type(seed) is not int or seed < 0
                or event.shape != (2, 100, book.base.width) or event.dtype.kind != "f"
                or not np.isfinite(event).all()):
            raise ValueError("Invalid feature version, seed or event table")
        self.book = deepcopy(book)
        self.event = event.copy()
        self.version = version
        self.seed = seed
        self.initial_capacity = book.capacity
        self.trial: Lesson | None = None
        self._output: Path | None = None
        self._previous: bytes | None = None
        if capacity is not None:
            if type(capacity) is not int or capacity < book.capacity:
                raise ValueError("Capacity can only increase")
            if capacity > book.capacity:
                if 2*capacity-len(book.ids) > self._free_rank():
                    raise ValueError("Insufficient independent coordinates for the requested capacity")
                if any(row["action"] == "capacity" for row in book.receipts):
                    raise ValueError("Cannot rewrite a historical capacity refusal")
                self.book.capacity = capacity
        # Check the complete imported ledger before accepting any teacher requests.
        dump(self.book, self.version)

    def _free_rank(self) -> int:
        c = self.book.c
        return c.shape[1]-(int(np.linalg.matrix_rank(c)) if len(c) else 0)

    def _total(self, book: Book) -> int:
        return book.base.paid+book.base.follow_paid+book.paid

    def status(self) -> dict:
        """Report committed capacity, the trial's unsettled position and charged totals."""
        b, trial = self.book, self.trial
        room = self._free_rank()
        return dict(mode=b.mode, capacity_before=self.initial_capacity, capacity=b.capacity,
                    pairs=len(b.ids)//2, keys=len(b.ids), rank_left=room,
                    available=min(b.capacity-len(b.ids)//2, room//2),
                    base_primary=b.base.paid, base_follow=b.base.follow_paid, primary=b.paid,
                    total=self._total(b), lessons=len(b.receipts),
                    lesson="open" if trial is not None else "idle",
                    settled=len(trial.windows) if trial else 0,
                    pending=trial is not None and trial.pending is not None,
                    trial_paid=trial.book.paid-b.paid if trial else 0)

    def begin(self) -> dict:
        if self.trial is not None:
            raise RuntimeError("Finish the current lesson first")
        if self.status()["available"] < 1:
            raise RuntimeError("No room for two more cues. Reopen with a feasible --capacity")
        seed = self.seed+len(self.book.receipts)
        self.trial = Lesson(deepcopy(self.book), seed)
        return dict(self.status(), seed=seed)

    def action(self, histories: list, q: Query, *, teach: bool = False,
               verify: Callable[[np.ndarray], None] | None = None) -> tuple[np.ndarray, list[int]]:
        """Commit 16 scores after optional vocabulary verification, or predict without learning."""
        lesson = self.trial
        if teach and (lesson is None or lesson.pending is not None or len(lesson.windows) >= 4
                      or len(histories) != 16):
            raise RuntimeError("Need one fresh 16-row window in an open lesson")
        q = snapshot_query(q, self.book.base.keys)
        k = self.book.base.search.selected
        state = observe_moves(self.event, histories, (k,))[k]
        if not teach:
            scores = self.book.score(state, q)
            if verify is not None:
                verify(scores.copy())
            return scores, []
        if lesson.query is not None:
            previous = lesson.query
            if len(lesson.windows) < 3:
                if (not np.array_equal(previous.cue, q.cue) or previous.bias != q.bias
                        or previous.scale != q.scale):
                    raise ValueError("Repeat the identical question in windows 1 to 3")
            elif np.linalg.norm(previous.cue-q.cue) < 1e-6:
                raise ValueError("Use a distinct paraphrase for validation")
        # Native rendering can fail after the probe draws random rows. Commit neither
        # the probe nor its RNG state until the caller has verified the scores.
        candidate = deepcopy(lesson)
        scores, mask = candidate.action(state, q)
        if verify is not None:
            verify(scores.copy())
        self.trial = candidate
        return scores, np.flatnonzero(mask).tolist()

    def feedback(self, correct: list[bool]) -> dict:
        """Settle a single commitment. A zero-cost window still consumes an empty list."""
        if self.trial is None or self.trial.pending is None:
            raise RuntimeError("No committed action awaits feedback")
        candidate = deepcopy(self.trial)
        row = candidate.feedback(correct)
        self.trial = candidate
        return dict(window=len(candidate.windows), paid=row["n"], correct=row["hits"],
                    trial_paid=candidate.book.paid-self.book.paid, total=self._total(candidate.book),
                    ready=candidate.result is not None)

    def publish(self, path: Path) -> dict:
        """Persist a complete checked ledger, including any unsuccessful paid lesson."""
        trial = self.trial
        if trial is None or trial.pending is not None or trial.result is None or len(trial.windows) != 4:
            raise RuntimeError("All four windows must be settled before publication")
        path = path.absolute()
        if self._output is not None and path != self._output:
            raise ValueError("Keep one dedicated output path per teaching session")
        if trial.book.paid != self.book.paid+trial.result["n"]:
            raise RuntimeError("Payment mismatch")
        blob = dump(trial.book, self.version)
        _write(path, blob, self._previous)
        # A directory sync can fail after the new path has become visible.
        # Remember our exact bytes so publication can be retried without rebilling.
        self._output, self._previous = path, hashlib.sha256(blob).digest()
        _sync_directory(path)
        self.book, self.trial = trial.book, None
        return dict(self.status(), operation=trial.result["action"], labels=trial.result["n"],
                    validation_hits=trial.result["hits"], drift=trial.result["drift"],
                    checkpoint_bytes=len(blob))
