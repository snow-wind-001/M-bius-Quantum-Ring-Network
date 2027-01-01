"""External teacher protocol. No problem IDs, oracle, labels or task list in inference."""
from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from mqr.go import GoBoard
from mqr.studies.bridge_board import CANDIDATES
from mqr.studies.compose_checkpoint import dump, load
from mqr.studies.compose_portable import Portable, Reserve
from mqr.studies.compose_student import Student, design, sign, snapshot_query
from mqr.studies.relay_student import Query, phase_states


def resume(payload: bytes, version: str, *, review_conflicts: bool = False) -> Portable:
    """Restore all checked fields and continue with the E7 promotion policy."""
    return load(payload, version, student_type=Reserve if review_conflicts else Portable)


def persist(student: Student, version: str, path: Path) -> int:
    """Validate before atomically replacing a dedicated live checkpoint."""
    blob = dump(student, version)
    if path.suffix != '.e7':
        raise ValueError('Writable checkpoints use the .e7 suffix')
    if path.exists() or path.is_symlink():
        if path.is_symlink() or not path.is_file():
            raise ValueError('Invalid output target')
        load(path.read_bytes(), version)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(blob)
            f.flush()
            os.fsync(f.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    return len(blob)


def observe_moves(event: np.ndarray, histories: list, gates: tuple) -> dict:
    """Replay legal even-length, stone-only histories with two legal continuation points."""
    moves = np.asarray(histories)
    if (moves.ndim != 2 or moves.dtype.kind not in 'iu' or not 1 <= len(moves) <= 16
            or moves.shape[1] < 4 or moves.shape[1] % 2 or np.any((moves < 0) | (moves >= 100))):
        raise ValueError('Use 1 to 16 equally long, even histories of at least four points, 0..99')
    for row in moves:
        b = GoBoard(10)
        for p in row:
            if not b.is_legal(int(p)):
                raise ValueError('Illegal history')
            b.play(int(p))
        for p in CANDIDATES:
            if not b.is_legal(p):
                raise ValueError('Both answer points must be legal')
    return phase_states(event[np.arange(moves.shape[1]) % 2, moves], gates)


class Coach:
    """One live student. Interactive lessons admit feedback only for requested actions."""

    def __init__(self, student: Portable, event: np.ndarray, version: str):
        if (event.shape != (2, 100, student.width) or student.work is not None
                or not np.isfinite(event).all()):
            raise ValueError('Incompatible encoder or unfinished lesson')
        self.student, self.event, self.version = student, event.copy(), version
        self.trial = None
        self.pending = None

    def begin(self) -> None:
        if self.trial is not None:
            raise RuntimeError('Finish the current lesson first')
        self.trial = deepcopy(self.student)
        self.trial.begin()

    def action(self, histories: list, q: Query, *, teach: bool = False) -> tuple:
        """Return the scores whose signs are committed, plus the requested row indices."""
        s = self.trial if teach else self.student
        if teach and (s is None or self.pending is not None or len(histories) != 16
                      or len(s.work['history']) >= 8):
            raise RuntimeError('Open lesson, no pending requests and one 16-row window required')
        keys = s.keys
        if teach and not keys and s.work['bank']:
            keys = [s.work['bank'][0][0].cue]
        q = snapshot_query(q, keys)
        states = observe_moves(self.event, histories, s.search.gates)
        x = design(states[s.search.selected])
        if not teach:
            return s.score(x, q), []
        current = s.work['shadow']
        margins = s.score(x, q) if current is None else s._predict(x, current, q)
        mask = s.request(states)
        self.pending = (states, q, sign(margins), mask)
        return margins, np.flatnonzero(mask).tolist()

    def feedback(self, rewards: list) -> dict:
        """Consume one Boolean correctness bit per requested row, in displayed order."""
        if self.pending is None:
            raise RuntimeError('No action awaits feedback')
        states, q, choice, mask = self.pending
        if (not isinstance(rewards, list) or len(rewards) != int(mask.sum())
                or not all(type(v) is bool for v in rewards)):
            raise ValueError('Exactly one true/false per request required')
        y = np.zeros(16, dtype=int)
        y[mask] = np.where(rewards, choice[mask], -choice[mask])
        self.trial.observe(states, q, y, choice)
        self.pending = None
        return dict(paid=len(rewards), total=self.trial.paid+self.trial.follow_paid,
                    candidate=self.trial.work['shadow'].kind)

    def publish(self, path: Path) -> dict:
        if self.trial is None or self.pending is not None:
            raise RuntimeError('Need a fully settled lesson')
        candidate = deepcopy(self.trial)
        report = candidate.publish()
        size = persist(candidate, self.version, path)
        self.student, self.trial = candidate, None
        return dict(operation=report['operation'], labels=report['labels'], checkpoint_bytes=size,
                    slots=len(candidate.rules), total=candidate.paid+candidate.follow_paid)
