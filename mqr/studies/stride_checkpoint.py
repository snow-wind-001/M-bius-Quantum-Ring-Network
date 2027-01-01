"""E11. Rebuild a student at settled window boundaries using paid rows only."""
from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from mqr.studies.orbit_student import Orbit
from mqr.studies.relay_student import Query
from mqr.studies.stride_student import ARMS, Student, key

MAGIC = b"E11-paid-windows-v1\n"


def _require(condition: bool, detail: str) -> None:
    if not condition:
        raise ValueError("Invalid E11 checkpoint: "+detail)


def _json(x: object) -> bytes:
    return json.dumps(x, separators=(",", ":"), allow_nan=False, sort_keys=True).encode()


def _rows(x: np.ndarray, allowed: tuple[int, ...]) -> np.ndarray:
    a = np.asarray(x)
    _require(a.ndim == 1 and len(a) in allowed and (not len(a) or a.dtype.kind in "iu")
             and np.all((a >= 0) & (a < 32)) and (not len(a) or a[0] < a[1]), "row indices")
    return a.astype(int)


def receipt(body: str, q: Query, bits: np.ndarray, lottery: np.ndarray, actions: np.ndarray,
            requested: np.ndarray, correct: list[bool]) -> dict:
    """Snapshot one settled offer. Neither unpaid features nor unpaid actions are copied."""
    draw, ids = _rows(lottery, (2,)), _rows(requested, (0, 2))
    _require(not len(ids) or np.array_equal(ids, draw), "purchased rows differ from lottery")
    _require(isinstance(correct, list) and len(correct) == len(ids)
             and all(type(x) is bool for x in correct), "verdicts")
    _require(isinstance(bits, np.ndarray) and bits.shape == (32, 5, 4) and bits.dtype.kind in "if"
             and isinstance(actions, np.ndarray) and actions.shape == (32,) and actions.dtype.kind in "if"
             and np.all(np.abs(bits[ids]) == 1) and np.all(np.abs(actions[ids]) == 1), "paid signs")
    _require(key(body) is not None and isinstance(q, Query) and q.cue.ndim == 1
             and q.cue.dtype.kind == "f" and np.isclose(np.linalg.norm(q.cue), 1)
             and abs(q.bias) < 1 and np.isfinite(q.scale) and q.scale > 0, "question")
    cue = base64.b64encode(q.cue.astype("<f8").tobytes()).decode("ascii")
    return dict(body=body, query=[cue, float(q.bias), float(q.scale)], lottery=draw.tolist(),
                requested=ids.tolist(), bits=bits[ids].astype(int).tolist(),
                actions=actions[ids].astype(int).tolist(), correct=correct.copy())


def _identity(parent: Orbit, digest: str) -> str:
    _require(type(digest) is str and len(digest) == 64
             and all(c in "0123456789abcdef" for c in digest), "parent file digest")
    _require(isinstance(parent, Orbit) and parent.folded and not parent.busy
             and parent.stored == {0, 1, 2}, "parent")
    parent.check()
    root = parent.source
    h = hashlib.sha256(_json([digest, parent.mode, parent.aliases, parent.codes,
                              sorted(parent.awake), root.seed, root.aliases]))
    for a in (parent.c, root.c, root.book.c, root.book.base.w):
        h.update(a.astype("<f8", copy=False).tobytes())
    return h.hexdigest()


def _state(s: Student) -> dict:
    """Discrete consistency checks. Refit floating-point matrices on restore."""
    _require(s.pending is None, "an action awaits feedback")
    s.check()
    decisions = [[list(pair), {k: v for k, v in d.items() if k not in ("drift", "step")}]
                 for pair, d in s.ledger.items()]
    attempts = [[list(pair), t.j, t.n, t.code, t.local, bool(t.stop), t.correct, t.frozen, t.other,
                 t.corr.tolist()] for pair, t in s.attempts.items()]
    return dict(codes=s.codes, stored=sorted(s.stored), awake=sorted(s.awake), paid=s.paid,
                bindings=[[list(k), v] for k, v in s.bindings.items()], decisions=decisions,
                attempts=attempts, counts=s.counts.tolist())


def _encode(student: Student, parent_digest: str, receipts: list[dict]) -> bytes:
    prompts, indexes, steps = [], {}, []
    for item in receipts:
        _require(set(item) == {"body", "query", "lottery", "requested", "bits", "actions", "correct"},
                 "unknown receipt fields")
        name = (item["body"], *item["query"])
        if name not in indexes:
            indexes[name] = len(prompts)
            prompts.append(name)
        steps.append([indexes[name], item["lottery"], item["requested"], item["bits"],
                      item["actions"], item["correct"]])
    body = _json(dict(root=parent_digest, parent=_identity(student.parent, parent_digest),
                      mode=student.mode, prompts=prompts, steps=steps, state=_state(student)))
    return MAGIC+hashlib.sha256(body).digest()+body


def _body(blob: bytes) -> bytes:
    _require(isinstance(blob, bytes) and blob.startswith(MAGIC), "version")
    n = len(MAGIC)
    body = blob[n+32:]
    _require(hashlib.sha256(body).digest() == blob[n:n+32], "checksum")
    return body


def load(payload: bytes, parent: Orbit, parent_digest: str) -> tuple[Student, list[dict]]:
    """Replay commitments with dummy unpaid rows, verifying actions and published state."""
    try:
        data = json.loads(_body(payload))
        _require(data["root"] == parent_digest and data["parent"] == _identity(parent, parent_digest),
                 "wrong E10 parent")
        _require(data["mode"] in ARMS and len(data["steps"]) <= 45*12, "policy or stream size")
        student = Student(parent, data["mode"])
        dtype = parent.source.book.base.keys[0].dtype
        qs = []
        for text, cue, bias, scale in data["prompts"]:
            v = np.frombuffer(base64.b64decode(cue, validate=True), dtype="<f8").astype(dtype)
            qs.append((text, Query(v, bias, scale)))
        records = []
        for k, lottery, req, bits, actions, correct in data["steps"]:
            _require(type(k) is int and 0 <= k < len(qs), "question reference")
            text, q = qs[k]
            ids = _rows(req, (0, 2))
            draw = _rows(lottery, (2,))
            window = np.ones((32, 5, 4), dtype=int)
            if len(ids):
                raw = np.asarray(bits)
                _require(raw.shape == (len(ids), 5, 4) and raw.dtype.kind == "i"
                         and np.all(np.abs(raw) == 1), "purchased predictions")
                window[ids] = raw
            else:
                _require(bits == [], "unpaid observations")
            a, bought = student.offer(window, text, q, draw)
            _require(np.array_equal(ids, bought) and a[bought].tolist() == actions,
                     "committed actions or purchase mask")
            student.feedback(correct)
            records.append(receipt(text, q, window, draw, a, bought, correct))
        _require(_encode(student, parent_digest, records) == payload, "non-replayable state or ledger")
        return student, records
    except (KeyError, TypeError, IndexError, OverflowError, AttributeError, RuntimeError,
            ArithmeticError, np.linalg.LinAlgError) as exc:
        raise ValueError("Invalid E11 checkpoint data") from exc


def dump(student: Student, parent_digest: str, receipts: list[dict]) -> bytes:
    """Accept unfinished questions but reject outstanding verdicts or unexplained state."""
    _require(isinstance(student, Student) and student.pending is None
             and isinstance(receipts, list), "unsettled window or unknown ledger")
    payload = _encode(student, parent_digest, receipts)
    replay, _ = load(payload, student.parent, parent_digest)
    _require(np.array_equal(student.c, replay.c) and
             np.allclose(student.w, replay.w, rtol=0., atol=1e-8), "published mapping")
    for pair, decision in student.ledger.items():
        _require(all(abs(decision[k]-replay.ledger[pair][k]) <= 1.e-8 for k in ("step", "drift")),
                 "projection report")
    for pair, t in student.attempts.items():
        other = replay.attempts[pair]
        _require(len(other.prompts) == len(t.prompts)
                 and all(np.array_equal(a.cue, b.cue) and a.bias == b.bias and a.scale == b.scale
                         for a, b in zip(t.prompts, other.prompts))
                 and np.array_equal(t.log_prior, other.log_prior)
                 and t.confidence == other.confidence, "unfinished posterior")
    return payload


def write(path: Path, blob: bytes) -> None:
    """Install a complete new .e11 file atomically. Never replace an existing path."""
    _body(blob)
    path = Path(path)
    if path.suffix != ".e11" or not path.parent.is_dir() or path.is_symlink() or path.exists():
        raise ValueError("Choose a new .e11 file in an existing directory")
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(blob)
            f.flush()
            os.fsync(f.fileno())
            os.link(temp, path)
        finally:
            temp.unlink(missing_ok=True)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
