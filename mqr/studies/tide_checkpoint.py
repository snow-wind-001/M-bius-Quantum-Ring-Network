"""E12. Replay active procurement from visible predictions and paid verdicts only."""
from __future__ import annotations

import base64
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from mqr.studies.compose_student import sign
from mqr.studies.relay_student import Query
from mqr.studies.stride_student import Student
from mqr.studies.tide_filter import MODES
from mqr.studies.tide_student import Learner, names

MAGIC = b"E12-active-windows-v1\n"


def require(ok: bool, why: str) -> None:
    if not ok:
        raise ValueError("Invalid E12 checkpoint: "+why)


def canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def rows(ids: object, required: bool = False) -> np.ndarray:
    x = np.asarray(ids)
    require(x.ndim == 1 and (len(x) == 2 or (not required and not len(x))) and
            (not len(x) or (x.dtype.kind in "iu" and 0 <= x[0] < x[1] < 32)), "row numbers")
    return x.astype(int)


def _pack(x: np.ndarray, shape: tuple) -> str:
    require(isinstance(x, np.ndarray) and x.shape == shape and x.dtype.kind in "if"
            and np.all(np.abs(x) == 1), "committed signs")
    return base64.b64encode(np.packbits(x > 0).tobytes()).decode("ascii")


def _unpack(text: str, shape: tuple) -> np.ndarray:
    storage = np.frombuffer(base64.b64decode(text, validate=True), dtype=np.uint8)
    require(storage.size*8 == np.prod(shape), "bit count")
    return (2*np.unpackbits(storage).astype(int)-1).reshape(shape)


def receipt(body: str, q: Query, bits: np.ndarray, lottery: np.ndarray, actions: np.ndarray,
            requested: np.ndarray, correct: list[bool]) -> dict:
    """All 32 visible predictions participate in selection. Only bought rows have labels."""
    draw, ids = rows(lottery, True), rows(requested)
    require(isinstance(correct, list) and len(correct) == len(ids)
            and all(type(x) is bool for x in correct), "verdicts")
    require(len(names(body)) == 3 and isinstance(q, Query) and isinstance(q.cue, np.ndarray)
            and q.cue.ndim == 1 and q.cue.dtype.kind == "f" and np.isclose(np.linalg.norm(q.cue), 1.)
            and abs(q.bias) < 1 and np.isfinite(q.scale) and q.scale > 0, "question")
    cue = base64.b64encode(q.cue.astype("<f8").tobytes()).decode("ascii")
    return dict(body=body, query=[cue, float(q.bias), float(q.scale)], lottery=draw.tolist(),
                requested=ids.tolist(), bits=_pack(bits, (32, 5, 4)), actions=_pack(actions, (32,)),
                correct=correct.copy())


def _identity(parent: Student, digest: str) -> str:
    require(type(digest) is str and len(digest) == 64
            and all(c in "0123456789abcdef" for c in digest), "parent digest")
    require(isinstance(parent, Student) and parent.pending is None and not parent.attempts
            and parent.stored == set(range(5)) and parent.codes, "parent")
    parent.check()
    raw = sha256(canonical([digest, parent.mode, parent.parent.source.seed, parent.codes,
                            list(parent.bindings.items()), parent.counts.tolist(), parent.paid]))
    raw.update(parent.c.astype("<f8", copy=False).tobytes())
    return raw.hexdigest()


def _state(s: Learner) -> dict:
    require(s.pending is None and (s.trial is None or s.trial.pending is None), "pending verdict")
    require(s.tracker.busy is (s.trial if s.j < 8 else None), "trial owner")
    s.check()
    ledger = [[k, {name: v for name, v in d.items() if name not in ("step", "drift")}]
              for k, d in s.ledger.items()]
    t = s.trial
    active = None if t is None else [t.mode, t.window, int(t.code), int(t.n), bool(t.stop),
                                      t.corr.tolist(), t.which.tolist()]
    evidence = sha256()
    for arr in [s.tracker.fast, s.tracker.mass]+([] if t is None else
               [t.evidence, t.prior, t.p, t.pos, t.neg, np.array([t.confidence])]):
        require(np.isfinite(arr).all(), "nonfinite evidence")
        evidence.update(arr.astype("<f8", copy=False).tobytes())
    return dict(paid=s.paid, ledger=ledger, index=list(s.index.items()), current=s.current,
                j=s.j, hits=s.hits, base_hits=s.base_hits, preferred=s.preferred.tolist(),
                finished=s.tracker.finished, trial=active, evidence=evidence.hexdigest(), offset=s.offset)


def _encode(student: Learner, parent_digest: str, receipts: list[dict]) -> bytes:
    qs, index, steps = [], {}, []
    for item in receipts:
        require(isinstance(item, dict) and set(item) ==
                {"body", "query", "bits", "actions", "lottery", "requested", "correct"},
                "unexpected receipt fields")
        prompt = (item["body"], *item["query"])
        if prompt not in index:
            index[prompt] = len(qs)
            qs.append(prompt)
        steps.append([index[prompt], item["lottery"], item["requested"], item["bits"],
                      item["actions"], item["correct"]])
    data = dict(root=parent_digest, parent=_identity(student.parent, parent_digest),
                mode=student.tracker.mode, prompts=qs, steps=steps, state=_state(student))
    if student.qr_from is not None:
        data['qr_from'] = student.qr_from
    body = canonical(data)
    return MAGIC+sha256(body).digest()+body


def _body(payload: bytes) -> bytes:
    require(isinstance(payload, bytes) and payload.startswith(MAGIC), "version")
    buf = payload[len(MAGIC)+32:]
    require(sha256(buf).digest() == payload[len(MAGIC):len(MAGIC)+32], "checksum")
    return buf


def load(blob: bytes, parent: Student, parent_digest: str) -> tuple[Learner, list[dict]]:
    """Reconstruct the same serial learner, including an unfinished question if present."""
    try:
        data = json.loads(_body(blob))
        require(data["root"] == parent_digest and data["parent"] == _identity(parent, parent_digest),
                "wrong E11 parent")
        require(data["mode"] in MODES and len(data["steps"]) <= 120*12, "mode or size")
        s = Learner(parent, data["mode"])
        if 'qr_from' in data:
            at = data['qr_from']
            require(type(at) is int and 0 <= at <= len(data["steps"])//12, "solver boundary")
            s.qr_from = at
        prompts, records = [], []
        dtype = parent.parent.source.book.base.keys[0].dtype
        for body, cue, bias, scale in data["prompts"]:
            v = np.frombuffer(base64.b64decode(cue, validate=True), dtype="<f8").astype(dtype)
            prompts.append((body, Query(v, bias, scale)))
        for k, lottery, req, features, actions, correct in data["steps"]:
            require(type(k) is int and 0 <= k < len(prompts), "prompt reference")
            text, q = prompts[k]
            bits, committed = _unpack(features, (32, 5, 4)), _unpack(actions, (32,))
            draw, ids = rows(lottery, True), rows(req)
            scores, buy = s.offer(bits, text, q, draw)
            require(np.array_equal(buy, ids) and np.array_equal(sign(scores), committed),
                    "row selection or actions")
            s.feedback(correct)
            records.append(receipt(text, q, bits, draw, committed, buy, correct))
        require(_encode(s, parent_digest, records) == blob, "evidence, publications or ledger")
        return s, records
    except (TypeError, KeyError, IndexError, AttributeError, RuntimeError, ArithmeticError,
            np.linalg.LinAlgError) as exc:
        raise ValueError("Invalid E12 checkpoint data") from exc


def dump(student: Learner, parent_digest: str, receipts: list[dict]) -> bytes:
    """Refuse incomplete settlements and state not justified by the provided history."""
    require(isinstance(student, Learner) and student.pending is None and isinstance(receipts, list),
            "student or ledger")
    raw = _encode(student, parent_digest, receipts)
    other, _ = load(raw, student.parent, parent_digest)
    require(np.array_equal(student.c, other.c) and np.array_equal(student.expected, other.expected)
            and np.allclose(student.w, other.w, rtol=0, atol=1e-8), "shared parameters")
    for key, d in student.ledger.items():
        require(all(abs(d[name]-other.ledger[key][name]) <= 1e-8 for name in ("step", "drift")),
                "projection report")
    require(len(student.prompts) == len(other.prompts) and all(
        np.array_equal(a.cue, b.cue) and a.bias == b.bias and a.scale == b.scale
        for a, b in zip(student.prompts, other.prompts)), "live query")
    return raw


def write(path: Path, blob: bytes) -> None:
    """Install a new .e12 name atomically. An existing path can never be replaced."""
    _body(blob)
    path = Path(path)
    if path.suffix != ".e12" or not path.parent.is_dir() or path.is_symlink() or path.exists():
        raise ValueError("Choose an unused .e12 path under an existing directory")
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
