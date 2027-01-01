"""E13 checkpoints replay paid transactions including protected coordinate retries."""
from __future__ import annotations

import base64
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from mqr.studies.compose_student import sign
from mqr.studies.harbor_student import verify
from mqr.studies.harbor_turn import Adaptive
from mqr.studies.harbor_cover import Coverage
from mqr.studies.relay_student import Query
from mqr.studies.tide_checkpoint import _state as parent_state, _unpack, canonical, receipt, rows
from mqr.studies.tide_student import Learner

MAGIC = b"E13-coordinate-replay-v1\n"


def _require(ok: bool, what: str) -> None:
    if not ok:
        raise ValueError("Invalid E13 checkpoint: "+what)


def _arrays(*arrays: np.ndarray) -> str:
    h = sha256()
    for a in arrays:
        _require(np.isfinite(a).all(), "nonfinite state")
        h.update(canonical(a.shape))
        h.update(a.astype("<f8", copy=False).tobytes())
    return h.hexdigest()


def _identity(parent: Learner, digest: str) -> str:
    _require(isinstance(digest, str) and len(digest) == 64 and
             all(c in "0123456789abcdef" for c in digest), "parent digest")
    _require(isinstance(parent, Learner) and parent.current is None and parent.pending is None,
             "incomplete E12 parent")
    return sha256(canonical([digest, parent_state(parent), parent.tracker.mode, parent.qr_from,
                             _arrays(parent.c, parent.w, parent.expected)])).hexdigest()


def _state(s: Adaptive) -> dict:
    t, ctx = s.trial, s.context
    _require(s.pending is None and (t is None or t.pending is None), "unsettled action")
    verify(s)
    active = None
    if t is not None:
        active = dict(mode=t.mode, early=t.early, robust=t.robust, window=t.window, n=t.n,
                      m=t.m, code=t.code, local=t.local, stop=bool(t.stop), done=bool(t.done),
                      hits=t.hits, base=t.base, confidence=t.confidence, coverage=t.coverage,
                      evidence=_arrays(t.columns, t.map, t.joint, t.prior, t.p, t.corr, t.audit))
    return dict(paid=s.paid, ledger=list(s.ledger.items()), index=list(s.index.items()),
                choices=list(s.choices.items()), chart=s.chart, current=s.current,
                prompts=[[_arrays(q.cue), q.bias, q.scale] for q in s.prompts], trial=active,
                context=_arrays(*ctx.fast, *ctx.mass), use=ctx.use,
                solver=_arrays(s.c, s.q, s.w, s.expected))


def _encode(s: Adaptive, parent_digest: str, receipts: list[dict]) -> bytes:
    prompts, index, steps = [], {}, []
    for item in receipts:
        _require(isinstance(item, dict) and set(item) ==
                 {"body", "query", "lottery", "requested", "bits", "actions", "correct"},
                 "unexpected receipt fields")
        key = (item["body"], *item["query"])
        if key not in index:
            index[key] = len(prompts)
            prompts.append(key)
        steps.append([index[key], item["lottery"], item["requested"], item["bits"],
                      item["actions"], item["correct"]])
    data = dict(root=parent_digest, parent=_identity(s.parent, parent_digest), route=s.route,
                mode=s.context.mode, state=_state(s), prompts=prompts, steps=steps)
    if isinstance(s, Coverage):
        _require(s.staged_bits is None and s.policy in ('wait','cover'), 'coverage settlement')
        data['coverage'] = dict(start=s.start, policy=s.policy, blocked=s.blocked,
                                interventions=s.interventions, purchases=_arrays(*s.purchases),
                                missing=None if s.missing is None else s.missing.tolist())
    body = canonical(data)
    return MAGIC+sha256(body).digest()+body


def _body(blob: bytes) -> bytes:
    _require(isinstance(blob, bytes) and blob.startswith(MAGIC), "version")
    body = blob[len(MAGIC)+32:]
    _require(sha256(body).digest() == blob[len(MAGIC):len(MAGIC)+32], "checksum")
    return body


def load(blob: bytes, parent: Learner, parent_digest: str) -> tuple[Adaptive, list[dict]]:
    """Replay all settlements against the supplied E12 ancestor, then verify numerical state."""
    try:
        data = json.loads(_body(blob))
        _require(data["root"] == parent_digest and data["parent"] == _identity(parent, parent_digest),
                 "wrong E12 parent")
        _require(len(data["steps"]) <= 120*12, "too many windows")
        s = Adaptive(parent, data["mode"], data["route"])
        at = None
        if 'coverage' in data:
            at = data['coverage']['start']
            _require(type(at) is int and 0 <= at <= len(data['steps'])//12, 'coverage boundary')
        dtype = parent.parent.parent.source.book.base.keys[0].dtype
        prompts, records = [], []
        for body, cue, bias, scale in data["prompts"]:
            x = np.frombuffer(base64.b64decode(cue, validate=True), dtype="<f8").astype(dtype)
            prompts.append((body, Query(x, bias, scale)))
        for j, (i, lottery, req, features, acts, correct) in enumerate(data["steps"]):
            if at is not None and j == 12*at:
                s = Coverage.extend(s,data['coverage']['policy'])
            _require(type(i) is int and 0 <= i < len(prompts), "prompt reference")
            text, q = prompts[i]
            bits, actions = _unpack(features, (32, 5, 4)), _unpack(acts, (32,))
            draw, ids = rows(lottery, True), rows(req)
            scores, buy = s.offer(bits, text, q, draw)
            _require(np.array_equal(buy, ids) and np.array_equal(sign(scores), actions),
                     "requests or commitments")
            s.feedback(correct)
            records.append(receipt(text, q, bits, draw, actions, buy, correct))
        if at is not None and len(records) == 12*at:
            s = Coverage.extend(s,data['coverage']['policy'])
        _require(_encode(s, parent_digest, records) == blob, "solver, route, evidence or ledger")
        return s, records
    except (TypeError, KeyError, IndexError, AttributeError, RuntimeError, ArithmeticError,
            np.linalg.LinAlgError) as exc:
        raise ValueError("Invalid E13 checkpoint data") from exc


def dump(s: Adaptive, parent_digest: str, receipts: list[dict]) -> bytes:
    """Serialize only a fully reproducible prefix ending at a settled window."""
    _require(isinstance(s, Adaptive) and isinstance(receipts, list), "student or ledger")
    blob = _encode(s, parent_digest, receipts)
    load(blob, s.parent, parent_digest)
    return blob


def write(path: Path, blob: bytes) -> None:
    """Atomically install a new archive without replacing any existing name."""
    _body(blob)
    path = Path(path)
    if path.suffix != ".e13" or not path.parent.is_dir() or path.is_symlink() or path.exists():
        raise ValueError("Choose an unused .e13 path under an existing directory")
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
