"""E8 Book snapshots at completed lesson boundaries, with E7 base validation.

The digest detects accidental damage. It is not a signature. Lesson RNG, a
controller's outstanding action and the external stream position are not saved.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math

import numpy as np

from mqr.studies import compose_checkpoint
from mqr.studies.compose_portable import Compact, Portable
from mqr.studies.compose_student import Student, snapshot_query
from mqr.studies.factor_student import MODES, Book
from mqr.studies.relay_student import Query

_MAGIC = b"E8-book-v1\n"
_BASES = {t.__name__: t for t in (Student, Portable, Compact)}
_DECISIONS = {"add", "bind", "reuse", "freeze", "duplicate", "dependent", "capacity", "protected"}
_FIELDS = {"action", "index", "n", "errors", "ties", "hits", "step", "drift"}


def _check(condition: bool, field: str) -> None:
    if not condition:
        raise ValueError("Invalid E8 checkpoint: "+field)


def _pack(x: np.ndarray) -> dict:
    _check(isinstance(x, np.ndarray) and x.dtype.kind in "if", "numeric array")
    return dict(dtype=x.dtype.str, shape=list(x.shape),
                values=base64.b64encode(x.tobytes()).decode("ascii"))


def _unpack(item: dict, shape: tuple, dtype: np.dtype) -> np.ndarray:
    _check(set(item) == {"dtype", "shape", "values"} and item["dtype"] == dtype.str
           and item["shape"] == list(shape), "array type or dimensions")
    raw = base64.b64decode(item["values"], validate=True)
    _check(len(raw) == math.prod(shape)*dtype.itemsize, "array size")
    x = np.frombuffer(raw, dtype=dtype).reshape(shape)
    _check(np.isfinite(x).all(), "nonfinite array")
    return x.copy()


def _replay(book: Book, c: np.ndarray, ids: np.ndarray, receipts: list) -> None:
    """Rebuild each accepted pair, including the differing add and bind decisions."""
    dtype = book.base.keys[0].dtype
    for row in receipts:
        _check(set(row) == _FIELDS and row["action"] in _DECISIONS, "receipt format")
        _check(all(type(row[k]) is int for k in ("index", "n", "errors", "ties", "hits")),
               "receipt counters")
        _check(all(type(row[k]) in (float, int) and math.isfinite(row[k]) and row[k] >= 0
                   for k in ("step", "drift")), "receipt geometry")
        op, index, n = row["action"], row["index"], row["n"]
        _check(0 <= index < len(book.p) and 12 <= n <= 44 and 0 <= row["errors"] <= n-8
               and 1 <= row["ties"] <= len(book.p) and 0 <= row["hits"] <= 8, "evidence")
        eligible = row["ties"] == 1 and 8*row["errors"] <= n-8 and row["hits"] >= 7
        _check(eligible == (op != "freeze"), "admission verdict")
        step = 0.
        offset = len(book.ids)
        if op in ("add", "bind"):
            _check(offset+2 <= len(ids) and (ids[offset:offset+2] == index).all(),
                   "receipt and registered pair disagree")
            queries = tuple(snapshot_query(Query(x[1:].astype(dtype), 0., 1.), book.base.keys)
                            for x in c[offset:offset+2])
            action, step = book.register(queries, index)
            _check(action == op, "cannot reproduce publication")
        elif op == "reuse":
            _check(index in book.ids, "reuse without a published program")
        elif op == "capacity":
            _check(offset == 2*book.capacity, "unexhausted capacity")
        _check(math.isclose(step, row["step"], abs_tol=1e-8, rel_tol=1e-10)
               and row["drift"] <= 1e-8 and abs(row["drift"]-book.check()) <= 1e-8,
               "step or drift")
        book.receipts.append(row)
        book.paid += n
    _check(np.array_equal(book.ids, ids) and np.array_equal(book.c, c),
           "unrecorded bindings or invalid context rows")


def _restore(data: dict, version: str) -> Book:
    _check(set(data) == {"version", "base_type", "base", "mode", "capacity", "paid", "receipts",
                         "programs", "factors", "contexts", "keys", "ids", "weights", "cost"},
           "unexpected fields")
    _check(isinstance(version, str) and version and data["version"] == version, "feature version")
    _check(data["base_type"] in _BASES and data["mode"] in MODES, "base or policy")
    cap, keys = data["capacity"], data["keys"]
    _check(type(cap) is int and cap > 0 and type(keys) is int and 0 <= keys <= cap*2
           and keys % 2 == 0, "capacity or paired key count")
    _check(type(data["paid"]) is int and isinstance(data["receipts"], list), "ledger")
    base = compose_checkpoint.load(base64.b64decode(data["base"], validate=True), version,
                                   student_type=_BASES[data["base_type"]])
    book = Book(base, mode=data["mode"], capacity=cap)
    for field, expected in (("programs", book.p), ("factors", book.f)):
        restored = _unpack(data[field], expected.shape, expected.dtype)
        _check(np.array_equal(restored, expected), "dictionary identity")
    c = _unpack(data["contexts"], (keys, book.c.shape[1]), book.c.dtype)
    ids = _unpack(data["ids"], (keys,), book.ids.dtype)
    weights = _unpack(data["weights"], book.w.shape, book.w.dtype)
    _check((c[:, 0] == 1).all() and ((ids >= 0) & (ids < len(book.p))).all(), "context or ID")
    _replay(book, c, ids, data["receipts"])
    # A perturbation in the null space can leave every stored score unchanged but
    # corrupt predictions on unfamiliar questions. Check the full matrix as well.
    _check(np.allclose(weights, book.w, rtol=1e-10, atol=1e-8), "unexplained mapping")
    book.w = weights
    book.check()
    _check(book.paid == data["paid"] and book.cost() == data["cost"], "cost or receipt ledger")
    base.memo.clear()
    return book


def dump(book: Book, version: str) -> bytes:
    """Encode a completed Book only. A paid partial lesson has no final receipt."""
    if book.paid != sum(r["n"] for r in book.receipts):
        raise RuntimeError("Unsettled lesson or inconsistent payment ledger")
    _check(type(book.base) in _BASES.values(), "unknown base type")
    base = compose_checkpoint.dump(book.base, version)
    data = dict(version=version, base_type=type(book.base).__name__,
                base=base64.b64encode(base).decode("ascii"), mode=book.mode,
                capacity=book.capacity, paid=book.paid, receipts=book.receipts,
                programs=_pack(book.p), factors=_pack(book.f), contexts=_pack(book.c),
                keys=len(book.ids), ids=_pack(book.ids), weights=_pack(book.w), cost=book.cost())
    body = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
    payload = _MAGIC+hashlib.sha256(body).digest()+body
    load(payload, version)
    return payload


def load(payload: bytes, version: str) -> Book:
    """Validate a numeric snapshot against the expected feature version before use."""
    _check(isinstance(payload, bytes) and payload.startswith(_MAGIC), "format")
    body = payload[len(_MAGIC)+32:]
    _check(hashlib.sha256(body).digest() == payload[len(_MAGIC):len(_MAGIC)+32], "digest")
    try:
        return _restore(json.loads(body), version)
    except (KeyError, TypeError, AttributeError, IndexError, ArithmeticError, np.linalg.LinAlgError) as exc:
        raise ValueError("Invalid E8 checkpoint contents") from exc
