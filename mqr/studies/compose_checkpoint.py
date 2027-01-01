"""E7 lesson-boundary snapshots. No language weights, executable objects or partial work.

The digest detects accidental changes, not authenticity. The application owns
durable storage, the upstream feature version and the external stream cursor.
"""
from __future__ import annotations

import base64
import hashlib
import json

import numpy as np

from mqr.studies.compose_student import Rule, Student, Witness, boolean_basis
from mqr.studies.relay_student import Query, design

_MAGIC = b"E7-student-v1\n"
_CONFIG = ("width", "policy", "programs", "prior", "credit", "protected")
_COUNTERS = ("paid", "follow_paid", "peak", "probes", "sealed")
_KINDS = ("linear", "dense", "table")


def _check(ok: bool, field: str) -> None:
    if not ok:
        raise ValueError("Invalid E7 checkpoint: " + field)


def _natural(x: int) -> bool:
    return type(x) is int and x >= 0


def _program(values: list | None) -> tuple[int, int, int] | None:
    if values is None:
        return None
    _check(len(values) == 3 and all(map(_natural, values)), "non-integer program")
    return tuple(values)


def _encode(obj):
    if isinstance(obj, np.ndarray) and obj.dtype.kind in "iuf":
        return {"_dtype": obj.dtype.str, "shape": obj.shape,
                "data": base64.b64encode(obj.tobytes()).decode("ascii")}
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError("Only numeric arrays and JSON data belong in an E7 snapshot")


def _decode(obj: dict):
    if "_dtype" not in obj:
        return obj
    _check(set(obj) == {"_dtype", "shape", "data"}, "array fields")
    dtype = np.dtype(obj["_dtype"])
    _check(dtype.kind in "iuf" and dtype.itemsize <= 8 and dtype.isnative, "array dtype")
    shape = obj["shape"]
    _check(isinstance(shape, list) and 1 <= len(shape) <= 3 and all(map(_natural, shape)), "shape")
    x = np.frombuffer(base64.b64decode(obj["data"], validate=True), dtype=dtype).reshape(shape)
    _check(np.isfinite(x).all(), "non-finite array")
    return x.copy()


def _payload(s: Student, version: str) -> dict:
    g = s.search
    return dict(feature=version, config=dict(slots=s.limit, **{k: getattr(s, k) for k in _CONFIG}),
                counters={k: getattr(s, k) for k in _COUNTERS}, cost=s.cost(),
                rng=s.rng.bit_generator.state, weights=s.w,
                rules=[(r.kind, r.program) for r in s.rules], atoms=s.atoms,
                keys=s.keys, binding=s.binding,
                witnesses=[(a.query.cue, a.query.bias, a.query.scale, a.state, a.y, a.minimum)
                           for a in s.anchors],
                gate=dict(gates=g.gates, selected=g.selected, seen=g.seen,
                          risk=list(g.risk.items()), probes=list(g.probes.items()), peak=g.peak),
                pending=[(key.hex(), np.stack(states), np.asarray(targets))
                         for key, (states, targets) in s.pending.items()],
                verified=list(s.verified.items()), log=s.log, operations=s.operations)


def _restore_gate(s: Student, gate: dict) -> None:
    g = s.search
    _check(tuple(gate["gates"]) == g.gates and gate["peak"] == g.peak, "gate configuration")
    g.selected, g.seen = gate["selected"], gate["seen"]
    _check(_natural(g.seen) and g.seen == min(64, s.paid) and g.seen in (0, 64), "gate ledger")
    _check([k for k, _ in gate["risk"]] == list(g.gates), "gate risks")
    g.risk = dict(gate["risk"])
    _check(all(np.isfinite(v) and v >= 0 for v in g.risk.values())
           and _natural(g.selected) and g.selected == min(g.risk, key=g.risk.get), "gate choice")
    _check([k for k, _ in gate["probes"]] == ([] if g.seen else list(g.gates)), "gate probes")
    g.probes = dict(gate["probes"])
    if not g.seen:
        _check(not any(g.risk.values()) and all(v.shape == (len(s.w),) and v.dtype == s.w.dtype
                                               and not v.any() for v in g.probes.values()),
               "untrained gate")


def _audit_history(s: Student) -> None:
    """Reconstruct the published rule order, paid totals and transferable credits."""
    paid, rules, atoms, verified = 0, [], [], {}
    for op in s.operations:
        kind = op["operation"]
        rows = op["windows"]
        _check(kind in (*_KINDS, "freeze", "reuse") and len(rows) == op["attempts"] > 0,
               "operation")
        choices = set(map(tuple, boolean_basis(len(atoms)))) if s.programs else set()
        tested, hits, changes, total = 0, 0, 0, 0
        if op["rule"] is not None:
            op["rule"] = _program(op["rule"])
            _check(op["rule"] in choices, "program not available at this lesson")
        for i, row in enumerate(rows):
            n, correct = row["n"], row["correct"]
            _check(_natural(n) and 1 <= n <= 16 and _natural(correct) and correct <= n,
                   "window evidence")
            _check(paid >= 64 or n == 16, "gate needs complete windows")
            _check(row["old"] == (rows[i-1]["next"] if i else None) and row["next"] in _KINDS,
                   "shadow order")
            _check(row["directions"] == (len(atoms) if s.prior else 0)
                   and np.isfinite(row["dense_step"]) and row["dense_step"] >= 0, "update log")
            if row["program"] is not None:
                row["program"] = _program(row["program"])
                _check(row["program"] in choices, "unavailable prior table")
                if row["program"] == op["rule"]:
                    tested += n
                    hits += correct
            _check((row["old"] == "table") == (row["program"] is not None), "old table")
            next_program = rows[i+1]["program"] if i+1 < len(rows) else op["rule"]
            _check((row["next"] == "table") == (next_program is not None), "new table")
            if next_program is not None:
                next_program = tuple(next_program)
            if i and (row["old"], row["program"]) != (row["next"], next_program):
                changes += 1
            paid += n
            total += n
        _check((total, tested, hits, changes) ==
               (op["labels"], op["pretest"], op["hits"], op["shadow_changes"]), "lesson totals")
        # Older readers published dense heads without promoting them to table inputs.
        # Compare the dense shadow only on rows bought AFTER its initial fit.
        portable = op.get("portable_dense", False)
        _check(type(portable) is bool, "dense promotion flag")
        if portable:
            trials, correct = op["dense_pre_trials"], op["dense_pre_hits"]
            _check(kind == "dense" and len(atoms) < 6 and _natural(trials)
                   and trials == total-rows[0]["n"] and trials >= 16
                   and _natural(correct) and correct <= trials and 20*correct >= 17*trials,
                   "dense promotion evidence")
        _check(0 <= op["fit"] <= 1 and np.isfinite(op["step"]) and op["step"] >= 0,
               "lesson fit and step")
        if op["floor"] is not None:
            _check(np.isfinite(op["floor"]) and (not s.protected or op["floor"] >= -1e-8),
                   "historical floor")
        if kind in _KINDS:
            _check(kind == rows[-1]["next"] and op["fit"] >= .80, "unqualified publication")
            if kind == "table":
                _check(tested >= 8 and hits >= .80*tested, "unverified table")
                if hits >= .875*tested:
                    i, j, code = op["rule"]
                    verified.setdefault(code, []).append((i, j, min(12, hits)))
            if (kind == "linear" or portable) and len(atoms) < 6:
                atoms.append(len(rules))
            rules.append(Rule(kind, op["rule"]))
        else:
            _check(op["step"] == 0 and (kind != "reuse" or rules), "frozen or reused update")
    _check(paid == s.paid and rules == s.rules and atoms == s.atoms, "published ledger")
    _check(verified == s.verified, "table credit ledger")


def _audit_routes(s: Student) -> None:
    _check(len(s.keys) == len(s.binding) <= 5*s.limit and all(map(_natural, s.binding))
           and set(s.binding) == set(range(len(s.rules))), "incomplete bindings")
    for key, slot in zip(s.keys, s.binding):
        _check(key.ndim == 1 and key.size > 0 and key.shape == s.keys[0].shape
               and key.dtype == s.keys[0].dtype, "cue shape")
        _check(s.retrieve(Query(key, 0., 1.)) == (slot, True), "exact route")
    _check(len({k.tobytes() for k in s.keys}) == len(s.keys), "duplicate cue")
    columns = s.columns()
    _check(np.isfinite(columns).all(), "non-finite behavior")
    if s.protected:
        for j, r in enumerate(s.rules):
            v = columns[:, j]
            if r.kind == "linear":
                v = np.r_[v[0], v[1+2*s.width:]]
            if r.kind != "dense":
                _check(np.max(np.abs(v)) < 1e-8, "unintended protected head weights")
    for witness in s.anchors:
        q, n = witness.query, len(witness.y)
        _check(s.keys and q.cue.shape == s.keys[0].shape and q.cue.dtype == s.keys[0].dtype
               and np.isfinite([q.bias, q.scale]).all() and q.scale > 0
               and s.retrieve(q)[1], "unbound witness")
        _check(1 <= n <= 3 and witness.state.shape == (n, 2, s.width)
               and witness.y.shape == witness.minimum.shape == (n,)
               and np.isin(witness.y, (-1, 1)).all() and (witness.minimum > 0).all(), "witness")
        margin = witness.y*s.score(design(witness.state), q)
        _check(np.isfinite(margin).all(), "witness behavior")
        if s.protected:
            _check((margin >= witness.minimum-1e-8).all(), "lost protected behavior")
    _check(sum(len(a.y) for a in s.anchors) <= s.paid, "overdrawn witnesses")
    # Exact retrievals populate only a disposable cache, never the state to serialize.
    s.memo.clear()


def _audit_follow(s: Student, pending: int) -> None:
    """Only conflicts are retained in the follow log. Check the reversible subsequence."""
    bindings = s.binding.copy()
    for event in reversed(s.log):
        idx, old, new = event["index"], event["old"], event["candidate"]
        n, hits = event["n"], event["hits"]
        _check(_natural(idx) and idx < len(bindings) and _natural(old) and _natural(new)
               and max(old, new) < len(s.rules) and old != new, "auxiliary route log")
        _check(event["action"] in ("rebound", "protected") and _natural(n)
               and _natural(hits) and n >= 16 and .875*n <= hits <= n, "conflict evidence")
        changed = event["action"] == "rebound"
        _check(bindings[idx] == (new if changed else old), "auxiliary rebind history")
        bindings[idx] = old
        pending += n
    _check(pending <= s.follow_paid, "pending or disputed follow-up payments")


def _restore(data: dict, version: str, student_type: type[Student]) -> Student:
    _check(isinstance(version, str) and bool(version) and data["feature"] == version,
           "feature version")
    _check(set(data) == {"feature", "config", "counters", "cost", "rng", "weights", "rules",
                         "atoms", "keys", "binding", "witnesses", "gate", "pending", "verified",
                         "log", "operations"}, "snapshot fields")
    config, weights = data["config"], data["weights"]
    _check(set(config) == {*_CONFIG, "slots"} and all(type(config[k]) is bool for k in _CONFIG[2:])
           and all(_natural(config[k]) and config[k] > 0 for k in ("width", "slots")), "configuration")
    _check(len(data["rules"]) <= config["slots"] and weights.dtype == np.float64
           and weights.shape == ((config["width"]+1)**2, 1+len(data["rules"])), "readout shape")
    s = student_type(**config)
    s.w = weights
    s.rules = [Rule(k, _program(p)) for k, p in data["rules"]]
    s.atoms, s.keys, s.binding = data["atoms"], data["keys"], data["binding"]
    _check(all(map(_natural, s.atoms)), "atom indices")
    _check(bool(s.rules) or not weights.any(), "weights without published rules")
    s.anchors = [Witness(Query(q, b, scale), x, y, floor)
                 for q, b, scale, x, y, floor in data["witnesses"]]
    for k in _COUNTERS:
        _check(_natural(data["counters"][k]), k)
        setattr(s, k, data["counters"][k])
    s.log, s.operations = data["log"], data["operations"]
    _check(isinstance(s.log, list) and isinstance(s.operations, list), "history")
    for code, records in data["verified"]:
        _check(_natural(code) and code not in s.verified, "duplicate verified table")
        s.verified[code] = [_program(t) for t in records]
    pending = 0
    for key, x, y in data["pending"]:
        raw = bytes.fromhex(key)
        _check(raw and raw not in s.pending and (not s.keys or len(raw) == s.keys[0].nbytes),
               "pending cue")
        if s.keys:
            _check(np.isfinite(np.frombuffer(raw, dtype=s.keys[0].dtype)).all(), "pending cue values")
        _check(1 <= len(y) <= 48 and y.shape == (len(y),) and np.isin(y, (-1, 1)).all()
               and x.shape == (len(y), 2, s.width), "pending answers")
        s.pending[raw] = (list(x), list(y))
        pending += len(y)
    _audit_follow(s, pending)
    s.rng.bit_generator.state = data["rng"]
    _check(s.rng.bit_generator.state == data["rng"], "generator state")
    _restore_gate(s, data["gate"])
    _audit_history(s)
    _audit_routes(s)
    _check(s.cost() == data["cost"], "resource ledger")
    return s


def dump(student: Student, version: str) -> bytes:
    """Serialize a settled student and validate the exact restorable payload."""
    if student.work is not None:
        raise RuntimeError("Cannot save an open lesson")
    body = json.dumps(_payload(student, version), default=_encode, allow_nan=False,
                      separators=(",", ":")).encode()
    payload = _MAGIC + hashlib.sha256(body).digest() + body
    load(payload, version)
    return payload


def load(payload: bytes, version: str, *, student_type: type[Student] = Student) -> Student:
    """Check the format, version, structure, evidence and protected behavior before use."""
    _check(isinstance(payload, bytes) and payload.startswith(_MAGIC), "format")
    body = payload[len(_MAGIC)+32:]
    _check(payload[len(_MAGIC):len(_MAGIC)+32] == hashlib.sha256(body).digest(), "digest")
    try:
        data = json.loads(body, object_hook=_decode)
        _check(issubclass(student_type, Student), "student type")
        return _restore(data, version, student_type)
    except (AttributeError, IndexError, KeyError, TypeError, ArithmeticError) as err:
        raise ValueError("Invalid E7 checkpoint structure") from err
