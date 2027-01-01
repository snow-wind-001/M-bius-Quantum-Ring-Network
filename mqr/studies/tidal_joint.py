"""Solve delayed verdicts on shared unary maps without guessing an implicit teacher."""
from __future__ import annotations

from mqr.studies.tidal_loop import Evidence, close
from mqr.studies.tidal_semantic import Semantic


def follow(item: Evidence, fixed: dict, extra: dict) -> tuple | bool:
    """Return the first free truth-table cell on a path, or whether a full path agrees."""
    v = item.start
    for x in item.turns:
        k = (x, v)
        if k in fixed:
            v = fixed[k]
        elif k in extra:
            v = extra[k]
        else:
            return k
    return v == item.end


def solve(known: dict, rows: list[Evidence], limit: int = 12000) -> dict:
    """Intersect all satisfying partial assignments. Missing variables may take either value."""
    stack = [{}]
    common = None
    while stack:
        if limit < 1:
            raise ValueError('未决组合过多，请先单独教相关指令。')
        limit -= 1
        node = stack.pop()
        for item in rows:
            out = follow(item, known, node)
            if out is True:
                continue
            if isinstance(out, tuple):
                for val in (0, 1):
                    nxt = node.copy()
                    nxt[out] = val
                    stack.append(nxt)
            break
        else:
            if common is None:
                common = node
            else:
                common = {k: v for k, v in common.items() if node.get(k)==v}
            if not common:
                return {}
    if common is None:
        raise Conflict('判词与已有记录冲突，未更新。可更正判词或跳过。')
    return common


class Conflict(ValueError):
    """An additional observation has no model consistent with the earlier verdicts."""


def implied(s: Semantic, start: int, seq: tuple, joint: bool) -> int | None:
    item = Evidence(start, seq, 1)
    f = follow(item, s.known, {})
    if isinstance(f, bool):
        return int(f)
    if not joint:
        return None
    for y in (0, 1):
        try:
            solve(s.known, s.buffer+[Evidence(start, seq, y)])
        except Conflict:
            return 1-y
    return None


def absorb(s: Semantic, verdict: bool | None, joint: bool) -> None:
    """Perform a finite feasibility check before committing any correction."""
    if verdict is None:
        s.result(None)
        return
    if type(verdict) is not bool or s.pending is None:
        raise ValueError('未收到有效的本次判词')
    a, text, predicted = s.pending
    row = Evidence(a, text, predicted if verdict else 1-predicted)
    implied_rows = solve(s.known, s.buffer+[row])
    s.result(verdict)
    if joint:
        s.buffer.extend(Evidence(color, (x,), y) for (x, color), y in implied_rows.items())
    s.update()


def commit(s: Semantic, start: int, turns: tuple, votes: tuple, joint: bool = True) -> tuple:
    known = implied(s, start, turns, joint)
    action, trace = s.predict(start, turns, votes)
    if known is not None and votes[known] != action:
        s.pending = start, turns, known
        action = votes[known]
    return action, known is None, trace
