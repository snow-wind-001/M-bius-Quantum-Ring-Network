"""E27. Natural command composition on fresh boards, with paid post-action feedback."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from experiments.buoyant_read import DIRECT
from experiments.keel_play import closest, menu
from experiments.shore_go import prefix
from mqr.go import GoBoard
from mqr.studies.buoyant_agent import ARMS, DEPTHS, PROGRAMS, Cue, Student
from mqr.studies.buoyant_words import CACHE, FIELDS, OUT, ROOT, signature

PLAN = ROOT/'analysis/buoyant_plan.md'
SEEDS = range(27101, 27133)


@dataclass(frozen=True)
class Request:
    text: tuple[str, ...]
    code: int
    stage: int
    kind: str


def inputs() -> dict:
    paths = (Path(__file__), PLAN, CACHE, DIRECT, ROOT/'mqr/go.py', ROOT/'experiments/keel_play.py',
             ROOT/'experiments/shore_go.py', ROOT/'experiments/buoyant_read.py',
             ROOT/'experiments/buoyant_keys.py', ROOT/'experiments/shoal_loop_views.py',
             *(ROOT/f'mqr/studies/{m}.py' for m in ('buoyant_agent', 'buoyant_words', 'shore_go', 'shoal_agent')))
    return {str(p.resolve().relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in paths}


@lru_cache(maxsize=1)
def bank() -> dict:
    a, b = (json.loads(p.read_text()) for p in (CACHE, DIRECT))
    assert a['signature'] == b['signature'] == signature()
    assert b['source'] == sha256((ROOT/'experiments/buoyant_read.py').read_bytes()).hexdigest()
    return {k: Cue(np.asarray(a['keys'][k]), np.asarray(p)) for group in b['groups'] for k, p in group.items()}


def schedule(seed: int) -> tuple[list[Request], list[Request]]:
    """Every course combination taught once, then three previous requests per stage."""
    rng = random.Random(270000 + seed)
    words = []
    for field in FIELDS:
        sets = []
        for group in field:
            x, y = rng.sample(group[:3], 3), rng.sample(group[3:], 3)
            if rng.randrange(2):
                x, y = y, x
            sets.append([x[0], y[0], x[1], y[1], x[2], y[2]])
        words.append(sets)
    roles = list(range(12))
    rng.shuffle(roles)
    offsets = rng.sample(range(4), 4)
    rows, held, seen, prior = [], [], set(), []
    for t in range(4):
        for j in rng.sample(range(12), 12):
            m, d = divmod(roles[j], 2)
            p = (m, d, (j + offsets[t]) % 4)
            code = PROGRAMS.index(p)
            indices = [rng.randrange(t+1) for _ in range(3)]
            names = tuple(words[r][v][indices[r]] for r, v in enumerate(p))
            k = 'novel' if set(names) - seen else 'recombine'
            seen.update(names)
            row = Request(names, code, t, k)
            rows.append(row)
            prior.append(row)
            for idx in (4, 5):
                held.append(Request(tuple(words[r][v][idx] for r, v in enumerate(p)), code, t, 'blind'))
        for q in rng.sample(prior, 3):
            rows.append(Request(q.text, q.code, t, 'return'))
    assert len({r.code for r in prior}) == 48
    assert not seen.intersection(s for h in held for s in h.text)
    return rows, held


def teacher_values(board: GoBoard, point: int) -> tuple:
    """Independent evaluation using a legal copy, with liberties counted after capture."""
    adj = [board.board[j] for j in board._neighbors(point)]
    after = board.copy()
    after.play(point)
    group, free = after._group_and_liberties(after.board, point)
    y, x = divmod(point, 10)
    return tuple(adj.count(c) for c in (0, 1, -1)) + (len(free), len(group), min(x, 9-x, y, 9-y))


def verdict(board: GoBoard, pair: tuple[int, int], code: int) -> tuple[int, bool]:
    m, d, h = PROGRAMS[code]
    a, b = (teacher_values(board, point)[m] for point in pair)
    if a == b:
        return closest(board.move_history, pair, DEPTHS[h]-1), True
    return int(b > a) if d else int(b < a), False


def paper(n: int = 2048, seed: int = 2740001) -> tuple:
    """Scoring only. Independent legal openings and the first unfiltered pair."""
    records = []
    for i in range(n):
        rng = random.Random(seed+i)
        board = prefix(rng)
        pair = tuple(menu(board, rng, 2))
        a, b = (teacher_values(board, p) for p in pair)
        ties = [closest(board.move_history, pair, k-1) for k in DEPTHS]
        records.append([[ties[h] if a[m] == b[m] else int((b[m] > a[m]) == d),
                         a[m] == b[m]] for m, d, h in PROGRAMS])
    p = np.asarray(records)
    answers, same = p[:, :, 0].T, p[:, :, 1].T.astype(bool)
    grids = []
    for y, tie in zip(answers, same):
        eq = answers == y
        grids.append(np.stack((eq[:, ~tie].mean(1), eq[:, tie].mean(1)), axis=1))
    score = np.array(grids)
    assert np.isfinite(score).all()
    return score, same.sum(1)


def play(s: Student, code: int, seed: int) -> tuple:
    rng = random.Random(seed)
    b = prefix(rng)
    s.open()
    for point in b.move_history:
        s.push(point)
    events, path = [], []
    hits = tie_hits = ties = 0
    for _ in range(16):
        pair = tuple(menu(b, rng, 2))
        option, pay = s.offer(b.board.copy(), pair)
        previous = b.copy()
        b.play(pair[option])
        s.push(pair[option])
        white = menu(b, rng, 1)[0]
        b.play(white)
        s.push(white)
        y, tie = verdict(previous, pair, code)
        ok = option == y
        s.settle(ok if pay else None)
        if pay:
            path.append(s.best)
        hits += int(ok)
        tie_hits += int(ok and tie)
        ties += int(tie)
        events.append((pair, option, pay, white, y, tie))
    b.play(100)
    b.play(100)
    assert b.game_over
    return dict(prefix=b.move_history[:32], events=events, margin=b.score()['margin_black'],
                width=s.ring.width), hits, ties, tie_hits, path


def run(args: tuple[int, str]) -> tuple:
    seed, arm = args
    rows, blind = schedule(seed)
    s = Student(arm)
    keys = bank()
    def encode(r):
        return tuple(keys[t] for t in r.text)
    trained = [encode(r) for r in rows]
    exam = [encode(r) for r in blind]
    digest = sha256()
    ledger, results, registered = [], [], {}
    begin = perf_counter()
    for i, r in enumerate(rows):
        if arm == 'late' and r.stage == 0:
            continue
        s.begin(trained[i])
        path = [s.best]
        spans, margins = [], []
        hits = ties = tie_hits = 0
        initial = s.mask.bit_count()
        for g in range(2):
            rec, h, t, k, choices = play(s, r.code, seed*500+i*2+g)
            digest.update(json.dumps(rec, separators=(',', ':')).encode())
            path.extend(choices)
            hits += h
            ties += t
            tie_hits += k
            spans.append(rec['width'])
            margins.append(rec['margin'])
        assert s.mask & (1 << r.code) and s.n == len(path)-1
        size = s.mask.bit_count()
        s.finish()
        if size == 1 and arm not in ('local', 'static'):
            registered[i] = r.code
        ledger.append(dict(i=i, stage=r.stage, kind=r.kind, code=r.code, paid=s.n, hits=hits,
                           tie=ties, tie_hits=tie_hits, path=path, initial=initial, remaining=size,
                           locked=len(s.labels), widths=spans, margin=margins))
        if i % 15 == 14:
            for j, code in registered.items():
                assert s.infer(trained[j]) == (code, 1 << code)
            results.append(dict(stage=r.stage, cases=[s.infer(x)[0] for x in exam],
                                locked_checks=len(registered), payload=s.payload()))
    return seed, arm, dict(ledger=ledger, exams=results, count=dict(s.count),
                           elapsed=perf_counter()-begin, drift=max(m.drift for m in s.mem),
                           path=sum(m.path for m in s.mem), digest=digest.hexdigest())


def main() -> None:
    bank()
    h = inputs()
    scores, ties = paper()
    data = {seed: {} for seed in SEEDS}
    with ProcessPoolExecutor(max_workers=5) as pool:
        for seed, arm, row in pool.map(run, [(i, a) for i in SEEDS for a in ARMS]):
            data[seed][arm] = row
            if arm == ARMS[-1]:
                print(seed, flush=True)
    assert h == inputs()
    (OUT/'buoyant_study.json').write_text(json.dumps(dict(inputs=h, scores=scores.tolist(),
        ties=ties.tolist(), rows=data), separators=(',', ':'), allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
