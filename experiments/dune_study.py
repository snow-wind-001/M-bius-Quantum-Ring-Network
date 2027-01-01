"""E28. Learn transformations of Go histories from paid binary feedback."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from experiments.buoyant_followup import rotated, inputs as upstream
from experiments.keel_play import menu
from experiments.shore_go import prefix
from mqr.studies.buoyant_words import ROOT, OUT, FIELDS
from mqr.studies.dune_agent import ARMS, Learner, DEPTHS, INV

PLAN = ROOT/'analysis/dune_plan.md'
FILE = OUT/'dune_study.json'
SEEDS = range(28101, 28133)
NAMES = 'ABCDEFGHIJKLMNOPQR'


def inputs() -> dict:
    paths = [Path(__file__), PLAN, ROOT/'mqr/studies/dune_agent.py']
    return dict(upstream(), **{str(p.resolve().relative_to(ROOT)): sha256(p.read_bytes()).hexdigest()
                               for p in paths})


def image(p: int, k: int) -> int:
    """Teacher coordinates, evaluated directly without the learner's matrix table."""
    i, j = divmod(p, 10)
    if k >= 4:
        j = 9-j
    for _ in range(k % 4):
        i, j = j, 9-i
    return i*10+j


def relative(a: int, b: int) -> int:
    return next(k for k in range(8) if image(image(12, a), k) == image(12, b))


def judge(moves: list[int], pair: tuple, code: int) -> int:
    j, k = divmod(code, 8)
    x, y = divmod(image(moves[-DEPTHS[j]], k), 10)
    def dist(v):
        return ((x-v//10)**2+(y-v%10)**2, v)
    return int(dist(pair[1]) < dist(pair[0]))


@dataclass(frozen=True)
class Lesson:
    u: str
    v: str
    text: str
    held: str
    code: int
    stage: int
    repeat: int = -1


def schedule(seed: int, scramble: bool = False) -> list[Lesson]:
    rng = random.Random(2800000+seed)
    names = rng.sample(NAMES, len(NAMES))
    a, b, c = names[:6], names[6:12], names[12:]
    frames = {k: rng.randrange(8) for k in names}
    trees = list(zip(a, a[1:]))+list(zip(b, b[1:]))
    inside = [edge for group in (a, b) for edge in combinations(group, 2) if edge not in trees]
    bridge = rng.sample(list(product(a, b)), 16)
    rng.shuffle(inside)
    rng.shuffle(trees)
    words = [rng.sample(w, 2) for w in FIELDS[2]]
    lags = rng.sample(range(4), 4)
    rows = []
    for stage, group in enumerate((trees, inside[:8], rng.sample(list(combinations(c, 2)), 8),
                                   bridge[:8], inside[8:16], bridge[8:])):
        for u, v in group:
            if rng.getrandbits(1):
                u, v = v, u
            k = rng.randrange(8) if stage == 2 else relative(frames[u], frames[v])
            h = lags.pop() if lags else rng.randrange(4)
            rows.append(Lesson(u, v, *words[h], 8*h+k, stage))
        if stage:
            older = [i for i, r in enumerate(rows) if r.stage < stage and r.repeat < 0]
            for i in rng.sample(older, 2):
                rows.append(replace(rows[i], stage=stage, repeat=i))
    if scramble:
        shuffled = rng.sample([r.code % 8 for r in rows[:10]], 10)
        for i, row in enumerate(rows):
            if i < 10 or 0 <= row.repeat < 10:
                j = i if i < 10 else row.repeat
                rows[i] = replace(row, code=8*(row.code//8)+shuffled[j])
    assert len(rows) == 60 and len({frozenset((t.u,t.v)) for t in rows}) == 50
    return rows


def paper(seed: int = 2804000, n: int = 2048) -> np.ndarray:
    """Held-out accuracy for all 32 x 32 pairs of true and proposed programs."""
    y = []
    for i in range(n):
        rng = random.Random(seed+i)
        b = prefix(rng)
        pair = tuple(menu(b, rng, 2))
        y.append([judge(b.move_history, pair, j) for j in range(32)])
    y = np.asarray(y, dtype=float)*2-1
    return (1+y.T @ y/n)/2


def run(job: tuple) -> tuple:
    seed, arm = job
    keys = rotated()
    rows = schedule(seed, arm == 'shuffle')
    s = Learner(arm)
    ledger, exams = [], []
    digest = sha256()
    begin = perf_counter()
    for i, row in enumerate(rows):
        if not row.stage and arm == 'late':
            continue
        s.begin(row.u, row.v, keys[row.text], 6 if not row.stage else None)
        route = list(s.path)
        start = s.guess.best
        trace, widths, margins, events = [start], [], [], []
        hits = 0
        for g in range(2):
            rng = random.Random(1000*seed+2*i+g)
            b = prefix(rng)
            s.open()
            widths.append(s.state.width)
            for p in b.move_history:
                s.push(p)
            events.extend(b.move_history)
            for _ in range(16):
                pair = tuple(menu(b, rng, 2))
                a, buy = s.offer(pair)
                b.play(pair[a])
                s.push(pair[a])
                white = menu(b, rng, 1)[0]
                b.play(white)
                s.push(white)
                y = judge(b.move_history[:-2], pair, row.code)
                hits += a == y
                s.settle(a == y if buy else None)
                if buy:
                    trace.append(s.guess.best)
                events.extend((*pair, a, int(buy), white, y))
            b.play(100)
            b.play(100)
            assert b.game_over
            margins.append(b.score()['margin_black'])
        digest.update(bytes(events))
        assert s.mask & (1 << row.code)
        last = s.guess.best
        s.finish()
        ledger.append(dict(i=i, hits=hits, paid=s.paid, code=row.code, trace=trace, width=widths,
                           path=route, left=s.mask.bit_count(), margin=margins,
                           weights=s.weights.tolist(), after=s.infer(row.u, row.v, keys[row.text]),
                           edges=s.count['edge'], hold=last == row.code))
        if i % 10 == 9:
            known = 0
            for t in rows[:i+1]:
                if arm == 'late' and t.stage == 0:
                    continue
                if t.v in s.maps.get(t.u, {}):
                    assert s.maps[t.u][t.v] == t.code % 8
                    assert s.maps[t.v][t.u] == INV[t.code % 8]
                    known += 1
                lag = s._key(keys[t.text])
                assert lag is None or lag == t.code//8
            exams.append(dict(checks=known, payload=s.payload(), weights=s.weights.tolist(),
                old=[s.infer(t.u,t.v,keys[t.text]) for t in rows[:10]],
                altered=[s.infer(t.u,t.v,keys[t.held]) for t in rows[:10]],
                never=[s.infer(t.u,t.v,keys[t.text]) for t in rows if t.repeat<0]))
    return seed, arm, dict(ledger=ledger, exams=exams, count=dict(s.count),
                           digest=digest.hexdigest(), drift=s.memory.drift,
                           step=s.memory.path, elapsed=perf_counter()-begin)


def main() -> None:
    h = inputs()
    rotated()
    grid = paper()
    cases = {seed: {} for seed in SEEDS}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for seed, arm, row in pool.map(run, [(s, a) for s in SEEDS for a in ARMS]):
            cases[seed][arm] = row
            if arm == ARMS[-1]:
                print(seed, flush=True)
    assert h == inputs()
    FILE.write_text(json.dumps(dict(inputs=h, scores=grid.tolist(), rows=cases),
                               allow_nan=False, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    main()
