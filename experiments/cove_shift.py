"""E36B drift trial. Random white instead of Sayuri. No human data."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import math
import random

import numpy as np

from analysis.loom_score import first, interval
from experiments import cove_trial as c
from mqr.studies.cove_student import votes, WIDTH
from mqr.studies.cove_shift import Changing

SEEDS = tuple(range(36201, 36233))
MODES = ('bank', 'fresh', 'hazard', 'audit')
WORLDS = ('stable', 'shift', 'random')
FILE = c.go.OUT / 'cove_shift.npz'
RESULT = c.go.OUT / 'cove_shift.json'
COL = ('cost', 'blind', 'action', 'active', 'challenge', 'additional', 'first', 'stable', 'pass')
PANELS = {}


def inputs() -> dict:
    lock = c.manifest()
    for name in ('analysis/cove_shift_plan.md','experiments/cove_shift.py','mqr/studies/cove_shift.py'):
        lock[name] = sha256((c.ROOT / name).read_bytes()).hexdigest()
    return lock


def schedule(seed: int, world: str) -> tuple:
    rng = random.Random(f'new/{seed}')
    n = rng.choice((9, 12))
    tasks = []
    base = c.schedule(seed)
    forms = [row[1][4] for row in base[:3]]
    for k, (words, truth) in enumerate(base):
        a,b,u,v,style,ratio = truth
        if world == 'shift' and k >= n:
            style = forms[(forms.index(style) + 1) % 3]
        elif world == 'random':
            style = rng.choice(c.STYLES)
            ratio = math.exp(rng.uniform(math.log(.43), math.log(2.3)))
        tasks.append((words, (a,b,u,v,style,ratio)))
    return tasks, n


def teach(model, lesson, board, past: list, actual: list, seed: int) -> tuple:
    delta = c.go.raw(board, actual, past)
    choice, ask = lesson.propose(delta)
    probe = []
    if ask or (isinstance(model, Changing) and model.needs_panel()):
        pts, contrasts = c.options(board, actual, past, seed, np.eye(12))
        best = model.challenge(contrasts, ask) if isinstance(model, Changing) else None
        if best is None and ask:
            best = lesson.select(contrasts)
        if best is not None:
            probe = [pts[c.LEFT[best]], pts[c.RIGHT[best]]]
            lesson.request(contrasts[best])
    return actual[int(choice)], probe


def run(seed: int, tasks: list, language: dict, mode: str, y: np.ndarray) -> tuple:
    model = c.Student(mode) if mode in ('bank', 'fresh') else Changing(mode == 'audit')
    metrics, curves, moves = [], [], []
    snapshots = {}
    for k, (words, truth) in enumerate(tasks):
        lesson = model.begin(words, *[language[t] for t in words])
        h = PANELS[lesson.axis]
        curve = np.full(33, -1, np.int16)
        curve[0] = np.sum((np.round(h @ lesson.w, 10) > .5) == y[k])
        record = []
        for g in range(2):
            nonce = seed * 1000 + 2*k + g
            rng = random.Random(nonce)
            board = c.go.prefix(rng)
            ring = c.OrthogonalDelay()
            for p in board.move_history:
                ring.push(p)
            for t in range(16):
                actual = c.go.menu(board, rng, 2)
                past = ring.query(c.go.LAGS)
                play, probe = teach(model, lesson, board, past, actual, 100*nonce+t)
                before = board.copy()
                board.play(play)
                white = c.go.menu(board, rng, 1)[0]
                board.play(white)
                ring.push(play)
                ring.push(white)
                label = -1
                if probe:
                    label = c.label(before, probe, truth)
                    lesson.settle(label)
                    curve[lesson.n] = np.sum((np.round(h @ lesson.w, 10) > .5) == y[k])
                hit = c.label(before, actual, truth) == (play == actual[1])
                record.append([*actual, play, white, *(probe or [-1, -1]), int(label), int(hit)])
            board.play(100)
            board.play(100)
            assert board.game_over and len(board.move_history) == 66
        model.seal()
        snapshots[words] = lesson.w
        assert max(np.linalg.norm(w - model.recall(key), 1) for key,w in snapshots.items()) < 1.e-7
        a = curve[:lesson.n+1]/512
        assert sum(row[6] >= 0 for row in record) == lesson.n
        metrics.append([lesson.n, a[-1], np.mean([m[-1] for m in record]), lesson.active,
                        getattr(model, 'checked', False), getattr(model, 'extra', False),
                        first(a), first(a, True), a[-1] >= .8])
        curves.append(curve)
        moves.append(record)
    return np.array(metrics), np.array(curves), np.array(moves, dtype='i2')


def case(seed: int) -> tuple:
    learner = c.language_bank()
    out = []
    for w in WORLDS:
        tasks, n = schedule(seed, w)
        r = PANELS['raw']
        y = []
        for _, (i,j,u,v,style,ratio) in tasks:
            x = u*r[:,i]*(1 if i == 3 else 2)
            z = v*r[:,6+j]/3
            y.append(dict(mix=x+ratio*z, board=np.where(x == 0, z, x), time=np.where(z == 0, x, z))[style] > 0)
        out.append([run(seed, tasks, learner, m, np.stack(y)) for m in MODES])
    return [np.stack([[r[j] for r in w] for w in out]) for j in range(3)] + [n]


def score(all_x: np.ndarray, at: np.ndarray) -> dict:
    result = {}
    for world, x in zip(WORLDS, all_x.transpose(1,0,2,3,4), strict=True):
        slices = dict(initial=x[:,:,:6], late=x[:,:,-6:], all=x,
                      change=np.stack([v[:,k:k+3] for k,v in zip(at,x)]))
        result[world] = {}
        for key, v in slices.items():
            means = v.mean(2)
            row = {m: means[:,j].mean(0).tolist() for j,m in enumerate(MODES)}
            for l, r in ((3,0), (2,0), (3,2), (3,1), (2,1), (0,1)):
                row[MODES[l]+'-'+MODES[r]] = [interval(y) for y in (means[:,l] - means[:,r]).T[:3]]
            result[world][key] = row
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    lock = inputs()
    PANELS['raw'] = c.go.panel(360095, 512)
    for i in range(6):
        PANELS[i] = votes(PANELS['raw'], i).reshape(512, WIDTH).astype(float)
    with ProcessPoolExecutor(2) as pool:
        rows = []
        for seed, data in zip(SEEDS, pool.map(case, SEEDS), strict=True):
            print(seed, flush=True)
            rows.append(data)
    stats, curves, moves, at = [np.stack(v) for v in zip(*rows)]
    arrays = dict(metrics=stats, curves=curves, moves=moves, switch=at)
    assert lock == inputs()
    if args.verify or FILE.exists():
        with np.load(FILE, allow_pickle=False) as f:
            for name, v in arrays.items():
                np.testing.assert_array_equal(v, f[name])
    else:
        with FILE.open('xb') as f:
            np.savez_compressed(f, **arrays)
    summary = dict(inputs=lock, hash=sha256(FILE.read_bytes()).hexdigest(),
                   metrics=list(COL), summary=score(stats, at))
    if args.verify or RESULT.exists():
        assert summary == json.loads(RESULT.read_bytes())
    else:
        with RESULT.open('x') as f:
            json.dump(summary, f, indent=1, allow_nan=False)


if __name__ == '__main__':
    main()
