"""E36A paired rollouts. Teacher, actor and blind scorer are separate."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from time import perf_counter_ns

import numpy as np

from experiments import loom_study as go, prism_language as lang
from experiments.fjord_live import Classroom
from experiments.prism_query import LEFT, RIGHT, options
from mqr.studies.cove_student import Student
from mqr.studies.loom_filter import OrthogonalDelay
from mqr.studies.prism_words import TACTIC, HISTORY, DECK
from mqr.sayuri import discover_sayuri_paths

SEEDS = tuple(range(36101, 36117))
ARMS = ('bank', 'fresh', 'pool')
ROOT = go.ROOT
PATH = go.OUT / 'cove_train'
STYLES = ('board', 'time', 'mix')


def manifest() -> dict:
    inputs = [Path(__file__).resolve(), ROOT/'analysis/cove_plan.md', ROOT/'mqr/studies/cove_student.py',
              ROOT/'mqr/studies/prism_words.py', ROOT/'experiments/prism_query.py',
              ROOT/'experiments/fjord_live.py', ROOT/'mqr/sayuri.py', ROOT/'mqr/go.py',
              ROOT/'mqr/studies/loom_filter.py', ROOT/'experiments/loom_study.py',
              ROOT/'experiments/shore_go.py', ROOT/'experiments/keel_play.py',
              ROOT/'experiments/prism_language.py', lang.FILE, lang.META]
    lock = {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in inputs}
    for key, src in zip(('sayuri', 'weights'), discover_sayuri_paths(), strict=True):
        lock[key] = sha256(Path(src).read_bytes()).hexdigest()
    return lock


def schedule(seed: int) -> list:
    rng = random.Random(f'E36A/{seed}')
    topics = rng.sample([0, 1, 3], 3)
    times = rng.sample(range(6), 6)
    styles = rng.sample(STYLES, 3)
    ratio = math.exp(rng.uniform(math.log(.43), math.log(2.3)))
    first = {i: rng.sample(TACTIC[i], 6) for i in topics}
    second = {i: rng.sample(HISTORY[i], 3) for i in times}
    rows = []
    for k in range(6):
        for j in rng.sample(range(3), 3):
            a, b = topics[j], times[(j+k) % 6]
            key = (first[a].pop(), second[b].pop())
            rows.append((key, (a, b, rng.choice([-1, 1]), rng.choice([-1, 1]), styles[j], ratio)))
    assert len({truth[:2] for _, truth in rows}) == len(rows) == 18
    return rows


def label(b, pair: list, truth: tuple) -> bool:
    """Program judge uses the real game record, no access to the student's numerical state."""
    i, j, u, v, style, ratio = truth
    ref = divmod(b.move_history[-(2**j)], 10)

    def value(point: int) -> tuple:
        stones, _, libs = b._simulate_stone(point)
        if i == 0:
            board = 2 * math.log1p(libs)
        elif i == 1:
            board = 2 * math.log1p(len(b._group_and_liberties(stones, point)[0]))
        else:
            assert i == 3
            board = sum(b.board[z] < 0 for z in b._neighbors(point))
        return u * board, v * math.dist(divmod(point, 10), ref) / 3
    left, right = map(value, pair)
    if style == 'mix':
        return right[0] + ratio * right[1] > left[0] + ratio * left[1]
    if style == 'time':
        return right[::-1] > left[::-1]
    return right > left


def step(b, pair: list, past: list, lesson, nonce: int) -> tuple:
    """The grader is not an argument. Questions are fixed before any label is available."""
    delta = go.raw(b, pair, past)
    choice, ask = lesson.propose(delta)
    probe = []
    if ask:
        pts, xs = options(b, pair, past, nonce, np.eye(12))
        best = lesson.select(xs)
        probe = [pts[LEFT[best]], pts[RIGHT[best]]]
        lesson.request(xs[best])
    return pair[int(choice)], probe


def run(seed: int, mode: str, language: dict, opponent, cache: dict,
        replay: list | None = None, direct: bool = False, observer=None) -> tuple:
    """Only public scripted rolls. Cache by entire trajectory, never by position alone."""
    student = Student(mode, direct)
    durations = [[], [], []]
    log = []
    frozen = {}
    drift = 0.
    for k, (key, truth) in enumerate(schedule(seed)):
        tic = perf_counter_ns()
        lesson = student.begin(key, *[language[t] for t in key])
        durations[0].append(perf_counter_ns() - tic)
        traces = []
        if observer:
            observer(k, lesson, student, 'start')
        for g in range(2):
            nonce = seed*1000 + 2*k + g
            rng = random.Random(nonce)
            board = go.prefix(rng)
            ring = OrthogonalDelay(queue=direct)
            for p in board.move_history:
                ring.push(p)
            for t in range(16):
                pair = go.menu(board, rng, 2)
                tic = perf_counter_ns()
                past = ring.query(go.LAGS)
                assert past == [board.move_history[-lag] for lag in go.LAGS]
                play, probe = step(board, pair, past, lesson, nonce*100+t)
                durations[1].append(perf_counter_ns() - tic)
                # No answer is used to decide play or to obtain the white response.
                original = board.copy()
                board.play(play)
                if replay is not None:
                    reply = replay[k]['moves'][16*g+t][3]
                else:
                    history = bytes(board.move_history)
                    if history not in cache:
                        cache[history] = opponent.reply(board.copy())
                    reply = cache[history]
                board.play(reply)
                ring.push(play)
                ring.push(reply)
                assert len(board.move_history) == 34 + 2*t
                answer, size = -1, 0.
                if probe:
                    answer = label(original, probe, truth)
                    tic = perf_counter_ns()
                    size = lesson.settle(answer)
                    durations[2].append(perf_counter_ns() - tic)
                    if observer:
                        observer(k, lesson, student, 'paid')
                traces.append([*pair, play, reply, *(probe or [-1, -1]), int(answer),
                               int(label(original, pair, truth) == (play == pair[1])), round(size, 9)])
            board.play(100)
            board.play(100)
            assert board.game_over and len(board.move_history) == 66
        frozen[key] = lesson.w
        student.seal()
        drift = max(drift, max(float(np.linalg.norm(student.recall(old)-w, 1)) for old, w in frozen.items()))
        assert drift < 1.e-7
        if observer:
            observer(k, lesson, student, 'end')
        info = dict(moves=traces, paid=lesson.n, active=lesson.active, score=round(lesson.score(), 8),
                    lanes=len(student.lanes), blocks=sum(len(v.blocks) for v in student.lanes.values()),
                    payload=student.nbytes)
        if replay is not None and info != replay[k]:
            raise ValueError(f'Replay mismatch {seed}/{mode}/{k}')
        log.append(info)
    return log, durations, drift


def language_bank() -> dict:
    return {word: int(i) for word, i in zip(DECK, lang.load(), strict=True)}


def collect(seed: int) -> int:
    lock = manifest()
    language = language_bank()
    cache = {}
    out = {}
    opponent = Classroom('cpu')
    try:
        for mode in ARMS:
            log, times, drift = run(seed, mode, language, opponent, cache)
            out[mode] = dict(log=log, drift=drift, ns=times, cumulative_requests=len(cache))
    finally:
        opponent.close()
    assert lock == manifest()
    with (PATH / f'{seed}.json').open('x') as f:
        json.dump(dict(inputs=lock, seed=seed, students=out), f, separators=(',', ':'), allow_nan=False)
    return seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--jobs', type=int, default=3, choices=range(1, 7))
    args = parser.parse_args()
    PATH.mkdir(exist_ok=True)
    lock = manifest()
    missing = []
    for seed in SEEDS:
        dst = PATH / f'{seed}.json'
        if dst.exists():
            assert json.loads(dst.read_bytes())['inputs'] == lock
        else:
            missing.append(seed)
    if missing:
        with ProcessPoolExecutor(args.jobs) as pool:
            for seed in pool.map(collect, missing):
                print(seed, flush=True)


if __name__ == '__main__':
    main()
