"""E30A. New skills learned via a single verdict after the black and white moves."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from experiments.keel_play import closest, menu
from experiments.shore_go import prefix
from experiments.tidal_encode import CACHE, INFO, inputs
from mqr.studies.tidal_words import CORPUS, BLIND, INDEX, OUT, ROOT, TRAIN, apply_op
from mqr.studies.tidal_loop import Revision, features

ARMS = ('inject', 'outer', 'explicit', 'cut', 'unprotected', 'scalar', 'prior', 'reset')
SEEDS = tuple(range(30001, 30033))
FILE = OUT / 'tidal_study.json'


def schedule(seed: int) -> list:
    """Old bijections allow delayed supervision. New instruction locations are withheld."""
    r = random.Random(seed)
    bags = [r.sample(g, len(g)) for g in TRAIN]
    tasks, familiar = [], []
    for j in range(8):
        rows, new = [], []
        for op, bag in enumerate(bags):
            for key in bag[j*2:j*2+2]:
                item = (INDEX[key], op)
                new.append(item)
                for latent in (0, 1):
                    k = r.randint(1, 7) if familiar else 0
                    extra = r.choices(familiar, k=k) if k else []
                    idx = r.randrange(k+1)
                    start = (latent + sum(p for _, p in extra[:idx])) % 2
                    seq = extra[:idx]+[item]+extra[idx:]
                    end = start
                    for _, opcode in seq:
                        end = apply_op(end, opcode)
                    rows.append((start, tuple(i for i, _ in seq), end))
        familiar.extend(item for item in new if item[1] < 2)
        r.shuffle(rows)
        tasks.append((rows, new))
    return tasks


def pair(board, rng: random.Random) -> tuple:
    """Find an identifying public pair independently of color requests and labels."""
    for trial in range(1, 257):
        a, b = menu(board, rng, 2)
        def key(p: int, q: int) -> tuple:
            return ((p//10-q//10)**2+(p%10-q%10)**2, p)
        votes = tuple(int(key(b, p)<key(a, p)) for p in board.move_history[-1:-3:-1])
        if votes[0] != votes[1]:
            return (a, b), votes, trial
    raise ArithmeticError('No distinguishing legal pair')


def load() -> dict:
    source = json.loads(INFO.read_bytes())
    assert source['inputs'] == inputs() and source['corpus'] == CORPUS
    assert source['cache'] == sha256(CACHE.read_bytes()).hexdigest()
    with np.load(CACHE, allow_pickle=False) as d:
        return {k: features(d, k) for k in ('inject', 'outer', 'explicit', 'cut')}


def exercise(seed: int, kind: str, matrices: dict) -> dict:
    pupil = Revision(matrices.get(kind, matrices['inject']), kind != 'unprotected')
    mode = kind if kind in ('reset', 'scalar') else 'ring'
    inference = training = 0.
    results = []
    for j, (rows, new) in enumerate(schedule(seed)):
        r = random.Random(seed*100+j)
        board = prefix(r)
        attempts, turns = [], []
        tic = perf_counter()
        for start, messages, target in rows:
            options, votes, trials = pair(board, r)
            attempts.append(trials)
            chosen, trace = pupil.predict(start, messages, votes, mode)
            before = board.move_history.copy()
            board.play(options[chosen])
            reply = menu(board, r, 1)[0]
            board.play(reply)
            correct = closest(before, options, target)
            assert correct == votes[target]
            pupil.result(correct == chosen)
            turns.append([*options, chosen, reply, int(correct == chosen), trace[-1][2]])
        board.play(100)
        board.play(100)
        assert board.game_over
        inference += perf_counter()-tic
        tic = perf_counter()
        # Prior: keep the evidence ledger but train weights only on this window's rows.
        if kind == 'prior':
            pupil.w.fill(0)
            pupil.protect = False
        pupil.update()
        training += perf_counter()-tic
        for key, op in new:
            for state in (0, 1):
                assert pupil.known[key, state] == apply_op(state, op)
        results.append(dict(issued=turns, prefix=board.move_history[:32], trials=attempts,
                            log=pupil.log[-1], table=(pupil.scores>1.e-9).astype(int).tolist()))
    return dict(seed=seed, stages=results, seconds=[inference, training],
                cut=((matrices['cut'] @ pupil.w)>1.e-9).astype(int).tolist())


def lock() -> dict:
    return {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in
            [INFO, CACHE, Path(__file__).resolve(), ROOT/'mqr/studies/tidal_loop.py',
             ROOT/'experiments/shore_go.py', ROOT/'experiments/keel_play.py', ROOT/'mqr/go.py']}


def main() -> None:
    start = perf_counter()
    x, h = load(), lock()
    out = dict(inputs=h, arms={})
    for kind in ARMS:
        data = [exercise(i, kind, x) for i in SEEDS]
        out['arms'][kind] = data
        if kind == 'scalar':
            assert [r['stages'] for r in data] == [r['stages'] for r in out['arms']['inject']]
        print(kind, round(perf_counter()-start, 2), flush=True)
    assert lock() == h
    if FILE.exists():
        expected = json.loads(FILE.read_bytes())
        for doc in (out, expected):
            for arm in doc['arms'].values():
                for row in arm:
                    row.pop('seconds')
        assert expected == out
    else:
        FILE.write_text(json.dumps(out, allow_nan=False, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    main()
