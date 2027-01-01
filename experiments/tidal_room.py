"""Private-convention lessons against Sayuri. Engine is not involved in the rule verdict."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from experiments.buoyant_live import Source
from experiments.tidal_stream import CACHE, KEYS, NEW, inherit, load, expand, pair, closest, prefix
from mqr.studies.tidal_joint import absorb, commit
from mqr.studies.tidal_semantic import KEY
from mqr.studies.tidal_words import BLIND, OUT, ROOT, apply_op
from mqr.sayuri import discover_sayuri_paths

FILE = OUT/'tidal_room.json'
SEEDS = range(30501, 30517)
ARMS = ('joint', 'local', 'direct')


def lesson(seed: int, kind: str) -> tuple:
    r = random.Random(seed)
    names = [KEYS[q] for q in NEW[:8]]
    truth = dict(zip(names, r.sample([0, 1, 2, 3]*2, 8)))
    program = []
    for i in (0, 4):
        rows = []
        for k in names[i:i+4]:
            a = r.randrange(2)
            for m in ((1, 1, 1, 1) if kind=='direct' else (2, 2, 1, 1)):
                rows.append((a, (k,)*m))
                a = 1-a
        program.append(rows)
    for depth in (8, 32):
        program.append([(a, chain) for chain in [tuple(r.choices(names, k=depth)) for _ in range(8)] for a in (0, 1)])
    return program, truth


def boot(seed: int = 30501):
    data = json.loads((OUT/'tidal_maps.json').read_bytes())['record']
    s = inherit(load(), 'inject', seed-100, data)
    with np.load(CACHE, allow_pickle=False) as mat:
        s.x, s.prior = expand(mat)
    s.evaluate()
    return s


def old_score(s) -> int:
    return sum(all(int(s.scores[KEY[w], a]>0)==apply_op(a, op) for a in (0, 1))
               for op, group in enumerate(BLIND) for w in group)


def run(s, engine, seed: int, kind: str, replay: list | None = None) -> dict:
    program, truth = lesson(seed, kind)
    known, old = s.known.copy(), old_score(s)
    old_min = old
    games, bills, hits, sizes = [], [], [], []
    jnt = kind != 'local'
    for j, requests in enumerate(program):
        r = random.Random(seed*100+j)
        b = prefix(r)
        steps = []
        success = fee = 0
        for i, (start, seq) in enumerate(requests):
            options, votes, _ = pair(b, r)
            a, need, _ = commit(s, start, seq, votes, jnt)
            before = b.move_history.copy()
            b.play(options[a])
            white = replay[j]['turns'][i][3] if replay else engine.reply(b.copy())
            assert white < 100
            b.play(white)
            target = start
            for command in seq:
                target = apply_op(target, truth[command])
            hit = closest(before, options, target) == a
            buy = need and j<2
            cells = len(s.known)
            absorb(s, hit if buy else None, jnt)
            success += hit
            fee += int(buy)
            old_min = min(old_min, old_score(s))
            steps.append([*options, a, white, int(hit), int(buy), len(s.known)-cells, len(s.buffer)])
        b.play(100)
        b.play(100)
        assert b.game_over and all(s.known[k]==v and (s.scores[k]>0)==v for k, v in known.items())
        games.append(dict(prefix=b.move_history[:32], turns=steps, score=b.score()['margin_black']))
        bills.append(fee)
        hits.append(success)
        sizes.append(len(s.known)-len(known))
    return dict(seed=seed, games=games, paid=bills, correct=hits, new=sizes,
                initial=old, worst=old-old_min, after=old_score(s), left=len(s.buffer))


def sample(args: tuple) -> dict:
    from copy import deepcopy
    seed, saved = args
    s = boot(seed)
    engine = Source('cpu')
    out = {}
    try:
        for name in ARMS:
            out[name] = run(deepcopy(s), engine, seed, name, saved[name]['games'] if saved else None)
            if saved:
                assert out[name]==saved[name]
            else:
                assert out[name]==run(deepcopy(s), None, seed, name, out[name]['games'])
    finally:
        engine.close()
    print(seed, flush=True)
    return out


def main() -> None:
    start = perf_counter()
    h = {str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest() for p in
         (Path(__file__).resolve(), ROOT/'analysis/tidal_room_plan.md', ROOT/'mqr/studies/tidal_joint.py',
          OUT/'tidal_maps.json', CACHE, ROOT/'experiments/tidal_stream.py', ROOT/'experiments/fjord_live.py')}
    engine = [sha256(p.read_bytes()).hexdigest() for p in discover_sayuri_paths()]
    saved = json.loads(FILE.read_bytes()) if FILE.exists() else {}
    with ProcessPoolExecutor(max_workers=2) as pool:
        runs = list(pool.map(sample, zip(SEEDS, saved.get('records', [None]*len(SEEDS)))))
    if saved:
        assert h==saved['inputs'] and engine==saved['engine'] and len(runs)==len(SEEDS)
    else:
        FILE.write_text(json.dumps(dict(inputs=h, engine=engine, records=runs, seconds=perf_counter()-start),
                                   allow_nan=False, separators=(',', ':'))+'\n')
    for k in ARMS:
        print(k, np.mean([r[k]['paid'] for r in runs], 0), np.mean([r[k]['correct'] for r in runs], 0))


if __name__=='__main__':
    main()
