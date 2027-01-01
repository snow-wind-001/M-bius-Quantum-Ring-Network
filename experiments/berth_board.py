"""E37 environment. The referee alone sees the raw neural score and reference instruction."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random

import numpy as np

from experiments import berth_text as lang, prism_engine
from experiments.dune_engine import DATA, ROOT, SayuriGTPClient, beginning, discover_sayuri_paths, menu
from mqr.go import GoBoard
from mqr.studies.arc_engine import rank_receipt, require

SEEDS = tuple(range(37101, 37119))
TIMES = (16, 20, 24, 28, 32, 36, 40, 48)
EXAMS = DATA / 'berth_exams'
N = 150
AXES = tuple((t,j) for t in range(3) for j in range(3))


def lock(names: tuple = ()) -> dict:
    files = ('experiments/berth_board.py','analysis/berth_plan.md','experiments/prism_engine.py',
             'experiments/loom_engine.py','experiments/keel_play.py','experiments/shoal_engine.py',
             'mqr/sayuri.py','mqr/go.py','analysis/results/berth_text.json', *names)
    result = {str(p):sha256((ROOT / p).read_bytes()).hexdigest() for p in files}
    for name, path in zip(('engine','weights'), discover_sayuri_paths(), strict=True):
        result[name] = sha256(Path(path).read_bytes()).hexdigest()
    return {**lang.lock(), **result}


def curriculum(seed: int) -> list:
    rng = random.Random(f'pair37:{seed}')
    time, space = (rng.sample(range(3), 3) for _ in range(2))
    words = [[rng.sample(items[:3], 3) for items in groups] for groups in lang.CUES]
    tasks = []
    for offset in rng.sample(range(3), 3):
        for n in rng.sample(range(3), 3):
            target = (time[n], space[(n+offset)%3])
            text = tuple(words[j][k].pop() for j,k in enumerate(target))
            test = tuple(lang.CUES[j][k][3] for j,k in enumerate(target))
            tasks.append((target, text, test))
    assert len(set(row[0] for row in tasks)) == 9
    return tasks


def restore(history: list) -> GoBoard:
    b = GoBoard(10)
    for point in history:
        b.play(point)
    return b


def neighbors(p: int, field: int) -> list:
    if field == 0:
        return [p]
    r,c = divmod(p,10)
    return [10*(r+i)+c+j for i in (-1,0,1) for j in (-1,0,1)
            if abs(i)+abs(j)==field and 0 <= r+i < 10 and 0 <= c+j < 10]


def referee(engine, history: list, lag: int, choices: list, views: tuple) -> list:
    """One call per historical observation. Only purchased ranks leave the training referee."""
    require(lag in (0,1,2) and len(history)>=16, 'historical board')
    b = restore(history[:len(history)-4*lag])
    engine.sync_board(b)
    o = prism_engine.channels(engine.command('sayuri-raw_nn'))[1]
    ranks = []
    for field in views:
        values = []
        for p in choices:
            ids = neighbors(p,field)
            values.append(int(o[ids].sum())*(12//len(ids)))
        ranks.append(rank_receipt(values))
    return ranks


def exam(engine, i: int) -> list:
    records = []
    for style in range(3):
        board, _ = beginning(14000000+i, 0, None)
        depth = TIMES[i%len(TIMES)]
        rng = random.Random(300000000 + 3*i + style)
        seen = np.zeros(100, int)
        while len(board.move_history) < depth:
            board.play(prism_engine.old.filler(board, style, rng, seen))
        pts = menu(board, rng, 16)
        ranks = [referee(engine,board.move_history,t,pts,(0,1,2)) for t in range(3)]
        records.append(dict(history=board.move_history, points=pts, ranks=ranks))
    return records


def collect(args: tuple) -> int:
    worker, n, inputs = args
    with SayuriGTPClient(*discover_sayuri_paths(), board_size=10, threads=1, playouts=1) as engine:
        records = {i:exam(engine, i) for i in range(worker, N, n)}
    assert inputs == lock()
    with (EXAMS/f'{worker}.json').open('x') as f:
        json.dump(dict(inputs=inputs, records=records),f,separators=(',',':'))
    return worker


def load() -> list:
    records = {}
    inputs = lock()
    for path in sorted(EXAMS.glob('*.json')):
        data = json.loads(path.read_bytes())
        require(data['inputs']==inputs, 'exam lock')
        for i,r in data['records'].items():
            require(int(i) not in records and len(r)==3, 'exam id')
            records[int(i)] = r
    require(len(records)==N,'incomplete exam')
    return [v for i in range(N) for v in records[i]]


if __name__ == '__main__':
    EXAMS.mkdir(exist_ok=True)
    todo = [(i,2,lock()) for i in range(2) if not (EXAMS/f'{i}.json').exists()]
    if todo:
        with ProcessPoolExecutor(2) as pool:
            for worker in pool.map(collect,todo):
                print(worker, flush=True)
    print(len(load()))
