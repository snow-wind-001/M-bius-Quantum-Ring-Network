"""E24. Generate or independently verify the secondary off-policy GTP exam."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
from time import perf_counter

import numpy as np

from experiments.lagoon_engine import (
    DATA, OUT as LIVE, ROOT, SayuriGTPClient, closest, digest, discover_sayuri_paths,
    prior, require, target, task,
)

PLAN = ROOT / 'analysis/lagoon_engine_exam_plan.md'
LOCK = 'c1da07688caa2bac59fe1b7e2ae88d1b21fc30f283df1a456fc65ac281229858'
OUT = DATA / 'lagoon_engine_exam.json'


def worker(args: tuple) -> list:
    rank, model, refs = args
    ctx = nullcontext() if refs else SayuriGTPClient(
        *discover_sayuri_paths(), board_size=10, threads=1, playouts=1)
    rows = []
    with ctx as e:
        for j in range(rank*96, (rank+1)*96):
            board, pairs, vote, _ = task(294000000+j, 8, model)
            ref = refs[j]['ref'] if refs else target(e, board)
            require(ref < 100 and board.is_legal(ref), 'exam reference')
            y = np.array([closest([ref], p, 0) for p in pairs]) - .5
            gain = float(np.mean(np.sign(vote-.5)*y))
            rows.append(dict(ref=ref, history=board.move_history, gain=gain))
    return rows


def main() -> None:
    start = perf_counter()
    require(digest(PLAN) == LOCK, 'exam plan changed')
    model, key = prior()
    refs = json.loads(OUT.read_text())['rows'] if OUT.exists() else None
    rows = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        for part in pool.map(worker, [(i, model, refs) for i in (0, 1)]):
            rows.extend(part)
    record = dict(plan=LOCK, proxy=key, engine=[digest(p) for p in discover_sayuri_paths()],
                  rows=rows)
    if refs:
        saved = json.loads(OUT.read_text())
        saved.pop('seconds')
        require(record == saved, 'changed exam')
    else:
        record['seconds'] = perf_counter()-start
        OUT.write_text(json.dumps(record, separators=(',', ':'), allow_nan=False)+'\n')
    if LIVE.exists():
        from experiments.lagoon_engine_score import main as score
        score(model)


if __name__ == '__main__':
    main()
