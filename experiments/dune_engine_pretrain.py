"""E28b. Fresh rooms after a common pretraining course. Separate untouched exams."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
from time import perf_counter

from experiments.dune_engine import (
    DATA,
    LANGUAGE,
    OUT as BASE,
    ROOT,
    TEXTFILE,
    SayuriGTPClient,
    curriculum,
    digest,
    discover_sayuri_paths,
    game,
    judge,
    menu,
    opening,
    public_scores,
    require,
)
from mqr.studies.dune_engine_pretrain import KINDS, Learner, receipts

PLAN = ROOT / 'analysis/dune_engine_pretrain_plan.md'
LOCK = '4c4728eb88f1016a63bcf7a4e5cd438434d612988936bc194ec75e3835db08d8'
OUT = DATA / 'dune_engine_pretrain_games.json'
SEEDS = tuple(range(28201, 28213))


def worker(args: tuple) -> tuple:
    rank, examples, replay = args
    keys = json.loads(TEXTFILE.read_text())['keys']
    cache = json.loads(OUT.read_text()) if replay else None
    ctx = (
        nullcontext()
        if replay
        else SayuriGTPClient(*discover_sayuri_paths(), board_size=10, threads=1, playouts=1)
    )
    rows, panels = {}, {}
    with ctx as e:
        for seed in SEEDS[rank::3]:
            prev = cache['streams'][str(seed)] if replay else None
            stream = curriculum(seed)
            group = [Learner(a, examples) for a in KINDS]
            games = []
            carry = None
            for i in range(13):
                saved = prev['games']['warm'][i] if prev else None
                row = game(seed * 2, i, carry, stream, group, keys, e, saved)
                carry = row['history'][8]
                games.append(row)
            rows[str(seed)] = dict(
                stream=stream,
                games=dict(warm=games),
                fees={s.kind: s.fee() for s in group},
                drift=max(h.drift for h in group[0].heads),
            )
            print('complete', seed, flush=True)
        for j in range(rank, 384, 3):
            b, d, r = opening(750000000 + j, j % 6)
            pair = menu(b, r, 2)
            x = public_scores(b, d, pair)
            record = judge(e, b, pair, cache['panels'][str(j)] if replay else None)
            panels[str(j)] = dict(history=b.move_history, pair=pair, x=x.tolist(), verdict=record)
    return rows, panels


def main(replay: bool = False) -> None:
    require(digest(PLAN) == LOCK and digest(TEXTFILE) == LANGUAGE, 'changed protocol')
    require(replay or not OUT.exists(), 'use --replay')
    start = perf_counter()
    examples, count = receipts(json.loads(BASE.read_text())['streams'])
    streams, panels = {}, {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for block, part in pool.map(worker, [(i, examples, replay) for i in (0, 1, 2)]):
            streams.update(block)
            panels.update(part)
    data = dict(
        plan=LOCK,
        language=LANGUAGE,
        streams=streams,
        panels=panels,
        first=digest(BASE),
        prior_paid=count,
        prior_strict=list(map(len, examples)),
        engine=[digest(p) for p in discover_sayuri_paths()],
    )
    if replay:
        orig = json.loads(OUT.read_text())
        orig.pop('seconds')
        require(json.loads(json.dumps(data)) == orig, 'replay')
    else:
        data.update(seconds=perf_counter() - start)
        OUT.write_text(json.dumps(data, separators=(',', ':'), allow_nan=False) + '\n')
    print('verified', perf_counter() - start)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', action='store_true')
    main(parser.parse_args().replay)
