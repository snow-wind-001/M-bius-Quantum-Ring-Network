"""Read-only audit of E22 games. No live GTP requests and no output files."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json

import torch

from experiments.fjord_engine import fit, historical
from experiments.fjord_engine_continue import (
    FRESH, LOG, OUTPUT as GAMES, TASKS, TEXT, check_game, digest, game, reconstruct, report,
)
from experiments.fjord_engine_newcomer import OUTPUT as NEW, summarize


def replay(job: tuple) -> tuple:
    rank, model = job
    initial = json.loads(LOG.read_text())['activities']
    rows = json.loads(GAMES.read_text())['learners']
    extras = json.loads(NEW.read_text())['games']
    raw = json.loads(TEXT.read_text())['margins']
    total = 0
    prefixes = set()
    for seed in FRESH[rank::2]:
        key = str(seed)
        cache, paid = reconstruct(seed, initial[key], model, raw)
        if paid != rows[key]['past']:
            raise ArithmeticError('Incorrect base charge')
        starter = [None]*6
        for i, records in enumerate(rows[key]['games']):
            if len(records) != 2:
                raise ArithmeticError('Missing arm')
            for name, record in records.items():
                check_game(record)
                revived = game(seed, i, name, cache, model, raw, None, record['events'])
                if revived != record:
                    raise ArithmeticError('Modified decision or verdict')
                for event in record['events']:
                    prefixes.add(tuple(record['moves'][:event['move']-1]))
                total += 1
            other = records['cold'] if i < 6 else extras[key][i-6]
            if i < 6 and starter[TASKS[i]] is not None:
                raise ValueError('History leakage')
            if game(seed, i, 'reuse', starter, model, raw, None, other['events']) != other:
                raise ArithmeticError('Newcomer replay mismatch')
            if i >= 6:
                check_game(other)
                for event in other['events']:
                    prefixes.add(tuple(other['moves'][:event['move']-1]))
                total += 1
    return total, prefixes


def main() -> None:
    before = json.loads(GAMES.read_text())
    added = json.loads(NEW.read_text())
    if before['old'] != digest(LOG) or added['original'] != digest(GAMES):
        raise ValueError('Different data versions')
    torch.set_num_threads(1)
    info, weights = fit('rich', historical())
    if sha256(b''.join(v.tobytes() for v in weights)).hexdigest() != before['weights']:
        raise ValueError('Wrong policy')
    model = weights, info['chosen']['temperature']
    count, unique = 0, set()
    with ProcessPoolExecutor(max_workers=2) as pool:
        for total, prefixes in pool.map(replay, [(k, model) for k in range(2)]):
            count += total
            unique.update(prefixes)
    if count != 288 or report(before['learners']) != before['summary']:
        raise ValueError('Different game totals or intervals')
    if summarize(before['learners'], added['games']) != added['summary']:
        raise ValueError('Different newcomer totals')
    print('Replayed', count, 'games and', 4*count, 'decisions on', len(unique), 'unique prefixes')


if __name__ == '__main__':
    main()
