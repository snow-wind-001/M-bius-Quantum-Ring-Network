"""Stronger cold control. Use own paid knowledge on returns during the eight-game stream."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json

import numpy as np
import torch

from experiments.fjord_engine import fit, historical
from experiments.fjord_engine_continue import (
    DATA, FRESH, LOG, OUTPUT as GAMES, ROOT, TASKS, TEXT, SayuriGTPClient, check_game, content, digest,
    discover_sayuri_paths, game,
)

PLAN = ROOT / 'analysis/fjord_engine_newcomer_plan.md'
LOCK = 'e350563b20cb982b99d730e06fd2ec58fe38411f891b10484ba9c5e47e9bb389'
CONTENT = '0cd24c8ba83deca6a4c1e1f0fa57e85aa2d7d986d4c37d80387bea5564313b24'
OUTPUT = DATA / 'fjord_engine_newcomer.json'


def work(args: tuple) -> dict:
    rank, model, past = args
    raw = json.loads(TEXT.read_text())['margins']
    out = {}
    with SayuriGTPClient(*discover_sayuri_paths(), board_size=10, threads=1, playouts=1) as e:
        for seed in FRESH[rank::2]:
            cache = [None] * 6
            records = past[str(seed)]['games']
            for idx in range(6):
                if cache[TASKS[idx]] is not None:
                    raise ValueError('Unexpected earlier recall')
                old = records[idx]['cold']
                replay = game(seed, idx, 'reuse', cache, model, raw, None, old['events'])
                if replay != old:
                    raise ArithmeticError('Cold history differs')
            out[str(seed)] = []
            for idx in (6, 7):
                new = game(seed, idx, 'reuse', cache, model, raw, e)
                check_game(new)
                out[str(seed)].append(new)
    return out


def summarize(past: dict, new: dict) -> dict:
    fees, correct, warm, initial, areas, counts = [], [], [], [], [], []
    def charged(row: dict) -> int:
        return sum(e['buy'] for e in row['events'])

    def score(row: dict) -> float:
        return sum(e['correct'] for e in row['events']) / 4

    for seed in FRESH:
        key = str(seed)
        old = past[key]['games']
        stream = [entry['cold'] for entry in old[:6]] + new[key]
        fees.append([charged(row) for row in stream])
        correct.append([score(row) for row in stream])
        warm.append([score(row['reuse']) for row in old])
        initial.append(past[key]['past']+sum(charged(row['reuse']) for row in old))
        areas.append([row['score'] for row in stream])
        counts.append([len(row['moves']) for row in stream])
    y = np.array(correct)
    pay = np.array(fees)
    s = np.array(warm)
    n = len(FRESH)
    w = np.random.default_rng(22019).multinomial(n, np.ones(n)/n, 10000)/n

    def interval(x: np.ndarray) -> list:
        return [x.mean(), *np.quantile(w @ x, [.025, .975])]

    return dict(accuracy=interval(y.mean(1)), by_game=y.mean(0).tolist(), paid=int(pay.sum()),
                by_game_paid=pay.mean(0).tolist(), charged_prior_plus_reuse=sum(initial),
                warm_minus_new=interval((s-y).mean(1)), final_two=interval((s-y)[:, -2:].mean(1)),
                cost_including_warmup=interval(np.array(initial)-pay.sum(1)),
                area=float(np.mean(areas)), wins=int((np.array(areas)>0).sum()), length=float(np.mean(counts)),
                extra_games=32, new_calls=128)


def main() -> None:
    source = json.loads(GAMES.read_text())
    if digest(PLAN) != LOCK or content(source) != CONTENT or source['old'] != digest(LOG):
        raise ArithmeticError('Unexpected histories')
    torch.set_num_threads(1)
    info, weights = fit('rich', historical())
    if sha256(b''.join(v.tobytes() for v in weights)).hexdigest() != source['weights']:
        raise ValueError('Different feature learner')
    model = (weights, info['chosen']['temperature'])
    new = {}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for result in pool.map(work, [(k, model, source['learners']) for k in range(2)]):
            new.update(result)
    scores = summarize(source['learners'], new)
    print(scores, flush=True)
    OUTPUT.write_text(json.dumps(dict(plan=LOCK, original=digest(GAMES), summary=scores, games=new),
                                 allow_nan=False, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    main()
