"""E29. Replay E28 purchased receipts only. Old test panels are development data."""
from __future__ import annotations

import json

import numpy as np

from experiments import dune_engine as first, dune_engine_pretrain as second
from experiments.dune_engine import AT, DATA, answer, digest, require
from mqr.studies.reef_engine import GoBoard, Delay, view, prior, estimate, pack, scores


FILES = {first.OUT: ('shared', '05a10b42ab3167acb8d0208e0a6462bf9b185331b5a7b061a0091174df9674a3'),
         second.OUT: ('warm', '11bb9b36c35b1149d1e099189b7aa7b71f8c46805bd513f61cef2876acb9726f')}
PLAN = first.ROOT / 'analysis/reef_engine_plan.md'
LOCK = '9adca2a15b15aa95ded952eb911596e9079b07bc3a4e2b04ebc731b0d9e38dea'
DEV = DATA / 'reef_engine_dev.json'


def observe(prefix: list, pair: list, history: bool = True):
    b, delay = GoBoard(10), Delay(8)
    for move in prefix:
        b.play(move)
        delay.push(move)
    return view(b, delay, pair, history)


def paid(rows: dict, name: str, sets: list, fees: list, history: bool = True) -> None:
    """The API to old training data, without any panel, raw policy or top move."""
    for row in rows.values():
        for match in row['games'][name]:
            for t, event in zip(AT, match['events'], strict=True):
                pick, buy, _ = event['proposals'][0]
                if not buy:
                    continue
                code = event['code']
                fees[code // 2] += 1
                ok = event['correct'][0]
                if ok:
                    x = observe(match['history'][:t], event['pair'], history)
                    y = (2 * pick - 1) * (1 - 2 * (code % 2)) * ok
                    sets[code // 2].append((x, y))


def training(history: bool = True) -> tuple:
    sets, fees = [[], []], [0, 0]
    for path, (name, lock) in FILES.items():
        require(digest(path) == lock, 'archive')
        paid(json.loads(path.read_text())['streams'], name, sets, fees, history)
    require(sum(fees) == 1347, 'receipt count')
    return sets, fees


def main() -> None:
    require(digest(PLAN) == LOCK, 'plan')
    sets, fees = training()
    samples, labels = [], []
    for path in FILES:
        for r in json.loads(path.read_text())['panels'].values():
            samples.append(observe(r['history'], r['pair']))
            labels.append([answer(op, r['pair'], r['verdict']) for op in (0, 2)])
    mat = pack(samples)
    truth = np.array(labels).T
    dimension = len(samples[0].delta)

    def result(w: np.ndarray):
        res = []
        for f in (0, 1):
            mask = truth[f] >= 0
            for t in ([1.] if f == 0 else [.5, 1., 1.5, 2.]):
                v = scores(w, mat, f, t)
                pred = np.where(v == 0, mat[3], v) > 0
                res.append(float((pred[mask] == truth[f][mask]).mean()))
        return res

    print('sizes', fees, list(map(len, sets)), dimension)
    numbers = {'prior': result(prior(dimension))}
    for f, examples in enumerate(sets):
        for ridge in (1., 4., 16., 64.):
            for base in (False, True):
                w, *_ = estimate(examples, f, ridge, 10, 1., base)
                numbers[f'{f}_{ridge}_{base}'] = result(w)
    for k, v in numbers.items():
        print(k, np.round(v, 4))
    record = dict(plan=LOCK, inputs=[digest(p) for p in FILES], fees=fees,
                  strict=list(map(len, sets)), dimension=dimension, result=numbers)
    save(DEV, record)


def save(file, data: dict) -> None:
    s = json.dumps(data, separators=(',', ':'), allow_nan=False) + '\n'
    if file.exists():
        require(file.read_text() == s, 'data changed')
    else:
        file.write_text(s)


if __name__ == '__main__':
    main()

