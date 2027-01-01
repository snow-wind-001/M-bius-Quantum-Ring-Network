"""A new stream of Go instructions with a deployable pre-feedback decision to ask."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from experiments.tidal_maps import load, prefix, menu, closest, pair
from experiments.tidal_expand import expand, CACHE, INFO
from experiments.tidal_trace import reconstruct
from mqr.studies.tidal_semantic import ITEMS, Semantic
from mqr.studies.tidal_arrivals import NEW, PACK
from mqr.studies.tidal_words import OUT, ROOT, apply_op

SEEDS = tuple(range(30401, 30433))
ARMS = ('early', 'fresh', 'random', 'all', 'none', 'cue', 'frozen')
FILE = OUT/'tidal_stream.json'
KEYS = {w: len(ITEMS)+i for i, w in enumerate(NEW)}


def inherit(f: dict, kind: str, seed: int, data: dict) -> Semantic:
    """Replay only the old stream. The current test words are not part of this ledger."""
    s = Semantic(f[kind], kind)
    prior = dict(stages=[])
    for row in data[kind][str(seed-300)]:
        prior['stages'].append(dict(prefix=row['prefix'], issued=[v[:4]+v[-1:] for v in row['steps']],
            table=np.array(list(row['table']), int).reshape(-1, 2)))
    reconstruct(prior, s, seed-300)
    return s


def request(scores: np.ndarray, threshold: float = .35) -> bool:
    ordered = np.sort(scores)
    return bool(ordered[-1]-ordered[-2]<=threshold)


def table(s: Semantic) -> str:
    return ''.join(map(str, (s.scores>0).astype(int).flatten()))


def teach(s: Semantic, kind: str, seed: int, schedule: list, budget: list) -> dict:
    oracle = {KEYS[t]: op for op, group in enumerate(PACK) for t in group}
    old = s.known.copy()
    frames, bills, log = [table(s)], [], []
    t = perf_counter()
    for j in range(8):
        r = random.Random(seed*100+j)
        b = prefix(r)
        window = schedule[8*j:8*j+8]
        sample = set(random.Random(seed*1000+j).sample(window, budget[j])) if kind=='random' else set()
        events = []
        for key in window:
            ask = request(s.logits[key])
            if kind in ('all', 'none', 'random'):
                ask = kind=='all' or key in sample
            initial = r.randrange(2)
            for color in (initial, 1-initial):
                options, votes, attempts = pair(b, r)
                a, _ = s.predict(color, (key,), votes)
                before = b.move_history.copy()
                b.play(options[a])
                white = menu(b, r, 1)[0]
                b.play(white)
                hit = closest(before, options, apply_op(color, oracle[key])) == a
                s.result(hit if ask else None)
                events.append([key, color, *options, a, white, attempts, int(ask), int(hit)])
        b.play(100)
        b.play(100)
        assert b.game_over
        s.update()
        bills.append(sum(row[-2] for row in events)//2)
        assert all(int(s.scores[k]>0)==y for k, y in old.items())
        assert len(s.known)==len(old)+2*sum(bills) and not s.buffer
        log.append(dict(prefix=b.move_history[:32], events=events, update=s.log[-1]))
        frames.append(table(s))
    if kind=='random':
        assert budget == bills
    return dict(seed=seed, history=frames, fees=bills, log=log, seconds=perf_counter()-t)


def main() -> None:
    meta = json.loads(INFO.read_bytes())
    assert sha256(CACHE.read_bytes()).hexdigest()==meta['cache']
    assert all(sha256((ROOT/p).read_bytes()).hexdigest()==h for p, h in meta['inputs'].items())
    data = OUT/'tidal_maps.json'
    old = json.loads(data.read_bytes())['record']
    f = load()
    with np.load(CACHE, allow_pickle=False) as d:
        banks = {k: expand(d, k) for k in ('inject', 'frozen', 'cue')}
    out = dict(arms={arm: [] for arm in ARMS}, inputs={str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest()
               for p in (Path(__file__).resolve(), data, INFO, ROOT/'experiments/tidal_trace.py')})
    for i, seed in enumerate(SEEDS):
        order = sorted(KEYS.values())
        random.Random(seed).shuffle(order)
        budget = []
        for arm in ARMS:
            mode = arm if arm in ('cue', 'frozen') else 'inject'
            if arm == 'fresh':
                s = Semantic(banks[mode], mode)
            else:
                s = inherit(f, mode, seed, old)
                s.x, s.prior = banks[mode]
                s.evaluate()
            result = teach(s, arm, seed, order, budget)
            out['arms'][arm].append(result)
            if arm=='early':
                budget = result['fees']
        if i%8==7:
            print(seed, flush=True)
    if FILE.exists():
        previous = json.loads(FILE.read_bytes())
        for item in (out, previous):
            for runs in item['arms'].values():
                for row in runs:
                    row.pop('seconds')
        assert out==previous
    else:
        FILE.write_text(json.dumps(out, allow_nan=False, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    main()
