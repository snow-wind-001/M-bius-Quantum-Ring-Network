"""Clarify uncertified commands using real moves. Student proposals never see query scores."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import random

import numpy as np

from experiments.tidal_maps import load, pair, prefix, menu, closest
from experiments.tidal_trace import reconstruct
from mqr.studies.tidal_new import RESERVE
from mqr.studies.tidal_semantic import KEY, Semantic
from mqr.studies.tidal_words import OUT, ROOT, apply_op

SEEDS = range(30101, 30133)
ARMS = ('margin', 'random', 'conflict', 'fresh', 'fresh_random', 'frozen')
PATH = OUT/'tidal_query.json'


def prepare(f: dict, mode: str, seed: int, data: dict) -> Semantic:
    """Only restore from previously bought real decisions, ignoring any reported tables."""
    kind = 'frozen' if mode == 'frozen' else 'inject'
    s = Semantic(f[kind], kind)
    if not mode.startswith('fresh'):
        source = dict(stages=[])
        for row in data[kind][str(seed)]:
            source['stages'].append(dict(prefix=row['prefix'], issued=[v[:4]+v[-1:] for v in row['steps']],
                table=np.array(list(row['table']), int).reshape(-1, 2)))
        reconstruct(source, s, seed)
        assert len(s.known) == 128
    return s


def choose(s: Semantic, remaining: list, mode: str) -> list:
    """No access to the teacher's labels, even for tie breaking."""
    if mode.endswith('random'):
        return remaining[:4]
    def priority(k: int) -> tuple:
        best = np.sort(s.logits[k])
        a, b = int(s.prior[k].argmax()), int(s.logits[k].argmax())
        conflict = (int(a==b), int((a<2)==(b<2))) if mode=='conflict' else ()
        return conflict + (round(float(best[-1]-best[-2]), 10),)
    return sorted(remaining, key=priority)[:4]


def state(s: Semantic) -> str:
    return ''.join(map(str, (s.scores > 0).astype(int).flatten()))


def run(kind: str, seed: int, f: dict, data: dict) -> dict:
    s = prepare(f, kind, seed, data)
    old = s.known.copy()
    oracle = {KEY[text]: i for i, row in enumerate(RESERVE) for text in row}
    rng = random.Random(seed+300124)
    remaining = sorted(oracle)
    rng.shuffle(remaining)
    traces = [state(s)]
    games = []
    for i in range(12):
        ask = choose(s, remaining, kind)
        remaining = [k for k in remaining if k not in ask]
        r = random.Random(seed*1000+i+303500)
        b = prefix(r)
        orders = [(k, a) for k in ask for a in (0, 1)]
        r.shuffle(orders)
        rows = []
        for k, initial in orders:
            options, votes, attempts = pair(b, r)
            action, _ = s.predict(initial, (k,), votes)
            before = b.move_history.copy()
            b.play(options[action])
            reply = menu(b, r, 1)[0]
            b.play(reply)
            hit = closest(before, options, apply_op(initial, oracle[k])) == action
            s.result(hit)
            rows.append([k, initial, *options, action, reply, attempts, int(hit)])
        b.play(100)
        b.play(100)
        assert b.game_over
        s.update()
        assert all((s.scores[k]>0)==v for k, v in old.items())
        assert len(s.known)==len(old)+8*(i+1)
        games.append(dict(moves=rows, prefix=b.move_history[:32], step=s.log[-1]))
        traces.append(state(s))
    return dict(seed=seed, history=traces, games=games)


def main() -> None:
    f = load()
    source = OUT/'tidal_maps.json'
    old = json.loads(source.read_bytes())['record']
    inputs = {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in
              [source, ROOT/'analysis/tidal_query_plan.md', ROOT/'experiments/tidal_trace.py',
               Path(__file__).resolve(), ROOT/'mqr/studies/tidal_semantic.py']}
    out = dict(inputs=inputs, runs={})
    for kind in ARMS:
        out['runs'][kind] = [run(kind, seed, f, old) for seed in SEEDS]
        print(kind, flush=True)
    if PATH.exists():
        assert out == json.loads(PATH.read_bytes())
    else:
        PATH.write_text(json.dumps(out, allow_nan=False, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    main()
