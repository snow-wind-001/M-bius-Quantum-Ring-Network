"""Independent trial, including previously unencoded wording and exact action digests."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.buoyant_extra import EXTRA, PLAN, WORDS
from experiments.buoyant_followup import inputs as previous, rotated
from experiments.buoyant_study import play, schedule, paper, Cue, OUT, ROOT, PROGRAMS
from mqr.studies.buoyant_guard import GROUPS, Grounded

SEEDS = range(27301, 27333)


def inputs() -> dict:
    h = previous()
    for p in (Path(__file__), PLAN, EXTRA, ROOT/'experiments/buoyant_extra.py',
              ROOT/'mqr/studies/buoyant_guard.py'):
        h[str(p.resolve().relative_to(ROOT))] = sha256(p.read_bytes()).hexdigest()
    return h


def extra() -> list:
    raw = json.loads(EXTRA.read_text())
    assert raw['source'] == sha256((ROOT/'experiments/buoyant_extra.py').read_bytes()).hexdigest()
    assert raw['plan'] == sha256(PLAN.read_bytes()).hexdigest()
    keys = {k: Cue(np.asarray(v['vector']), np.asarray(v['options'])) for k, v in raw['keys'].items()}
    assert not set(keys).intersection(rotated()) and len(keys) == 24
    return [tuple(keys[WORDS[r][v][j]] for r, v in enumerate(p)) for p in PROGRAMS for j in range(2)]


def run(args: tuple[int, str]) -> tuple:
    seed, arm = args
    s = Grounded(arm)
    keys = rotated()
    rows, hold = schedule(seed)
    def encode(row):
        return tuple(keys[v] for v in row.text)
    train = [encode(r) for r in rows]
    exam = [encode(r) for r in hold]
    challenge = extra()
    enrolled, ledger, panels = {}, [], []
    digest, widths = sha256(), sha256()
    start = perf_counter()
    for i, r in enumerate(rows):
        if arm == 'late' and not r.stage:
            continue
        s.begin(train[i])
        initial = s.mask.bit_count()
        path, margin, spans = [s.best], [], []
        hits = ties = tie_hits = 0
        for g in range(2):
            game, h, t, k, decisions = play(s, r.code, seed*500+i*2+g)
            spans.append(game.pop('width'))
            widths.update(bytes([spans[-1]]))
            digest.update(json.dumps(game, separators=(',', ':')).encode())
            path.extend(decisions)
            hits += h
            ties += t
            tie_hits += k
            margin.append(game['margin'])
        assert s.mask & (1 << r.code)
        remaining = s.mask.bit_count()
        s.finish()
        if remaining == 1 and arm not in ('local', 'static'):
            enrolled[i] = r.code
        ledger.append(dict(i=i, stage=r.stage, kind=r.kind, code=r.code, paid=s.n, hits=hits,
                           tie=ties, tie_hits=tie_hits, path=path, initial=initial, remaining=remaining,
                           locked=len(s.labels), widths=spans, margin=margin))
        if i % 15 == 14:
            for j, code in enrolled.items():
                assert s.infer(train[j]) == (code, 1 << code)
            panels.append(dict(stage=r.stage, cases=[s.infer(x)[0] for x in exam],
                               extra=[s.infer(x)[0] for x in challenge], payload=s.payload(),
                               locked_checks=len(enrolled)))
    return seed, arm, dict(ledger=ledger, exams=panels, count=dict(s.count),
                           elapsed=perf_counter()-start, drift=max(m.drift for m in s.mem),
                           path=sum(m.path for m in s.mem), digest=digest.hexdigest(),
                           widths=widths.hexdigest())


def main() -> None:
    h = inputs()
    scores, ties = paper(seed=2755001)
    extra()
    data = {seed: {} for seed in SEEDS}
    with ProcessPoolExecutor(max_workers=5) as pool:
        for seed, arm, row in pool.map(run, [(i, a) for i in SEEDS for a in GROUPS]):
            data[seed][arm] = row
            if arm == GROUPS[-1]:
                print(seed, flush=True)
    assert inputs() == h
    (OUT/'buoyant_guard.json').write_text(json.dumps(dict(inputs=h, scores=scores.tolist(),
        ties=ties.tolist(), rows=data), separators=(',', ':'), allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
