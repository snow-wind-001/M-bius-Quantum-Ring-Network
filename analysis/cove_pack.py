"""Post hoc check against A. Reconstruct addresses, products and decisions without trained rings."""
from __future__ import annotations

import json
import math
import random
import numpy as np

from analysis.cove_score import deck, load, OUT
from experiments import cove_trial as c
from mqr.studies.cove_pack import freeze, thaw, BYTES
from mqr.studies.cove_student import UNIFORM, FORMS, WIDTH, prior, votes

RESULT = c.go.OUT/'cove_pack.json'


def check(seed: int, mode: str, log: list, panel: dict, lang: dict) -> dict:
    archive = {}
    scores = {}
    gaps = []
    flags = []
    for i, (words, _) in enumerate(c.schedule(seed)):
        axis, lag = (lang[w] for w in words)
        route = 0 if mode == 'pool' else axis
        stored = archive.setdefault(route, [])
        cumulative = sum((np.round(thaw(q)[1][-FORMS:],9) for q in stored), np.zeros(FORMS))
        old = prior(cumulative) if stored and mode != 'fresh' else UNIFORM
        use = scores.get(route, 0.) > math.log(1.35)
        flags.append(use != log[i]['active'])
        discrepancies = np.zeros(WIDTH, int)
        n = 0
        for k,m in enumerate(log[i]['moves']):
            if k % 16 == 0:
                b = c.go.prefix(random.Random(seed*1000 + 2*i + k//16))
            if m[6] >= 0:
                delta = c.go.raw(b, m[4:6], [b.move_history[-j] for j in c.go.LAGS])
                discrepancies += votes(delta[None],axis).ravel() != m[6]
                n += 1
            b.play(m[2])
            b.play(m[3])
        assert n == log[i]['paid']
        blob = freeze(axis,lag,old if use else UNIFORM,discrepancies,n)
        stored.append(blob)
        evidence = np.exp(thaw(blob)[1][-FORMS:])
        gain = math.log((evidence @ old)/(evidence @ UNIFORM))
        scores[route] = scores.get(route,0.) + gain
        gaps.append(abs(gain-log[i]['score']))
    diffs = []
    def audit(i, lesson, student, stage):
        if stage != 'end':
            return
        key = list(student.index)[-1]
        lane, j, _ = student.index[key]
        axis, packet = thaw(archive[lane][j])
        held = student.lanes[lane].read(j)
        decisions = np.round(panel[axis] @ np.column_stack(
            (packet[:WIDTH],held[:WIDTH])),10) > .5
        diffs.append([np.linalg.norm(packet[:WIDTH]-held[:WIDTH],1),
                      max(abs(packet[WIDTH:]-held[WIDTH:])), np.sum(decisions[:,0]!=decisions[:,1])])
    c.run(seed, mode, lang, None, {}, replay=log, observer=audit)
    return dict(errors=np.max(diffs,0).tolist(), changed=int(sum(d[2] for d in diffs)),
                gain=max(gaps), promotion=sum(flags), storage=log[-1]['payload'],
                cold=BYTES*len(log)+8*len(scores))


def main() -> None:
    assert OUT.is_file()
    _, data = deck()
    panel = {i:votes(data,i).reshape(len(data), WIDTH).astype(float) for i in range(6)}
    lock = c.manifest()
    lang = c.language_bank()
    rows = []
    for seed in c.SEEDS:
        scripts = load(seed,lock)
        for m in c.ARMS:
            rows.append(check(seed,m,scripts[m]['log'],panel,lang))
    result = dict(full=rows[0]['storage'], compact=rows[0]['cold'], courses=len(rows)*18,
                  questions=len(rows)*18*len(data), max_errors=np.max([r['errors'] for r in rows],0).tolist(),
                  changed=sum(r['changed'] for r in rows), flags=sum(r['promotion'] for r in rows),
                  gain=max(r['gain'] for r in rows))
    print(result)
    if RESULT.exists():
        assert json.loads(RESULT.read_bytes()) == result
    else:
        with RESULT.open('x') as f:
            json.dump(result,f,indent=2)


if __name__ == '__main__':
    main()
