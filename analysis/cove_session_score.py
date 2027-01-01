"""Offline classroom evaluation after exact chronological replay. Public simulated teachers only."""
from __future__ import annotations

from hashlib import sha256
import json
import numpy as np

from experiments import cove_session as t
from analysis.loom_score import interval

OUT = t.b.c.go.OUT/'cove_session_score.json'


def one(seed: int, lock: dict) -> tuple:
    path = t.PATH / f'{seed}.json'
    source = json.loads(path.read_bytes())
    assert seed == source['seed'] and source['inputs'] == lock
    records = source['events']
    assert t.play(seed, None, records) == records
    rows = []
    for e in records:
        if e['op'] == 'begin':
            host, paid, hits = e['arm'], 0, np.zeros(2)
            train = True
            played = tested = 0
        elif e['op'] == 'seal':
            assert played == 32
            train = False
        elif e['op'] == 'ask':
            played += 1
        elif e['op'] == 'test':
            answer = np.asarray(e['exam']['predictions'])
        elif e['op'] == 'mark':
            if train:
                paid += 1
            else:
                hits += answer == e['correct']
                tested += 1
        elif e['op'] == 'finish':
            assert tested == 32
            rows.append([host, paid, *hits.astype(int).tolist()])
        else:
            raise ValueError('Unexpected event')
    assert len(rows) == 18
    return rows, sha256(path.read_bytes()).hexdigest()


def summary(x: np.ndarray) -> dict:
    h, paid, left, right = x.transpose(2,0,1)
    switch = 2*(1-2*h)
    ctrl = np.where(h == 0, left, right)/32
    arm = []
    for j in range(2):
        mask = h == j
        arm.append(dict(n=int(mask.sum()), total=int(paid[mask].sum()), paid=paid[mask].mean(),
                        blind=ctrl[mask].mean(), passes=int((ctrl[mask]>=.80).sum())))
    return dict(groups=arm, paid=interval(((paid-4)*switch).mean(1)),
                score=interval(((ctrl-.95)*switch).mean(1)),
                paired=interval(((left-right)/32).mean(1)), hits=x[:,:,2:].sum((0,1)).tolist(),
                passed=(x[:,:,2:]>=26).sum((0,1)).tolist(), total=int(h.size)*32)


def main() -> None:
    lock = t.inputs()
    rows, files, when = [], {}, []
    for seed in t.SEEDS:
        data, digest = one(seed,lock)
        rows.append(data)
        files[str(seed)] = digest
        when.append(t.b.schedule(seed,'shift')[1])
    x = np.array(rows)
    change = np.stack([r[j:j+3] for r,j in zip(x,when)])
    result = dict(first=summary(x[:,:6]), change=summary(change), late=summary(x[:,-3:]),
                  full=summary(x), switch=when, rows=rows, files=files)
    if OUT.exists():
        assert json.loads(OUT.read_bytes()) == result
    else:
        with OUT.open('x') as f:
            json.dump(result, f, indent=2, allow_nan=False)
    print(result['full'])


if __name__ == '__main__':
    main()
