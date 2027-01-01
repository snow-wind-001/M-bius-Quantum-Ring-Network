"""Fixed tests and paired uncertainty for E30E. The policy is never told these scores."""
from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
import numpy as np

from analysis.tidal_score import exam, interval
from mqr.studies.tidal_semantic import KEY, MAP, ITEMS
from mqr.studies.tidal_arrivals import PACK, NEW
from mqr.studies.tidal_words import BLIND, OUT

TRUTH = {len(ITEMS)+NEW.index(w): MAP[i] for i, group in enumerate(PACK) for w in group}


def test(n: int, rel: bool) -> tuple:
    rng = np.random.default_rng(304500+n)
    allowed = sorted(k for k, v in TRUTH.items() if not rel or v[0]!=v[1])
    q = rng.choice(allowed, size=(512, n))
    start = np.tile([0, 1], (512, 1))
    end = start.copy()
    for row, seq in zip(end, q):
        for w in seq:
            row[:] = TRUTH[w][row]
    return start, q, end


def stats(records: list, paper: dict, fee: int) -> dict:
    count = len(records)
    x = np.array([[[int(z) for z in t] for t in r['history']] for r in records]).reshape(count, 9, -1, 2)
    histories = [[e for g in r['log'] for e in g['events']] for r in records]
    fees = 2*np.array([r['fees'] for r in records])
    paid = fees.sum(1)
    action = np.array([[e[-1] for e in a] for a in histories])
    assert np.array_equal(paid, np.array([[e[-2] for e in a] for a in histories]).sum(1))
    by_stage = []
    free, correct = [], []
    for tables, events in zip(x, histories):
        timeline = []
        for i in range(1, 9):
            subset = [e[0] for e in events[:i*16:2]]
            timeline.append(np.mean([np.array_equal(tables[i, k], TRUTH[k]) for k in subset]))
        by_stage.append(timeline)
        unseen = [e[0] for e in events[::2] if not e[-2]]
        correct.append(int(sum(np.array_equal(tables[-1, k], TRUTH[k]) for k in unseen)))
        free.append(len(unseen))
    z = x.reshape(-1, x.shape[2], 2)
    def score(n: int, rel: bool) -> np.ndarray:
        return exam(z, paper[n, rel])[int(not rel)].reshape(count, 9)
    relative = np.mean([score(n, True) for n in (8, 32)], 0)
    regular = np.mean([score(n, False) for n in (1, 2, 8, 32)], 0)
    old = np.mean([(x[:, :, [KEY[t] for t in row]]==MAP[i]).all(3).mean(2) for i, row in enumerate(BLIND)], 0)
    ok = (relative>=.8) & (regular>=.8)
    total = np.column_stack((np.zeros(count), fees.cumsum(1)))
    stable = np.minimum.accumulate(ok[:, ::-1], 1)[:, ::-1]
    metrics = dict(paid=paid, all=paid+fee, online=action.mean(1), success=ok[:, -1].astype(float),
                   relative=relative[:, -1], normal=regular[:, -1], old_drop=old[:, 0]-old.min(1),
                   first=np.where(ok.any(1), total[np.arange(count), ok.argmax(1)], 129),
                   stable=np.where(ok[:, -1], total[np.arange(count), stable.argmax(1)], 129),
                   exact=np.array(by_stage)[:, -1])
    return dict(raw={k: v.tolist() for k, v in metrics.items()}, score={k: interval(v) for k, v in metrics.items()},
                unpaid=[int(sum(correct)), int(sum(free))], missed=int((~ok[:, -1]).sum()),
                curves={k: np.mean(a, 0).tolist() for k, a in dict(fees=fees, ok=ok, relative=relative,
                        normal=regular, exact=by_stage, old=old, action=action.reshape(-1, 8, 16).mean(2)).items()})


def main() -> None:
    f = OUT/'tidal_stream.json'
    data = json.loads(f.read_bytes())
    paper = {(n, rel): test(n, rel) for n in (1, 2, 8, 32) for rel in (False, True)}
    rows = {k: stats(records, paper, 0 if k=='fresh' else 128) for k, records in data['arms'].items()}
    gaps = {}
    for k, d in rows.items():
        gaps[k] = {j: interval(np.array(v)-np.array(d['raw'][j])) for j, v in rows['early']['raw'].items()}
        print(k, {j: round(v[0], 4) for j, v in d['score'].items()}, d['unpaid'])
    print('paired', gaps['random'])
    result = dict(stats=rows, paired=gaps, data=sha256(f.read_bytes()).hexdigest(),
                  script=sha256(Path(__file__).read_bytes()).hexdigest())
    file = OUT/'tidal_stream_score.json'
    if file.exists():
        assert json.loads(file.read_bytes())==result
    else:
        file.write_text(json.dumps(result, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
