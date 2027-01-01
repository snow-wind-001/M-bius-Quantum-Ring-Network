"""Post hoc scoring of paid histories. Never called from a learner."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import numpy as np

from analysis.tidal_score import exam, interval
from mqr.studies.tidal_new import RESERVE
from mqr.studies.tidal_words import BLIND, ROOT, OUT
from mqr.studies.tidal_semantic import KEY, MAP


def make(group: tuple, n: int, rel: bool) -> tuple:
    rng = np.random.default_rng(303500+n)
    ids = np.array([[KEY[w] for w in g] for g in group])
    op = rng.integers(2 if rel else 4, size=(512, n))
    query = ids[op, rng.integers(ids.shape[1], size=op.shape)]
    x = np.tile([0, 1], (len(op), 1))
    y = x.copy()
    for u in op.T:
        y = MAP[u[:, None], y]
    return x, query, y


def times(ok: np.ndarray) -> tuple:
    """Immediate and sustained threshold times, 8 paid bits per window, 97 on failure."""
    def first(m):
        return np.where(m.any(1), m.argmax(1)*8, 97)
    return first(ok), first(np.minimum.accumulate(ok[:, ::-1], 1)[:, ::-1])


def evaluate(rows: list) -> dict:
    traces = [t for row in rows for t in row['history']]
    keys, inv = np.unique(traces, return_inverse=True)
    tables = np.array([list(t) for t in keys], np.int8).reshape(len(keys), -1, 2)
    def compute(n: int, rel: bool) -> np.ndarray:
        result = exam(tables, make(RESERVE, n, rel))[int(not rel)]
        return result[inv].reshape(-1, 13)
    relative = np.mean([compute(d, True) for d in (8, 32)], 0)
    normal = np.mean([compute(d, False) for d in (1, 2, 8, 32)], 0)
    ok = (relative>=.8) & (normal>=.8)
    first, stable = times(ok)
    seen = []
    def exact(group: tuple) -> np.ndarray:
        ids = np.array([[KEY[w] for w in g] for g in group])
        return (tables[:, ids]==MAP[None, :, None, :]).all(3).reshape(len(keys), -1)[inv].reshape(len(rows), 13, -1)
    previous = exact(BLIND).mean(2)
    learned = exact(RESERVE)
    reserve = [KEY[t] for g in RESERVE for t in g]
    for r in rows:
        chosen = [a[0] for g in r['games'] for a in g['moves']]
        assert sorted(chosen) == sorted(reserve*2)
        seen.append([i in chosen[:32] for i in reserve])
    seen = np.asarray(seen)
    assert (seen.sum(1)==16).all()
    paid = np.array([[p[-1] for g in r['games'] for p in g['moves']] for r in rows])
    metrics = dict(first=first, stable=stable, old_drop=previous[:, 0]-previous.min(1),
                   taught=learned[:, 4][seen].reshape(len(rows), -1).mean(1),
                   untouched=learned[:, 4][~seen].reshape(len(rows), -1).mean(1), online=paid.mean(1))
    return dict(raw={k: v.tolist() for k, v in metrics.items()}, summary={k: interval(v) for k, v in metrics.items()},
                missed=int((stable==97).sum()), median=float(np.median(stable)), curves={
                    k: v.mean(0).tolist() for k, v in dict(paired=relative, natural=normal, old=previous,
                        reached=np.maximum.accumulate(ok, 1), maintained=ok).items()})


def main() -> None:
    f = OUT/'tidal_query.json'
    data = json.loads(f.read_bytes())
    assert all(sha256((ROOT/name).read_bytes()).hexdigest()==h for name, h in data['inputs'].items())
    stats = {kind: evaluate(rows) for kind, rows in data['runs'].items()}
    result = {}
    for mode, values in stats.items():
        a, b = stats['margin']['raw'], values['raw']
        result[mode] = {k: interval(np.array(b[k])-np.array(a[k])) for k in a}
        print(mode, {k: round(v[0], 4) for k, v in values['summary'].items()}, result[mode]['stable'], values['missed'])
    out = OUT/'tidal_query_score.json'
    info = dict(stats=stats, delta=result, data=sha256(f.read_bytes()).hexdigest(), script=sha256(Path(__file__).read_bytes()).hexdigest())
    if out.exists():
        assert json.loads(out.read_bytes()) == info
    else:
        out.write_text(json.dumps(info, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
