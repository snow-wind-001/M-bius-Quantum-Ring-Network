"""E41 post-hoc teacher audit. No learning code or external model is needed to rescore."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / 'results'
EXAM = DATA / 'inlet40_change_exam.json'
RAW = DATA / 'strait41_repeat_raw.json'
OUT = DATA / 'strait41_repeat.json'
UNIT = 12_000_000
L, R = np.triu_indices(16, 1)


def operators() -> np.ndarray:
    """Integer 12 times neighborhood means [point, view, source]."""
    mat = np.zeros((100, 3, 100), dtype=np.int64)
    for target in range(100):
        r, c = divmod(target, 10)
        for u in range(100):
            d = (r - u // 10) ** 2 + (c - u % 10) ** 2
            if d <= 2:
                mat[target, d, u] = 1
        mat[target] *= (12 // mat[target].sum(axis=1, keepdims=True))
    return mat


def votes(grids: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """[boards,3,100] integer ownership to [boards, lag, area, pair] votes and signed gaps."""
    if (grids.dtype.kind != 'i' or grids.shape != (len(points), 3, 100)
            or points.shape != (len(grids), 16) or points.dtype.kind not in 'iu'
            or np.min(grids) < -1_000_000 or np.max(grids) > 1_000_000
            or np.min(points) < 0 or np.max(points) >= 100
            or (points[:, L] == points[:, R]).any()):
        raise ValueError('invalid public exam')
    fields = grids.astype(np.int64, copy=True)
    fields[:, 1:] = fields[:, :1] - fields[:, 1:]
    scores = np.einsum('bpvi,bti->btvp', operators()[points], fields)
    gaps = scores[..., R] - scores[..., L]
    ties = (points[:, R] < points[:, L])[:, None, None]
    return (gaps > 0) | ((gaps == 0) & ties), gaps


def paired(mask: np.ndarray, changed: np.ndarray, boot: np.ndarray) -> dict:
    """Group repeated time, area, style and question observations at the opening level."""
    n = mask.reshape(120, -1).sum(1)
    mismatch = (mask & changed).reshape(120, -1).sum(1)
    total = boot @ n
    valid = total > 0
    rates = (boot[valid] @ mismatch) / total[valid]
    return dict(count=int(n.sum()), flipped=int(mismatch.sum()), valid_draws=int(valid.sum()),
                rate=float(mismatch.sum()/n.sum()) if n.sum() else None,
                ci=np.quantile(rates, [.025, .975]).tolist() if rates.size else None)


def alignment(stones: np.ndarray, ownership: np.ndarray) -> dict:
    """Return signed stone ownership association under each of the eight coordinate choices."""
    result = {}
    grid = ownership.reshape(-1, 10, 10)
    for flip in (False, True):
        for k in range(4):
            key = ('flip_' if flip else '') + str(90*k)
            aligned = np.rot90(grid[:, ::-1] if flip else grid, k, axes=(1, 2)).reshape(stones.shape)
            z = stones * aligned
            result[key] = float(z.sum()/(1.e6 * np.count_nonzero(stones)))
    return result


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def audit() -> dict:
    previous = json.loads(EXAM.read_bytes())
    data = json.loads(RAW.read_bytes())
    for path, key in [(EXAM, 'exam'), (Path(__file__).with_name('strait41_repeat_raw.py'), 'collector'),
                      (Path(__file__).with_name('strait41_repeat_plan.md'), 'plan')]:
        if digest(path) != data['inputs'][key]:
            raise ValueError(f'mismatch {key}')
    for key in ('engine', 'weights', 'mqr/sayuri.py', 'mqr/go.py'):
        if data['inputs'][key] != previous['inputs'][key]:
            raise ValueError(f'changed original {key}')
    cases = data['cases']
    records = previous['panels']
    if len(records) != 360 or [c['index'] for c in cases] != list(range(360)):
        raise ValueError('wrong order or count')
    old = np.array([r['ownership'] for r in records])
    points = np.array([r['points'] for r in records])
    frames = [g for row in cases for g in row['grids']]
    if (len(frames) != 1080 or any(g['player'] != 1 for g in frames)
            or any(len(r['history']) % 2 for r in records)):
        raise ValueError('expected black to play')
    stones = np.array([g['stones'] for g in frames])
    same = np.array([g['raw'] for g in frames]).reshape(360, 3, 100)
    reflected = np.array([g['reflected'] for g in frames]).reshape(360, 3, 100)
    white = [g for g in frames if 'white' in g]
    assert len(white) == 12
    few = np.array([g['stones'] for g in white])
    before = np.array([g['raw'] for g in white])
    after = np.array([g['white'] for g in white])
    base, signed = votes(old, points)
    boot = np.random.default_rng(410417).multinomial(120, np.full(120, 1/120), 2500)
    result = dict(source=digest(RAW), exam=digest(EXAM),
                  versions=sorted(set(c['engine'] for c in cases)), checks=len(frames)*100,
                  black=len(frames), align=alignment(stones, same),
                  color=dict(n=len(white), black=alignment(few, before)['0'],
                             white=alignment(few, after)['0']),
                  precision=dict(ties=int((signed == 0).sum())))
    for mode, other in [('default', same), ('reflected', reflected)]:
        y, _ = votes(other, points)
        changed = base != y
        absolute = np.abs(old-other)
        row = dict(cells=int(absolute.size), cell_differences=int((absolute > 0).sum()),
                   grid_differences=int((absolute.max(axis=-1) > 0).sum()),
                   max_error=float(absolute.max()/1.e6), mean_error=float(absolute.mean()/1.e6),
                   all=paired(np.ones_like(base), changed, boot))
        for label, segment in [('level', slice(0, 1)), ('four', slice(1, 2)),
                               ('eight', slice(2, 3)), ('change', slice(1, 3))]:
            gap = np.abs(signed[:, segment])
            masks = dict(all=np.ones_like(gap, bool), small=gap < UNIT//20,
                         medium=(gap >= UNIT//20) & (gap < UNIT//5), large=gap >= UNIT//5)
            row[label] = {k: paired(mask, changed[:, segment], boot) for k, mask in masks.items()}
            # Before GTP printing each component's error is at most 0.5 millionth.
            bound = 12 if label == 'level' else 24
            result['precision'][label] = dict(ties=int((gap == 0).sum()),
                                              uncertain=int((gap <= bound).sum()), n=gap.size)
        result[mode] = row
    return result


if __name__ == '__main__':
    report = audit()
    if OUT.exists():
        if json.loads(OUT.read_bytes()) != report:
            raise ValueError('changed report')
    else:
        with OUT.open('x') as file:
            json.dump(report, file, indent=1, allow_nan=False)
    print(json.dumps(report, indent=1))
