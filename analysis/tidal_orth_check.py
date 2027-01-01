"""Recount both studies from written actions, shift programs, exam grids and receipts."""

from hashlib import sha256
import json

import numpy as np

from experiments.tidal_orth import DEST as A
from experiments.tidal_orth_games import RAW as RA
from experiments.tidal_orth_noise import DEST as B, RAW as RB
from experiments.tidal_orth_calibrate import DEST as C, RAW as RC

DEST = C.with_name('tidal_orth_check.json')


def records(path):
    return json.loads(path.read_bytes())


def bits(packed):
    return np.unpackbits(np.frombuffer(bytes.fromhex(packed), dtype='u1'))


def first(hit: np.ndarray, n: int, censor: int) -> tuple:
    """First passage and start of final uninterrupted success run."""
    ok = hit * 5 >= 4 * n
    fi = np.flatnonzero(ok)
    misses = np.flatnonzero(~ok)
    return (int(fi[0]) if fi.size else censor,
            int(misses[-1]+1) if ok[-1] and misses.size else (0 if ok[-1] else censor))


def answer(rec):
    points = np.frombuffer(bytes.fromhex(rec['history']), dtype='u1').reshape(-1, 72).astype(int)
    t = np.array(rec['queries'])
    shift = np.repeat(rec['shifts'], 16) if 'shifts' in rec else rec['shift']
    at = points[np.arange(len(t)), (t + shift) % 72]
    r, c = at // 10, at % 10
    # Difference d²(50)-d²(78) = 4r+16c-88.
    return r + 4*c > 22


def summaries(rows):
    """Paired student bootstrap with unchanged indices across columns."""
    names = list(rows[0])
    z = np.array([[r[k] for k in names] for r in rows])
    idx = np.random.default_rng(17771).integers(len(z), size=(10000, len(z)))
    out = {}
    for j, k in enumerate(names):
        col = z[:, j]
        out[k] = [np.nanmean(col), *np.nanquantile(np.nanmean(col[idx], axis=1), [.025, .975])]
    return out


def compare(a, b):
    return summaries([{k: float(x[k]) - float(y[k]) for k in x} for x, y in zip(a, b)])


def clocks(curves, n, fail):
    clock = np.array([first(np.array(q), n, fail) for q in curves])
    final = np.array([c[-1] for c in curves]) / n
    return dict(first=np.mean(clock[:, 0]), stable=np.mean(clock[:, 1]),
                missed=np.sum(clock[:, 0] == fail), below=np.sum(final < .8),
                end=final.mean(), pass_rate=np.mean(final >= .8),
                **{f'by{n}': np.mean(clock[:, 0] <= n)
                   for n in (0, 1, 2, 4, 8, 16, 32) if n < fail})


def fixed():
    raw = records(RA)
    a = records(A)
    out, allrows = {}, {}
    principal = a['students']['spin']
    for tag, cohort in a['students'].items():
        rows, diverged, changes = [], 0, 0
        for s, item in cohort.items():
            acts = bits(item['actions'])
            changed = bits(principal[s]['actions']) != acts
            diverged += changed.sum()
            changes += np.sum(np.array(principal[s]['curves']) != np.array(item['curves']))
            acc = (answer(raw['streams'][s]) == acts).reshape(-1, 32)
            assert acc.sum(1).tolist() == item['hit']
            f = np.mean([(q[0] - min(q))/768 for q in item['old'][:-1]])
            rows.append(dict(**clocks(item['curves'][3:], 768, 33),
                             full_first=clocks(item['curves'], 768, 33)['first'],
                             action=acc.mean(), action_new=acc[3:].mean(),
                             f_shared=f, step=np.mean(item['steps']), moves=item['moves']))
        allrows[tag] = rows
        out[tag] = dict(stats=summaries(rows), action_diff=int(diverged), exam_diff=int(changes))
    for tag in allrows:
        if tag != 'spin':
            out[tag]['gap'] = compare(allrows['spin'], allrows[tag])
    return out


def examine(raw, study, role):
    result, allrows = {}, {}
    for tag, cohort in study.items():
        grid = np.array(cohort['grid'])
        assert grid.shape == (12, 72, 72)
        rows, evaluated = [], 0
        for s, obj in cohort['students'].items():
            rec = raw['streams'][s]
            item = obj[role]
            hit = (answer(rec) == bits(item['actions'])).reshape(-1, 16)
            assert hit.sum(1).tolist() == item['hit']
            paid = bits(item['purchases']).reshape(-1, 16)
            assert np.all(np.diff(paid.astype(int), axis=1) <= 0)
            assert paid.sum() == item['paid']
            paths = item['trace']
            assert (paid.sum(1) + 1).tolist() == list(map(len, paths))
            curves = [grid[i, k, path] for i, k, path in zip(rec['order'], rec['shifts'], paths)]
            ex = np.asarray(rec['shifts']) != rec['offset']
            evaluated += int(ex.sum())
            rows.append(dict(**clocks(curves, 1536, 17), paid=item['paid'],
                             action=hit.mean(), later=hit[1:].mean(),
                             first_pay=paid[0].sum(), last_pay=paid[-3:].sum()/3,
                             regular=hit[~ex].mean(), exception=hit[ex].mean() if ex.any() else np.nan,
                             changed=ex.any().item() * 1.))
        allrows[tag] = rows
        result[tag] = dict(stats=summaries(rows), exceptions=evaluated,
                           r2=np.mean(cohort['r2']), mse=np.mean(cohort['mse']),
                           sign=np.mean(cohort['exact'])/1536)
    return result, allrows


def adaptive(raw, study):
    warm, a = examine(raw, study, 'warm')
    cold, b = examine(raw, study, 'cold')
    paired = {}
    for i, j in [('spin_clean', 'oblique_clean'), ('spin_white', 'oblique_scaled')]:
        assert study[i]['students'] == study[j]['students'] and study[i]['grid'] == study[j]['grid']
    for tag in study:
        paired[tag] = compare(a[tag], b[tag])
    return dict(warm=warm, cold=cold, transfer=paired,
                white=compare(a['spin_white'], a['oblique_white']))


def main() -> None:
    r, s = records(RB), records(RC)
    b, c = records(B), records(C)
    data = dict(files=[sha256(p.read_bytes()).hexdigest() for p in [RA, A, RB, B, RC, C]],
                fixed=fixed(), original=adaptive(r, b['study']),
                corrected=adaptive(r, c['retrospective']), fresh=adaptive(s, c['study']))
    if DEST.exists():
        assert records(DEST) == data
    else:
        with DEST.open('x') as f:
            json.dump(data, f, allow_nan=False, separators=(',', ':'))
    print('Costs and effects verified.')


if __name__ == '__main__':
    main()
