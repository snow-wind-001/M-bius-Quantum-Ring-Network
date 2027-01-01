"""E43. Diagnose E42 single-point failures using only sealed labels and predictions."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from mqr.studies.crossing42_shape import enrich
from mqr.studies.strait41_tape import encode


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'analysis/results'
OUT = DATA/'tide43_error.json'
L, R = np.triu_indices(16, 1)
BINS = ('small', 'medium', 'large')
VARIANTS = ('more', 'more_4101', 'more_4102', 'repeat', 'repeat_4101', 'repeat_4102',
            'more_cut', 'shape')


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sources() -> dict:
    """Check only the frozen inputs used here. Never load training weights or run a teacher."""
    def digest(p):
        return sha256((ROOT/p).read_bytes()).hexdigest()

    def manifest(path):
        return {line[66:]: line[:64] for line in (ROOT/path).read_text().splitlines()}

    m = 'analysis/crossing42_SHA256SUMS'
    names = ['analysis/strait41_SHA256SUMS', 'mqr/studies/crossing42_shape.py',
             'analysis/results/crossing42_exam.json', 'analysis/results/crossing42_online.json',
             'analysis/results/crossing42_scaled.npz']
    tree = manifest(m)
    for k in names:
        require(tree[k] == digest(k), k)
    tape = 'mqr/studies/strait41_tape.py'
    require(manifest(names[0])[tape] == digest(tape), tape)
    return {k: digest(k) for k in [m, *names, tape, 'mqr/go.py', 'analysis/tide43_error.py',
                                    'analysis/tide43_error_plan.md']}


def gaps(maps: np.ndarray, points: np.ndarray) -> np.ndarray:
    """[N,3,100] maps -> [N,3,120] point-pair gaps at the three endpoints."""
    require(maps.shape == (len(points), 3, 100) and points.shape == (len(points), 16),
            'input shape')
    require(np.isfinite(maps).all() and points.min() >= 0 and points.max() < 100, 'input values')
    selected = np.take_along_axis(maps, points[:, None], axis=2)
    return selected[:, :, R] - selected[:, :, L]


def choose(delta: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Select second endpoint, breaking near ties by smaller point index."""
    return np.where(np.abs(delta) <= 1.e-12, points[:, R] < points[:, L], delta > 0)


def margin_groups(delta: np.ndarray) -> np.ndarray:
    """Membership [3,N,120] for the fixed E41 bins. Values in unscaled ownership units."""
    d = np.abs(delta)
    return np.stack([d < .05, (d >= .05) & (d < .2), d >= .2])


def decompose(mass: np.ndarray, rates: np.ndarray) -> np.ndarray:
    """[2,...,3] bin shares, rates -> [...,3] total, mix and within-bin differences."""
    require(mass.shape == rates.shape and mass.shape[0] == 2 and mass.shape[-1] == 3, 'bins')
    total = (mass[1]*rates[1] - mass[0]*rates[0]).sum(-1)
    mix = ((mass[1]-mass[0])*rates.mean(0)).sum(-1)
    within = ((rates[1]-rates[0])*mass.mean(0)).sum(-1)
    np.testing.assert_allclose(total, mix+within, atol=1.e-14, rtol=0.)
    return np.stack([total, mix, within], -1)


def features(rows: list, points: np.ndarray) -> dict:
    """Boolean pair masks from past or present events only, never using labels."""
    x = np.stack([enrich(encode(r['history'], direct=True)) for r in rows])
    x = x.reshape(len(rows), 3, 32, 100)
    depth = np.array([len(r['history']) for r in rows])
    events = x[:, 0, 16:20]
    capture = (np.abs(events) == .5).any((1, 2))
    near = np.abs(events).max(1) > 0
    weak = (x[:, :2, 7:9] != 0).any((1, 2))
    action = (x[:, :2, [10, 11, 28, 29]] != 0).any((1, 2))
    rr, cc = divmod(np.arange(100), 10)
    d = np.abs(rr[:, None]-rr) + np.abs(cc[:, None]-cc)

    def distance(mask):
        dp = np.where(mask[:, None, :], d[points], 100).min(2)
        return np.minimum(dp[:, L], dp[:, R])

    def every(where):
        return np.broadcast_to(where[:, None], (len(rows), len(L)))

    moves, weak_near, tactical = distance(near), distance(weak) <= 1, distance(action) == 0
    out = dict(near=moves <= 1, middle=moves == 2, far=moves >= 3, weak=weak_near,
               strong=~weak_near, tactical=tactical, unmarked=~tactical,
               capture=every(capture), quiet=every(~capture))
    for k in np.unique(depth):
        out[f'ply{int(k)}'] = every(depth == k)
    for j, style in enumerate(('random', 'heuristic', 'nearby')):
        out[style] = every(np.arange(len(rows)) % 3 == j)
    return out


def interval(x: np.ndarray) -> list:
    """Point estimate plus 2.5 and 97.5 percentiles, ignoring empty resampled groups."""
    draws = x[1:][np.isfinite(x[1:])]
    if not np.isfinite(x[0]) or len(draws) == 0:
        return [None]*3
    return [float(x[0]), *np.quantile(draws, [.025, .975]).tolist()]


def ceilings(hits: np.ndarray, draws: np.ndarray) -> dict:
    """[models,menus,pairs] correctness, [draws,openings] weights. Ex post bounds only."""
    require(hits.dtype == bool and hits.ndim == 3 and hits.shape[1] == draws.shape[1]*3, 'hits')
    menu = hits.sum(2).max(0)
    pair = hits.any(0).sum(1)
    require((menu <= pair).all(), 'oracle nesting')
    n = menu.size*hits.shape[2]
    out = {}
    for name, v in [('menu', menu), ('pair', pair)]:
        number = int(v.sum())
        out[name] = dict(right=number, missed=n-number, shortfall=max(0, (4*n+4)//5-number),
                         accuracy=interval(draws@v.reshape(-1, 3).sum(1)/n))
    return out


def panel(part: str, archive, files: dict) -> dict:
    blob = json.loads((DATA/f'crossing42_{part}.json').read_bytes())
    require(blob['inputs']['mqr/go.py'] == files['mqr/go.py'] and blob['part'] == part,
            'mismatched checker')
    rows = blob['panels']
    points = np.array([r['points'] for r in rows])
    ref = gaps(np.array([r['ownership'] for r in rows], np.int64), points)
    estimates = {m: gaps(archive[f'{part}_{m}_scores'], points) for m in VARIANTS}
    rng = np.random.default_rng(410928)
    draws = np.vstack([np.ones(120), rng.multinomial(120, np.full(120, 1./120), 2500)])

    def counts(a):
        return draws @ a.reshape(120, 360).sum(1)

    def mean(a):
        return interval(counts(a)/a.size)

    group_mix, group_rates = [], []
    result = {}
    for age, task in enumerate(('four', 'eight'), 1):
        target = (ref[:, 0]-ref[:, age]) / 1.e6
        y = choose(target, points)
        preds = {k: v[:, 0]-v[:, age] for k, v in estimates.items()}
        hits = {k: choose(v, points) == y for k, v in preds.items()}
        for key, h in hits.items():
            np.testing.assert_array_equal(h.reshape(120, 360).sum(1),
                                          archive[f'{part}_{key}_correct'][3*age])
        ok = hits['more']
        current = estimates['more'][:, 0]-ref[:, 0]/1.e6
        past = estimates['more'][:, age]-ref[:, age]/1.e6
        residual = current-past
        np.testing.assert_allclose(residual, preds['more']-target, atol=1.e-14, rtol=0.)
        require((np.abs(target[~ok]) <= np.abs(residual[~ok])+1.e-12).all(), 'gap bound')
        current_exact = choose(target-past, points) == y
        past_exact = choose(target+current, points) == y
        baseline = dict(now_mse=mean(current**2), past_mse=mean(past**2),
                        subtraction=mean(2*current*past), delta_mse=mean(residual**2),
                        teacher_strength=mean(target**2), now_exact=mean(current_exact),
                        past_exact=mean(past_exact), both_exact=mean(choose(target, points) == y),
                        now_exact_spoils=int((ok & ~current_exact).sum()),
                        past_exact_spoils=int((ok & ~past_exact).sum()))
        np.testing.assert_allclose(baseline['delta_mse'][0], baseline['now_mse'][0]
                                   + baseline['past_mse'][0]-baseline['subtraction'][0], atol=1.e-14)
        true_bin = margin_groups(target)
        den = np.stack([counts(g) for g in true_bin], axis=-1)
        require(np.min(den) > 0, 'empty margin bin')
        group_mix.append(den / ok.size)
        group_rates.append(np.stack([counts(g & ok) for g in true_bin], axis=-1) / den)
        masks = {f'true_{k}': g for k, g in zip(BINS, true_bin, strict=True)}
        masks.update({f'pred_{k}': g for k, g in zip(BINS, margin_groups(preds['more']), strict=True)})
        agree = hits['more_4101'] == hits['more_4102']
        masks.update(all=np.ones_like(ok), agree=agree, disagree=~agree)
        if task == 'four':
            masks.update(features(rows, points))
        report = {}
        for name, mask in masks.items():
            total = counts(mask)
            denom = np.where(total > 0, total, np.nan)
            val = counts(mask & ok)
            row = dict(n=int(total[0]), missed=int(total[0]-val[0]), accuracy=interval(val/denom),
                       error_fraction=interval((total-val)/counts(~ok)),
                       margin_mix=[int((g & mask).sum()) for g in true_bin])
            for control in ('repeat', 'more_cut', 'shape'):
                row[f'vs_{control}'] = interval((val-counts(mask & hits[control]))/denom)
            report[name] = row
        order = np.stack([hits[k] for k in VARIANTS[:6]])
        bounds = dict(seeds=ceilings(order[1:3], draws), three=ceilings(order[:3], draws),
                      six=ceilings(order, draws))
        by_opening = ok.reshape(120, 360).sum(1)
        result[task] = dict(temporal=baseline, groups=report, bounds=bounds,
                            teacher_ties=int((target == 0).sum()),
                            rounding_zone=int((np.abs(target) <= 2.e-6).sum()),
                            openings_at_80=int((by_opening >= 288).sum()),
                            right_by_opening=by_opening.tolist())
    change = decompose(np.stack(group_mix), np.stack(group_rates))
    result['eight_minus_four'] = {name: interval(x) for name, x in
                                  zip(('total', 'mix', 'within'), change.T, strict=True)}
    return result


def main() -> None:
    inputs = sources()
    with np.load(DATA/'crossing42_scaled.npz', allow_pickle=False) as z:
        result = {name: panel(name, z, inputs) for name in ('exam', 'online')}
    require(inputs == sources(), 'source drift')
    for name, report in result.items():
        print(name, report['four']['groups']['all'], report['eight_minus_four'])
    result['sources'] = inputs
    if OUT.exists():
        require(result == json.loads(OUT.read_bytes()), 'changed result')
    else:
        with OUT.open('x') as f:
            json.dump(result, f, indent=1, allow_nan=False)


if __name__ == '__main__':
    main()
