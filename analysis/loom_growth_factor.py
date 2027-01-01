"""Policy contrasts and diagnostic first-attempt replays conditional on paid alarms."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from analysis.loom_growth import GROUPS, SUMMARY, compare, measures
from analysis.loom_growth_check import evidence, prior, unpack
from experiments.loom_growth_factor import (
    NAMES, OUT, RESULT, SEEDS, checked, inputs, load,
)

DEST = RESULT.with_name('loom_growth_factor_check.json')
METHODS = ('archive', 'scratch', *NAMES)


def mass(name: str, history: list) -> np.ndarray:
    """Reconstruct only from admitted (band,phase) IDs, without reading the new task."""
    if not history or name in ('archive', 'scratch'):
        return prior(name, history, 72)
    z = np.bincount(history, minlength=72).astype(float)
    z /= z.sum()
    colors = z.reshape(3, 24).sum(axis=1)
    freq = z.reshape(3, 24).sum(axis=0)
    u = np.full(72, .25/72)
    if name == 'independent':
        return u + .25*(colors.repeat(24)*np.tile(freq, 3)) + .5*np.tile(freq, 3)/3
    if name == 'program':
        return u + .75*z
    if name == 'rotated':
        return np.concatenate([np.roll(chunk, 1) for chunk in
                               np.split(prior('archive', history, 72), 3)])
    if name == 'set':
        return u + .75*np.tile(freq > 0, 3)/(3*np.count_nonzero(freq))
    if name == 'offset':
        return u + .75*np.tile(freq, 3)/3
    raise ValueError(name)


def check_first_passage(log: dict, name: str, sign: np.ndarray, y: np.ndarray) -> None:
    """Check every intervention against all prior paid labels and analytic responses."""
    actual = unpack(log['actions'])
    probes = unpack(log['probe'])
    assert (actual == y).sum() == log['hits']
    previous, alarm = [], []
    route = spent = pos = 0
    for start, end, selected in log['rounds']:
        assert pos == start and not probes[start:end].any()
        weights = mass(name, previous)
        assert abs(weights.sum()-1.) < 1.e-12
        for j in range(start, end):
            s = sign[j]
            assert bool(weights@(2.*s-1.) > 0) == actual[j]
            receipt = actual[j] == y[j]
            weights *= np.where(s == (actual[j] == receipt), 1.9, .1)
            spent += 1
            if j < end-1:
                assert weights.max() < 50. and spent < 512
        if weights.max() >= 50:
            route = int(weights.argmax())
            assert selected == route
            previous.append(route)
        else:
            assert selected < 0 and (end-start == 24 or end == 1024 or spent == 512)
        pos = end
        next_probe = end+3
        errors = []
        while pos < len(y):
            assert actual[pos] == sign[pos, route]
            assert probes[pos] == (spent < 512 and pos == next_probe)
            if probes[pos]:
                spent += 1
                errors = (errors+[actual[pos] != y[pos]])[-4:]
                next_probe = pos+(1 if any(errors) else 4)
                if sum(errors) == 2:
                    alarm.append(pos)
                    pos += 1
                    break
            pos += 1
    assert spent == log['paid'] <= 512 and alarm == log['alarms']
    if pos < len(y):
        assert spent == 512 and not probes[pos:].any() and np.all(actual[pos:] == sign[pos:, route])


def locked(name: str, entry: dict, responses: np.ndarray, truth: np.ndarray,
           table: np.ndarray) -> dict:
    """Same historical archive, alarm start, budget to date and potential observations."""
    run = entry['paths']['archive']
    rounds = run['rounds']
    paid = unpack(run['probe'])
    for a, b, _ in rounds:
        paid[a:b] = True
    edges = np.r_[0, np.cumsum(entry['lengths'])]
    rows = {}
    for j in GROUPS['valid']:
        target = entry['programs'][j]
        a, b = edges[j:j+2]
        begins = [start for start, _, _ in rounds if a <= start < b]
        opening = begins[0] if begins else a
        history = [k for _, end, k in rounds if end <= opening and k >= 0]
        route = history[-1] if history else 0
        weights = mass(name, history)
        prior_ratio = weights[target] * 72
        cap = min(b-opening, 24, 512-int(paid[:opening].sum())) if begins else 0
        when, payments = 25, 0
        for k in range(opening, opening+cap):
            signs = responses[k]
            answer = bool(weights@(2.*signs-1.) > 0)
            correct = answer == truth[k]
            weights *= np.where(signs == (correct == answer), 1.9, .1)
            payments += 1
            if weights.max() >= 50:
                route = int(weights.argmax())
                if route == target:
                    when = payments
                break
        rows[j] = dict(first=when, paid=payments, success=int(when < 25),
                       score=table[route, target], missing=int(not begins),
                       prior_mass_ratio=prior_ratio)
    return {f'{group}_{k}': float(np.mean([rows[j][k] for j in members]))
            for group, members in GROUPS.items() if group not in ('early', 'late')
            for k in rows[0]}


def summarize(rows: dict) -> dict:
    keys = list(rows['archive'][0])
    arr = {name: np.array([[float(item[k]) for k in keys] for item in values])
           for name, values in rows.items()}
    n = len(SEEDS)
    resampled = np.random.default_rng(324711).integers(n, size=(10000, n))
    weights = np.stack([np.bincount(row, minlength=n) for row in resampled])/n
    pairs = [('archive', other) for other in METHODS if other != 'archive']
    pairs += [('set', 'offset'), ('offset', 'scratch')]
    return dict(means={k: dict(zip(keys, a.mean(0).tolist())) for k, a in arr.items()},
                diff={a+'-'+b: compare(arr[a], arr[b], keys, weights) for a, b in pairs})


def main() -> None:
    original = json.loads(RESULT.read_bytes())
    counterfactual = json.loads(OUT.read_bytes())
    assert counterfactual['sources'] == inputs()
    env = load()
    table = np.array(original['exams']['spin']) / 1536
    full = {name: [] for name in METHODS}
    trials = {name: [] for name in METHODS}
    for seed in SEEDS:
        row = original['records'][str(seed)]
        row['paths'].update(counterfactual['records'][str(seed)])
        batch = checked(seed, env)
        y = batch[4]
        x = evidence(batch)['spin']
        for name in METHODS:
            if name in NAMES:
                check_first_passage(row['paths'][name], name, x, y)
            raw, _, _ = measures(row, name, table, y)
            fields = ['paid', 'probe', 'fit', 'action', 'saturated', 'exhausted']
            fields += [grp+'_'+k for grp in ('new', 'novel', 'returns')
                       for k in ('n80', 'action', 'score', 'paid', 'final')]
            full[name].append({k: raw[k] for k in fields})
            trials[name].append(locked(name, row, x, y, table))
    data = dict(sources={p.name: sha256(p.read_bytes()).hexdigest()
                         for p in (SUMMARY, OUT, Path(__file__))},
                stream=summarize(full), controlled=summarize(trials))
    if DEST.exists():
        assert json.loads(DEST.read_bytes()) == data
    else:
        with DEST.open('x') as f:
            json.dump(data, f, separators=(',', ':'), allow_nan=False)
    for name in METHODS:
        v = data['stream']['means'][name]
        z = data['controlled']['means'][name]
        print(name, *(round(v[k], 4) for k in ('paid', 'novel_n80', 'returns_score')),
              *(round(z[k], 4) for k in ('novel_first', 'novel_success', 'novel_prior_mass_ratio')))


if __name__ == '__main__':
    main()
