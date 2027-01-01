"""E6. Compare the online metric, write gates, prompts and held-out skills."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.bridge_online import CACHE, ROOT, curriculum, first_hit
from mqr.studies.bridge_board import labels
from mqr.studies.bridge_student import compress, unit
from mqr.studies.relay_arena import Arena, CUTOFFS, Episode, panel
from mqr.studies.relay_student import Learner, Query, design

QUESTIONS = ROOT/'.external/relay_language.npz'
ARMS = ('metric', 'one', 'plain', 'random', 'other', 'fresh',
        'full_write', 'last_token', 'unguarded', 'fixed4', 'conflict', 'conflict_free', 'fresh_fixed4')
FORMS = (0, 0, 1, 2)
TEST_LAGS = (2, 6, 10, 14, 18, 22, 26, 30)
OUT = ROOT/'analysis/results'


def load_inputs(width: int = 32) -> tuple[np.ndarray, dict]:
    """Frozen event lookup. Prompt PCA is not used, only observed individual cues."""
    with np.load(CACHE, allow_pickle=False) as data:
        events = compress(data['event'].reshape(200, -1).astype(float), 200,
                          width, .35).reshape(2, 100, width)
    with np.load(QUESTIONS, allow_pickle=False) as data:
        cue = data['cue'].astype(float)
        last = unit(data['question'].astype(float))
        # Use the same unmodified native margin and a fixed logit scale in every arm.
        prompts = {key: [[Query(v, float(b)*.5, float(s)*2) for v, b, s in zip(f, bf, sf)]
                         for f, bf, sf in zip(arr, data['base'], data['scale'])]
                   for key, arr in [('cue', cue), ('last', last)]}
    return events, prompts


def material(seed: int, event: np.ndarray) -> tuple:
    arena = Arena(seed, event)
    progress = panel(arena, TEST_LAGS)
    terminal = panel(arena, TEST_LAGS)
    batches = [[arena.draw((2, 6, 10, 6)[t % 4]) for t in range(n)]
               for n in (8, 8, 4, 4)]
    return progress, terminal, batches


def test_accuracy(model: Learner, q: Query, goal: int, data: tuple) -> float:
    x = design(data[1][model.search.selected])
    return float(np.mean(np.where(model.score(x, q) >= 0, 1, -1) == labels(data[0], goal)))


def train_window(model: Learner, ep: Episode, query: Query, rule: int) -> tuple:
    t0 = perf_counter()
    guess = np.where(model.score(design(ep.states[model.search.selected]), query) >= 0, 1, -1)
    infer = perf_counter()-t0
    committed = ep.commit(guess)
    ok = ep.grade(committed, rule)
    target = np.where(ok, guess, -guess)
    t0 = perf_counter()
    model.learn(ep.states, query, target)
    return target, int(ok.sum()), infer, perf_counter()-t0


def run(seed: int, axis: int, arm: str, prompts: dict, data: tuple, width: int = 32,
        *, shared: float = .25) -> tuple[Learner, dict]:
    if arm not in ARMS:
        raise ValueError(arm)
    source = {'one': 'related', 'fresh_fixed4': 'fresh'}.get(arm, arm)
    schedule = curriculum(seed, axis, source)
    forms = prompts['last' if arm == 'last_token' else 'cue']
    knowledge = arm if arm in ('one', 'plain', 'random') else 'two'
    gates = {'full_write': (0,), 'fixed4': (4,), 'fresh_fixed4': (4,)}.get(arm, CUTOFFS)
    model = Learner(width, seed=seed*2+axis, knowledge=knowledge,
                    guard=arm not in ('unguarded', 'conflict_free'),
                    gates=gates, shared=.75 if arm.startswith('conflict') else shared)
    progress, terminal, batches = data
    phases, bank = [], []
    infer_s, fit_s = 0., 0.
    for i, rule in schedule:
        if i == 2:
            # Install the old directions only once both priors are done.
            model.directions = bank.copy()
        curve = [test_accuracy(model, forms[0][rule], rule, progress)]
        hits = []
        for j, ep in enumerate(batches[i]):
            query = forms[FORMS[j % len(FORMS)]][rule]
            y, hit, inf, fit = train_window(model, ep, query, rule)
            hits.append(hit)
            infer_s += inf
            fit_s += fit
            curve.append(test_accuracy(model, forms[0][rule], rule, progress))
            for phase in phases:
                k = phase['rule']
                phase['track'].append(test_accuracy(model, forms[0][k], k, progress))
        if i < 3:
            t0 = perf_counter()
            if i < 2:
                model.directions = bank
            model.retain(ep.states, query, y, store_direction=i < 2)
            if i < 2:
                model.directions = []
            fit_s += perf_counter()-t0
        phases.append(dict(rule=rule, hits=hits, curve=curve, n80=first_hit(curve),
                           track=[curve[-1]]))

    # Terminal labels are isolated from the controller, including query binding.
    for phase in phases:
        r = phase['rule']
        phase['end'] = [test_accuracy(model, f[r], r, terminal) for f in forms]
        phase['slots'] = [model.route(f[r])[0] for f in forms]
    old, first, last = phases[:-2], phases[-2], phases[-1]
    retained = all(min(p['track']) >= .8 and p['track'][0]-min(p['track']) <= .05 and
                   p['end'][0] >= .8 for p in old)
    hit = first['n80']
    both = min(first['end'][0], last['end'][0]) >= .8
    joint = (retained and both and hit is not None and first['track'][-1] >= .8 and
             last['track'][0] >= .8)
    all_new_forms = min(min(p['end'][3:]) for p in phases) >= .8
    ops = model.log
    metrics = dict(wait=64 if hit is None else hit, passed=int(hit is not None),
                   pre=sum(first['hits'])/64, first=first['end'][0], second=last['end'][0],
                   h0=first['end'][3], h1=first['end'][4], h2=first['end'][5],
                   heldout=float(np.mean(first['end'][3:])), both=int(both),
                   keep=int(retained) if old else None, joint=int(joint) if old else None,
                   robust=int(joint and all_new_forms) if old else None,
                   forgetting=max((p['track'][0]-min(p['track']) for p in old), default=None),
                   old=float(np.mean([p['end'][0] for p in old])) if old else None,
                   length=sum(z['step'] for z in ops), accepted=sum(z['step'] > 1e-10 for z in ops),
                   projected=sum(z['projected'] for z in ops),
                   infer_us=1e6*infer_s/model.n, update_us=1e6*fit_s/len(ops))
    row = dict(seed=seed, axis=axis, arm=arm, metrics=metrics, phases=phases,
               gate=model.search.selected, risks=model.search.risk, updates=ops, cost=model.cost())
    return model, row


def summarize(rows: list[dict]) -> dict:
    seeds = sorted(set(r['seed'] for r in rows))
    index = {(r['arm'], r['seed'], r['axis']): r for r in rows}
    if len(index) != len(rows) or len(rows) != len(ARMS)*len(seeds)*2:
        raise ValueError('Incomplete pairs or duplicate records')
    rng = np.random.default_rng(6243)
    groups = [np.flatnonzero(np.asarray(seeds) % 2 == v) for v in (0, 1)]
    samples = np.hstack([rng.choice(group, (10000, len(group))) for group in groups])
    out = {}
    for arm in ARMS:
        records = [index[arm, seed, a] for seed in seeds for a in (0, 1)]
        out[arm] = {k: float(np.mean([r['metrics'][k] for r in records]))
                    for k, value in records[0]['metrics'].items() if value is not None}
        out[arm]['gates'] = {k: sum(r['gate'] == k for r in records) for k in CUTOFFS}
        out[arm]['hit_curve'] = [
            sum(r['metrics']['passed'] and r['metrics']['wait'] <= n for r in records)
            for n in range(0, 65, 16)]
        if arm not in ('fresh', 'fresh_fixed4'):
            out[arm]['both_axes_joint'] = sum(all(index[arm, s, a]['metrics']['joint']
                                                   for a in (0, 1)) for s in seeds)
        out[arm]['minus_metric'] = {}
        for k in ('wait', 'first', 'joint', 'heldout', 'forgetting'):
            if k not in out[arm]:
                continue
            delta = np.array([r['metrics'][k]-index['metric', r['seed'], r['axis']]['metrics'][k]
                              for r in records]).reshape(-1, 2).mean(1)
            bounds = np.quantile(delta[samples].mean(1), [.025, .975])
            out[arm]['minus_metric'][k] = [float(delta.mean()), *bounds.tolist()]
    for a, b in [('conflict', 'conflict_free'), ('metric', 'fresh'), ('metric', 'other')]:
        records = [(index[a, s, ax]['metrics'], index[b, s, ax]['metrics'])
                   for s in seeds for ax in (0, 1)]
        gain = [(y['wait']-x['wait'])/y['wait'] for x, y in records
                if x['passed'] and y['passed'] and y['wait']]
        diff = dict(gain_pairs=len(gain), conditional_gain=float(np.mean(gain)) if gain else None)
        for k in ('wait', 'first', 'joint', 'heldout', 'forgetting', 'old'):
            if k not in out[b]:
                continue
            delta = np.array([x[k]-y[k] for x, y in records]).reshape(-1, 2).mean(1)
            bounds = np.quantile(delta[samples].mean(1), [.025, .975])
            diff[k] = [float(delta.mean()), *bounds.tolist()]
        out[a]['paired_minus_'+b] = diff
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dev', action='store_true')
    args = parser.parse_args()
    event, prompts = load_inputs()
    start = perf_counter()
    rows = []
    for seed in (range(6101, 6105) if args.dev else range(6501, 6533)):
        data = material(seed, event)
        for axis in range(2):
            for arm in ARMS:
                _, row = run(seed, axis, arm, prompts, data)
                rows.append(row)
    for row in rows:
        expected = 128 if row['arm'].startswith('fresh') else 384
        if row['cost']['labels'] != expected:
            raise RuntimeError('Teaching budget mismatch')
    out = summarize(rows)
    for arm, t in out.items():
        print(arm, t['gates'], *(round(t.get(k, -1), 4) for k in
              ('wait', 'passed', 'first', 'old', 'joint', 'h0', 'h1', 'h2', 'projected')))
    paths = [Path(__file__), ROOT/'mqr/studies/relay_student.py', ROOT/'mqr/studies/relay_arena.py',
             CACHE, QUESTIONS, ROOT/'analysis/relay_plan.md']
    report = dict(summary=out, seconds=perf_counter()-start, rows=rows,
                  hashes={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in paths})
    name = 'relay_online_dev' if args.dev else 'relay_online'
    (OUT/f'{name}.json').write_text(json.dumps(report, allow_nan=False, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    main()
