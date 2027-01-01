"""Paired, seed-based results for the E10 continuation study. No trial selection."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCOPES = dict(all=list(range(15)), extra=[1]+list(range(3, 15)), first=[0, 2],
              single=list(range(6)), double=list(range(6, 15)), noise=[15])
DRAWS = np.random.default_rng(10181).integers(32, size=(10000, 32))


def ci(x: np.ndarray) -> list:
    if x.shape != (32,) or not np.isfinite(x).all():
        raise ValueError('Each independent student contributes once')
    return [float(x.mean()), *np.quantile(x[DRAWS].mean(1), [.025, .975]).tolist()]


def row(lesson: dict, rule: list) -> dict:
    d, steps, curve = lesson['decision'], lesson['trace'], lesson['curve']
    t, p, h = lesson['accuracy']
    added = d['code'] != 0
    if sum(w['completed'] for w in steps) != 192 or sum(w['n'] for w in steps) != d['paid']:
        raise ValueError('Incomplete billing')
    n80 = next((r['n'] for r in curve if r['acc'] >= .80), None)
    groups = {i//4 for i in rule[0]}
    old = set(lesson['previous'])
    return dict(t=t, p=p, h=h, qualified=int(added and min(t, p) >= .90),
                all_forms=int(added and min(t, p, h) >= .90), published=int(added),
                expand=int(d['action'] == 'expand'), wake=int(d['action'] == 'wake'),
                reuse=int(d['action'] == 'reuse'), step=d['step'], labels=d['paid'],
                need_expand=int(bool(groups-old)), unnecessary=int(d['action'] == 'expand' and groups <= old),
                right_support=int(added and set(d['stored']) >= groups),
                n80_capped=16 if n80 is None else n80, reached=int(n80 is not None),
                after4=curve[2]['acc'], after8=curve[4]['acc'], final_fit=curve[-1]['acc'],
                online=sum(s['correct_first'] for s in steps)/192,
                joint=sum(s['correct_both'] for s in steps)/192,
                pre_bytes=512*len(old), trial_bytes=lesson['train_peak'])


def student(run: dict, item: dict) -> dict:
    lessons = [row(l, spec) for l, spec in zip(run['lessons'], item['rules'], strict=True)]
    summary = {scope: {k: float(np.mean([lessons[i][k] for i in idx])) for k in lessons[0]}
               for scope, idx in SCOPES.items()}
    cost = run['cost']
    if cost['paid'] != sum(l['labels'] for l in lessons):
        raise ArithmeticError('Accounting mismatch')
    summary['flow'] = dict(**cost, total_paid=cost['paid']+item['base_paid'],
                           full=int(all(r['all_forms'] for r in lessons[:15]) and not lessons[15]['published']),
                           max_drift=max(t['decision']['drift'] for t in run['lessons']),
                           actions=sum(s['actions'] for s in run['old'].values()),
                           old_flips=sum(s['flips'] for s in run['old'].values()),
                           published=sum(r['published'] for r in lessons),
                           wake=sum(r['wake'] for r in lessons), reuse=sum(r['reuse'] for r in lessons),
                           extensions=sum(r['expand'] for r in lessons),
                           unnecessary=sum(r['unnecessary'] for r in lessons),
                           closure=int(bool(run['closure'] and run['closure']['folded'])),
                           baseline_bytes=item['source_bytes'])
    return summary


def evaluate(data: list) -> dict:
    modes = [run['mode'] for run in data[0]['results']]
    samples, stats = [], {}
    for item in data:
        if [run['mode'] for run in item['results']] != modes:
            raise ValueError('Unpaired strategies')
        samples.append({run['mode']: student(run, item) for run in item['results']})
    for mode in modes:
        stats[mode] = {g: {k: np.array([s[mode][g][k] for s in samples]) for k in row0}
                       for g, row0 in samples[0][mode].items()}
    means = {m: {g: {k: float(v.mean()) for k, v in row0.items()} for g, row0 in v0.items()}
             for m, v0 in stats.items()}
    comparisons = {}
    for a, b in [('grow', 'locked'), ('grow', 'fixed'), ('grow', 'compact'), ('grow', 'plain'),
                 ('active', 'grow')]:
        comparisons[a+'-'+b] = {g: {k: ci(v-stats[b][g][k]) for k, v in z.items()}
                                 for g, z in stats[a].items()}
    agreement = {}
    for mode in ('fixed', 'compact', 'plain', 'active'):
        eq = changes = n = 0
        for item in data:
            base = item['results'][modes.index('grow')]['lessons']
            other = item['results'][modes.index(mode)]['lessons']
            for x, y in zip(base, other):
                eq += int(x['actions'] == y['actions'])
                for u, v in zip(x['actions'], y['actions']):
                    changes += sum(a != b for a, b in zip(u, v))
                    n += len(u)
        agreement[mode] = dict(equal_lessons=eq, moves=n, changes=changes)
    return dict(means=means, delta=comparisons, values=samples, vs_grow=agreement,
                roots=[dict(seed=x['seed'], root=x['root'], bill=x['base_paid'],
                            checkpoint=x['results'][modes.index('grow')]['checkpoint']) for x in data],
                plan=data[0]['setup'], scopes=SCOPES)


def main() -> None:
    data = [json.loads((ROOT/f'.external/orbit_{seed}.json').read_text()) for seed in range(9301, 9333)]
    digest = hashlib.sha256((ROOT/'analysis/orbit_plan.md').read_bytes()).hexdigest()
    if any(x['setup'] != digest for x in data):
        raise ValueError('Different study plan')
    report = evaluate(data)
    (ROOT/'analysis/results/orbit_summary.json').write_text(json.dumps(report, allow_nan=False,
                                                                        separators=(',', ':')))
    for mode, z in report['means'].items():
        print(mode, {k: round(z['all'][k], 4) for k in ('t', 'h', 'qualified', 'after4', 'after8',
                                                         'reached', 'n80_capped', 'online', 'joint')})
        print('  flow', {k: round(z['flow'][k], 4) for k in ('paid', 'published', 'extensions', 'full',
                                                             'wake', 'reuse', 'unnecessary', 'seconds')})
    print(report['vs_grow'])
    for mode, z in report['delta'].items():
        print(mode, 'extra', z['extra']['qualified'], 'all', z['all']['qualified'], z['all']['after8'])


if __name__ == '__main__':
    main()
