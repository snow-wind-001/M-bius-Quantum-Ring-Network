"""Teacher-side diagnostics, computed only after the independent label replay."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from analysis.loom_growth_check import DEST, RESULT, unpack
from experiments.loom_growth_games import FRESH, NOVEL, RETURN, SEEDS, checked, load

SUMMARY = DEST.with_name('loom_growth_summary.json')
GROUPS = dict(novel=NOVEL, early=NOVEL[:4], late=NOVEL[4:], returns=RETURN,
              new=FRESH, valid=sorted(FRESH+NOVEL+RETURN))
OLD = [0, 2, 1]
TIME = [0, 4, 8, 12, 16, 24, 32, 40, 64, 80]


def course(scores: np.ndarray, choices: np.ndarray, fees: np.ndarray,
           probes: np.ndarray, empty: np.ndarray) -> dict:
    """A score is evaluated before the first action and after each subsequent receipt."""
    assert len(scores) == len(fees)+1
    success = scores >= .8
    hits = np.flatnonzero(success)
    costs = np.r_[0, fees.cumsum()]
    first = int(costs[hits[0]]) if len(hits) else 81
    failed = np.flatnonzero(~success)
    stable = 81 if not success[-1] else (0 if not len(failed) else int(costs[failed[-1]+1]))
    return dict(action=choices.mean(), first8=choices[:8].mean(), start=scores[0],
                score=scores[-1], final=int(success[-1]), ever=int(bool(len(hits))),
                n80=first, sustained=stable, paid=int(costs[-1]), probe=int(probes.sum()),
                fit=int(costs[-1]-probes.sum()), depleted=int(empty.any()))


def measures(raw: dict, name: str, table: np.ndarray, y: np.ndarray) -> tuple:
    """External hidden labels are used only for diagnostics."""
    log = raw['paths'][name]
    choice = unpack(log['actions']) == y
    probe = unpack(log['probe'])
    fees = probe.copy()
    rule = np.array(raw['programs'])
    ends = np.r_[0, np.cumsum(raw['lengths'])]
    phase = np.repeat(np.arange(16), raw['lengths'])
    official = np.zeros(len(y)+1, dtype=int)
    events = Counter()
    alarms = np.array(log['alarms'], dtype=int)
    registered = set()
    owned = {0, 1, 2} if name in ('fixed', 'queue') else {0}
    for begin, end, winner in log['rounds']:
        assert not fees[begin:end].any()
        fees[begin:end] = True
        events['rounds'] += 1
        intact = phase[begin] == phase[end-1]
        active = int(official[begin])
        target = rule[phase[end-1]]
        events['mixed'] += int(not intact)
        events['full_null'] += int(intact and target < 0)
        if winner < 0:
            events['unfinished' if winner == -2 else 'rejected'] += 1
            events['reject_intact_valid'] += int(intact and target >= 0 and winner == -1)
            continue
        official[end:] = winner
        events['admitted'] += 1
        events['repeat'] += int(winner in registered)
        registered.add(winner)
        grown = winner//24 not in owned
        events['growth'] += int(grown)
        events['invalid_growth'] += int(grown and winner != target)
        if target < 0:
            events['null_admission'] += 1
            events['null_intact_admission'] += int(intact)
        else:
            events['wrong'] += int(winner != target)
            if target == winner:
                events['same' if winner == active else
                       'reuse' if winner//24 == active//24 else
                       'growth_ok' if grown else 'wake'] += 1
        owned.add(winner//24)
    events['alarms'] = len(alarms)
    events['null_alarms'] = sum(int(rule[phase[j]] < 0) for j in alarms)
    events['false_alarms'] = sum(int(rule[phase[j]] == official[j]) for j in alarms)
    events['correct_probes'] = int(np.sum(probe & (official[:-1] == rule[phase])))
    assert fees.sum() == log['paid']
    depleted = np.r_[0, fees.cumsum()[:-1]] >= 512
    courses = {}
    delays, drops, maximum, memory_after = [], [], [], []
    for i in GROUPS['valid']:
        p = rule[i]
        a, b = ends[i:i+2]
        scores = table[official[a:b+1], p]
        courses[i] = course(scores, choice[a:b], fees[a:b], probe[a:b], depleted[a:b])
        if i > 0:
            triggered = alarms[(alarms >= a) & (alarms < b)]
            inflight = any(begin < a < end for begin, end, _ in log['rounds'])
            pending = bool(a-1 in alarms)
            ready = official[a] == p
            events['pending_switch'] += int(inflight or pending)
            events['ready_switch'] += int(ready)
            events['no_alarm'] += int(not len(triggered))
            needed = not (inflight or pending or ready)
            events['needs_alarm'] += int(needed)
            if needed:
                if not len(triggered):
                    events['missed'] += 1
                else:
                    delays.append(int(triggered[0]-a+1))
                    events['detect_delay'] += delays[-1]
                    events['detected'] += 1
            events['no_alarm_fail'] += int(not len(triggered) and scores[-1] < .8)
        start_owned = {0, 1, 2} if name in ('fixed', 'queue') else {0}
        start_owned.update(k//24 for _, e, k in log['rounds'] if e <= a and k >= 0)
        target_kind = ('reuse' if p//24 == official[a]//24 else
                       'wake' if p//24 in start_owned else 'grow')
        events['need_'+target_kind] += 1
        events['achieve_'+target_kind] += int(official[b] == p)
        memory_after.append(np.mean(scores >= .8))
    for r, c in zip(RETURN, OLD):
        assert rule[r] == rule[c]
        prior = courses[c]['score']
        drops.append(max(0., prior-courses[r]['score']))
        later = table[official[ends[c+1]:], rule[c]]
        maximum.append(max(0., prior-later.min()))
    resources = log['resources']
    summary = dict(paid=log['paid'], probe=probe.sum(), fit=fees.sum()-probe.sum(),
                   action=choice.mean(), saturated=int(log['paid'] == 512),
                   exhausted=int(depleted.sum()), on_old=np.mean(drops),
                   max_drop=np.mean(maximum), old_first=np.mean([courses[j]['score'] for j in OLD]),
                   histories=resources['histories'], shadow=resources['shadow'],
                   held=resources['held']/1024, created=resources['created'], final=resources['final'],
                   degree=resources['peak'], ready_fraction=np.mean(memory_after),
                   alarm_delay=sum(delays)/max(1, len(delays)))
    for group, members in GROUPS.items():
        for k in courses[0]:
            summary[group+'_'+k] = np.mean([courses[j][k] for j in members])
        for t in TIME:
            summary[group+f'_by{t}'] = np.mean([courses[j]['n80'] <= t for j in members])
        events[group+'_never'] = sum(1-courses[j]['ever'] for j in members)
        events[group+'_failed'] = sum(1-courses[j]['final'] for j in members)
    return summary, events, courses


def compare(a: np.ndarray, b: np.ndarray, keys: list, weight: np.ndarray) -> dict:
    diff = a-b
    bounds = np.percentile(weight@diff, [2.5, 97.5], axis=0)
    return dict(zip(keys, np.vstack([diff.mean(axis=0), bounds]).T.tolist()))


def summary(data: dict, environment: dict) -> dict:
    tables = {key: np.array(rows)/1536. for key, rows in data['exams'].items()}
    names = list(data['records'][str(SEEDS[0])]['paths'])
    records = {name: [] for name in names}
    ratios = []
    for seed in SEEDS:
        raw = data['records'][str(seed)]
        y = checked(seed, environment)[4]
        for name in names:
            t = tables.get('bits' if name == 'queue' else name, tables['spin'])
            records[name].append(measures(raw, name, t, y))
        for j in NOVEL:
            fresh = records['scratch'][-1][2][j]['n80']
            experienced = records['archive'][-1][2][j]['n80']
            if 0 < fresh <= 80 and experienced <= 80:
                ratios.append(1-experienced/fresh)
    n = len(SEEDS)
    sample = np.random.default_rng(324009).integers(n, size=(10000, n))
    weights = np.stack([np.bincount(row, minlength=n) for row in sample])/n
    matrix, result = {}, {}
    timeline = ['paid','probe','n80','sustained','action','score','final','depleted']
    for name, series in records.items():
        counters = Counter()
        for _, item, _ in series:
            counters.update(item)
        keys = list(series[0][0])
        x = np.array([[r[0][k] for k in keys] for r in series], dtype=float)
        matrix[name] = x
        def temporal(group):
            return np.stack([x[:, keys.index(group+'_'+k)] for k in timeline], 1)
        trend = compare(temporal('late'), temporal('early'), timeline, weights)
        by_course = {str(j+1): [float(np.mean([r[2][j][k] for r in series])) for k in timeline]
                     for j in GROUPS['valid']}
        periods = np.array([[s[name][k] for k in ('fit','probe','free')]
                            for s in data['times'].values()])
        seconds = periods.mean(0)
        volume = [x[:, keys.index(k)].mean() for k in ('fit','probe')]
        timing = seconds/np.array(volume+[1024-sum(volume)])*1e6
        result[name] = dict(mean=dict(zip(keys, x.mean(0).tolist())), counters=dict(counters),
                            timeline=by_course, change=trend, ms_student=seconds.sum()*1000,
                            us_fit_probe_free=timing.tolist())
    selected = ['paid','probe','fit','action','saturated','exhausted','on_old','max_drop',
                'histories','shadow','held','created']
    selected += [f'{g}_{k}' for g in ('novel','returns','valid','new') for k in
                 ('n80','sustained','paid','probe','action','first8','score','final','ever')]
    diffs = {name: {k:v for k,v in compare(matrix['archive'], arr, keys, weights).items()
                    if k in selected} for name, arr in matrix.items() if name != 'archive'}
    return dict(summary=result, contrasts=diffs, columns=timeline,
                conditional_transfer=dict(n=len(ratios), gain=float(np.mean(ratios))))


def main() -> None:
    replay = json.loads(DEST.read_bytes())
    assert replay['hashes'][RESULT.name] == sha256(RESULT.read_bytes()).hexdigest()
    data = json.loads(RESULT.read_bytes())
    output = summary(data, load())
    output['sources'] = {p.name: sha256(p.read_bytes()).hexdigest() for p in (DEST, Path(__file__))}
    if SUMMARY.exists():
        assert json.loads(SUMMARY.read_bytes()) == output
    else:
        with SUMMARY.open('x') as f:
            json.dump(output, f, separators=(',', ':'), allow_nan=False)
    for name, stats in output['summary'].items():
        print(name, *(round(stats['mean'][k], 4) for k in
                      ('paid','novel_n80','novel_action','returns_score','on_old')))


if __name__ == '__main__':
    main()
