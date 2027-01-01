"""Independent ledger checks, paired effects and fixed-share bounds for E26."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math

import numpy as np

from analysis.sail_summary import paired
from experiments import sounder_fund, sounder_study
from experiments.sounder_study import ROOT, OUT
from mqr.studies.sounder_agent import SHARE, EXPERTS
from mqr.studies.sounder_fund import allowance

PAIRS = dict(study=[('learn', a) for a in sounder_study.ARMS[1:]],
             stress=[('learn'+n, a+n) for n in ('16', '48') for a in ('off', 'soft', 'equal')],
             fund=[('review', 'learn'), ('hold', 'off')] +
                  [(p+n, 'fixed'+n) for n in ('18', '20') for p in ('roll', 'pool')] +
                  [(p+n, 'learn') for n in ('18', '20') for p in ('roll', 'pool', 'fixed')])


def belief(ledger: list[dict], learn: bool) -> dict:
    credit = np.full((2, 4), .25)
    evidence = np.zeros_like(credit)
    lengths = [0, 0]
    error = 0.
    values = {}
    for r in ledger:
        j = r['context']
        assert np.allclose(r['before'], credit[j], rtol=0., atol=1.e-10)
        log_ratio = np.asarray(r['ratio'])
        posterior = credit[j] * np.exp(log_ratio)
        error = max(error, abs(posterior.sum() - 1.))
        lengths[j] += 1
        evidence[j] += log_ratio
        if learn:
            credit[j] = (1. - SHARE) * posterior / posterior.sum() + SHARE / 4.
            regret = evidence[j].max()
            bound = math.log(4) - (lengths[j]-1)*math.log(1.-SHARE+SHARE/4.)
            assert regret <= bound + 1.e-9
    assert error < 1.e-9
    for j in range(2):
        for k, name in enumerate(EXPERTS):
            values[f'w{j}_{name}'] = credit[j, k]
            values[f'cost{j}_{name}'] = evidence[j, k]
        values[f'gap{j}'] = evidence[j].max()
        values[f'bound{j}'] = (math.log(4)-(lengths[j]-1)*math.log(1.-SHARE+SHARE/4.)
                              if lengths[j] else 0.)
    return dict(values, normalization=error)


def summarize(row: dict, common: bool = False) -> dict:
    ledger = row['ledger']
    assert row['fees'] == sum(r['fee'] for r in ledger) == row['meter']['paid']
    assert sum(r['accepted'] for r in ledger) == row['meter'].get('accepted', 0)
    assert row['drift'] <= 1.e-8 and len(row['blind']) == 6
    ls = [r for r in ledger if not common or r['i'] >= 8]
    fresh = [r for r in ls if r['kind'] in ('regular', 'exception')]
    assert len(fresh) == (88 if common or ledger[0]['i'] == 8 else 96)
    data = dict(total=row['fees'], prereq=sum(r['fee'] for r in ledger if r['i'] < 8),
                after=sum(r['fee'] for r in ledger if r['i'] >= 8), paid=np.mean([r['fee'] for r in fresh]),
                errors=sum(r['accepted']*(1-r['formal']) for r in ls),
                certified=sum(r['accepted'] for r in ls),
                protected=sum(r['accepted']*r['lost'] for r in ls), old=sum(r['lost'] for r in ls),
                stop=sum(r.get('review', 0) for r in ls),
                wrong_stop=sum(r.get('review', 0)*(1-r['formal']) for r in ls),
                online=sum(r['hits'] for r in fresh)/(48*len(fresh)), formal=np.mean([r['formal'] for r in fresh]),
                start=np.mean([r['curve'][0] == '1' for r in fresh]),
                seconds=row['seconds'], path=row['path'], drift=row['drift'])
    for key in ('auxiliary', 'reserved', 'formal', 'peak_open', 'peak_reserve'):
        if key in row:
            data['bytes_'+key] = row[key]
    for k in ('same', 'change', 'regular', 'exception'):
        group = [r for r in ls if r['kind'] == k]
        data[k] = np.mean([r['formal'] for r in group])
        data['bill_'+k] = sum(r['fee'] for r in group)
    for k in ('new_A', 'B', 'A'):
        scores = [t[k] for t in row['blind'][int(k == 'B'):]]
        q = np.array([[int(a) for a in s] for s in scores])
        rates = q.mean(1)
        data[k] = rates[-1]
        data['F_'+k] = rates[0]-rates.min()
        data['forgot_'+k] = int(((q[0] == 1) & (q.min(0) == 0)).sum())
    data['forget'] = (data['F_new_A'] + data['F_B']) / 2.
    initial = []
    for stage in range(6):
        g = [r for r in fresh if r['stage'] == stage]
        data[f's{stage}_paid'] = np.mean([r['fee'] for r in g])
        data[f's{stage}_formal'] = np.mean([r['formal'] for r in g])
        if stage:
            initial.extend(g[:3])
    data['switch'] = np.mean([r['fee'] for r in initial])
    data['switch_formal'] = np.mean([r['formal'] for r in initial])
    data['later_gain'] = (data['s0_paid'] + data['s1_paid'] - data['s4_paid'] - data['s5_paid']) / 2
    data['end'] = (data['s4_formal'] + data['s5_formal']) / 2
    first, stay = [], []
    for r in fresh:
        a = r['curve']
        first.append(a.find('1') if '1' in a else 49)
        stay.append(a.rfind('0')+1 if a.endswith('1') and r['formal'] else 49)
    for k, x in [('first', first), ('stay', stay)]:
        data[k] = np.mean([v if v != 49 else r['cap']+1 for v, r in zip(x, fresh, strict=True)])
        data[k+'_49'] = np.mean(x)
        data[k+'_miss'] = x.count(49)
        for t in (0, 8, 16, 24, 32, 48):
            data[f'{k}_{t}'] = np.mean(np.asarray(x) <= t)
    return data


def comparison(x: list, y: list, school: str) -> dict:
    effects = {k: paired([a[k]-b[k] for a, b in zip(x, y, strict=True)]) for k in x[0] if k in y[0]}
    ok = bool(effects['total'][2] < 0 and effects['formal'][1] >= -.01 and effects['online'][1] >= -.01
              and effects['forget'][2] <= .02 and all(not r['protected'] for r in x))
    if school == 'review':
        ok = bool(ok and effects['change'][1] >= -.02)
    if school == 'budget':
        ok = bool(effects['formal'][1] > 0 and effects['online'][1] >= -.01 and all(not r['protected'] for r in x))
    return dict(delta=effects, success=ok, save=sum(a['total'] < b['total'] for a, b in zip(x, y)),
                joint=sum(int(a['total'] < b['total'] and a['online'] >= b['online']
                              and a['formal'] >= b['formal']) for a, b in zip(x, y)))


def verify(name: str, replay: bool = True) -> dict:
    path = OUT/f'sounder_{name}.json'
    d = json.loads(path.read_text())
    fund = name == 'fund'
    assert d['inputs'] == (sounder_fund.inputs() if fund else sounder_study.lock())
    start = dict(study=26101, stress=26201, fund=26301)[name]
    assert list(map(int, d['rows'])) == list(range(start, start+32))
    rows = list(d['rows'].values())
    methods = list(rows[0])
    scores = {k: [] for k in methods}
    control = {k: [] for k in methods if k.startswith(('learn', 'equal')) and not fund}
    games = replayed = 0
    for seed, one in enumerate(rows, start):
        assert list(one) == methods
        tasks, _ = sounder_study.schedule(seed)
        for arm, row in one.items():
            limit = int(arm[-2:]) if name == 'stress' else 0
            caps = sounder_study.caps(seed, len(tasks), limit)
            if seed == start and replay:
                rerun = (sounder_fund.run((seed, arm)) if fund else sounder_study.run(
                    (seed, arm[:-2] if limit else arm, limit)))[-1]
                for k in row:
                    if k != 'seconds':
                        assert row[k] == rerun[k], (name, arm, k)
                replayed += len(row['ledger'])*3
            if arm in control:
                control[arm].append(belief(row['ledger'], arm.startswith('learn')))
            paid = 0
            for i, r in enumerate(row['ledger'], 8 if arm == 'late' else 0):
                if fund:
                    p, n = ('fixed', 48) if arm in sounder_fund.ARMS[:4] else (arm[:-2], int(arm[-2:]))
                    caps[i] = allowance(p, n, len(tasks), i, paid)
                assert r['i'] == i and r['stage'] == tasks[i].stage and r['kind'] == tasks[i].kind
                assert r['cap'] == caps[i] and 0 <= r['fee'] <= caps[i] and 0 <= r['hits'] <= 48
                assert len(r['curve']) == r['fee'] + 1 and len(r['margin']) == 3
                assert not r.get('review') or (not r['accepted'] and r['fee'] >= 3)
                if r['accepted'] and not fund:
                    assert r['log_e'] >= math.log(256.)
                paid += r['fee']
                games += 3
            scores[arm].append(summarize(row))
    agg = lambda items: {k: paired([v[k] for v in items]) for k in items[0]}
    contrasts = {}
    for a, b in PAIRS[name]:
        rule = 'budget' if b.startswith('fixed') else 'review' if a in ('review', 'hold') else 'main'
        x = [summarize(row[a], True) for row in rows] if b == 'late' else scores[a]
        contrasts[f'{a}-{b}'] = comparison(x, scores[b], rule)
    equivalent = {}
    if name == 'study':
        for b in ['queue', 'table']:
            equivalent[b] = {key: sum(row[b][key] == row['learn'][key] for row in rows)
                             for key in ['digest', 'fees', 'blind']}
    return dict(games=games, replayed=replayed, sha256=sha256(path.read_bytes()).hexdigest(),
                stats={k: agg(items) for k, items in scores.items()}, pairs=contrasts, equivalent=equivalent,
                belief={k: agg(items) for k, items in control.items()})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('name', choices=tuple(PAIRS))
    opt = parser.parse_args()
    results = verify(opt.name)
    (OUT/f'sounder_{opt.name}_check.json').write_text(json.dumps(results, allow_nan=False, indent=2)+'\n')
    print(opt.name, results['games'], results['replayed'], results['equivalent'])
    for key, v in results['pairs'].items():
        print(key, v['success'], v['save'], v['joint'], v['delta']['total'])


if __name__ == '__main__':
    main()
