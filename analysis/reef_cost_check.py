"""Reconcile E29 planning estimates and paid calibration with realized behavior."""
from __future__ import annotations

from hashlib import sha256
import json

import numpy as np

from analysis.dune_all_check import compare, paired, series
from analysis.dune_check import span
from analysis.dune_consensus_check import speed
from experiments import reef_cost as trial
from mqr.studies.reef_cost import LEVELS, TARGET, partition


def check_geometry() -> None:
    """Enumerate an independent, unordered-point geometry using teacher functions."""
    masks, weights = partition()
    obs = np.zeros(256)
    indices = np.arange(100)
    a, b = np.triu_indices(100, 1)
    for src in range(100):
        split = np.zeros(len(a), int)
        for k in range(8):
            r, c = divmod(trial.protocol.base.image(src, k), 10)
            dist = (indices//10-r)**2 + (indices%10-c)**2
            split += (dist[a] > dist[b]).astype(int) << k
        obs += np.bincount(np.minimum(split, 255-split), minlength=256)
    assert np.array_equal(np.where(obs)[0], masks)
    assert np.array_equal(obs[masks]/495000, weights)


def forecast(row: dict, arm: str, lookup: dict) -> dict:
    """Reconstruct price selection from earlier certified evidence only."""
    bets = []
    hits, n = [0]*3, [0]*3
    for e in row['ledger']:
        category = e['kind']
        if category < 0:
            assert e['p'] == 0 and e['k'] == -1
            continue
        assert e['active'] and e['proposed'] == e['k']
        p = (hits[category]+3)/(4+n[category])
        level = .85 if arm == 'static' else min(LEVELS, key=lambda k: abs(p-k))
        assert e['p'] == p and e['level'] == level
        estimate = lookup[e['k'], level, arm == 'flat']
        if arm != 'flat':
            assert estimate['conditional'] <= TARGET or estimate['price'] == 12.8
        if e['known_lag']:
            bets.append((e, estimate))
        assert e['known_lag']
        if e['paid'] and e['left'] == 1:
            n[category] += 1
            hits[category] += int(e['code']%8 == e['k'])
    assert n == row['rounds'] and hits == row['wins']
    return dict(
        predictions=len(bets),
        wrong_prior=sum(e['code']%8 != e['k'] for e, _ in bets),
        when_wrong=sum(32-e['hits'] for e, _ in bets if e['code']%8 != e['k']),
        expect_when_wrong=sum(g['conditional'] for e, g in bets if e['code']%8 != e['k']),
        mistakes=sum(32-e['hits'] for e, _ in bets),
        expected=sum(g['errors'] for _, g in bets),
        paid=sum(e['paid'] for e, _ in bets),
        predicted_paid=sum(g['paid'] for _, g in bets),
        brier=sum((e['level']-(e['code']%8 == e['k']))**2 for e, _ in bets),
        n=n,
        hits=hits,
    )


def report(source=trial) -> dict:
    data = json.loads(source.FILE.read_bytes())
    grid = source.protocol.base.paper(source.PAPER)
    assert source.inputs() == data['inputs'] and np.array_equal(grid, data['scores'])
    assert np.array_equal(grid >= .8, np.eye(32, dtype=bool))
    assert list(map(int, data['rows'])) == list(source.SEEDS)
    out = dict(digest=sha256(source.FILE.read_bytes()).hexdigest(), games=0,
               drift=0., offdiag=float((grid-np.eye(32)).max()))
    stats = {a: [] for a in source.ARMS}
    summaries = {}
    estimates = {(g['k'], g['p'], g['flat']): g for g in data['geometry']['specs']}
    main = source.ARMS[0]
    for seed, record in data['rows'].items():
        assert record[main]['digest'] == record[main+'_queue']['digest'] == record[main+'_table']['digest']
        tasks, changed, common = source.protocol.schedule(int(seed), source.WORLD)
        for arm in source.ARMS:
            r = record[arm]
            obj = series(r, arm, tasks, changed, common, grid)
            counts = r['counts']
            assert counts['paid'] == obj['total'] and not obj['wrong']
            assert counts['boards'] == 2*len(r['ledger'])
            assert counts['choices'] == 16*counts['boards']
            assert all(e['paid'] == len(e['trace'])-1 and e['left']>=1
                       and bool(e['first_query']) == bool(e['paid']) for e in r['ledger'])
            fresh = [e for e in r['ledger'] if e['i'] >= 10 and not e['repeat']]
            ex = [e for e in fresh if e['exception']]
            actions = [span(e['trace'], e['code'], grid)[0] for e in fresh]
            assert len(actions) == 71 and ex
            obj.update(seconds=r['time'], slots=counts['slots']/counts['boards'],
                       planned=counts.get('plan_steps', 0), change=counts.get('buy_change', 0),
                       first_ex=sum(e['first_query'] for e in ex)/len(ex),
                       active_ex=sum(e['active'] for e in ex),
                       active_ex_wrong=sum(32-e['hits'] for e in ex if e['active']),
                       ex_wrong=sum(32-e['hits'] for e in ex),
                       all_new_certified=all(e['left'] == 1 for e in fresh))
            for k in (0, 1, 2, 4, 8, 16, 32):
                obj['n80_'+str(k)] = sum(t <= k for t in actions) / len(actions)
            stats[arm].append(obj)
            out['games'] += counts['boards']
            out['drift'] = max(out['drift'], r['drift'])
            if r['rounds']:
                f = forecast(r, arm, estimates)
                summaries.setdefault(arm, []).append(f)
    diff = {}
    for arm in source.ARMS[1:]:
        check = compare(stats[main], stats[arm])
        for k in ('independent_actions', 'exceptions_actions', 'exceptions_all_actions'):
            check['gates'][k] = check['delta'][k][1] >= -.03
        check['passed'] = all(check['gates'].values())
        check['speed'] = speed(data['rows'], main, arm, grid)
        for k in ('paired_joint',):
            del check[k]  # original individual count did not check the exception gates
        diff[arm] = check
    out['calibration'] = {
        a: {k: np.sum([v[k] for v in rr], axis=0).tolist() for k in rr[0]}
        for a, rr in summaries.items()
    }
    out['diff'] = diff
    out['stats'] = {a: paired(rr) for a, rr in stats.items()}
    return out


def save(source=trial) -> None:
    result = report(source)
    path = source.FILE.with_name(source.FILE.stem+'_check.json')
    path.write_text(json.dumps(result, allow_nan=False, separators=(',', ':'))+'\n')
    print(result['games'], result['drift'])
    for arm, stat in result['stats'].items():
        score = result['diff'].get(arm, {})
        print(arm, ' '.join(f'{stat[k][0]:.4f}' for k in
                            ('total', 'new_actions', 'exceptions_actions', 'first_ex',
                             'new_first', 'new_unique', 'new_miss')),
              score.get('passed'), score.get('delta', {}).get('total'))


if __name__ == '__main__':
    check_geometry()
    save()
