"""Audit receipts and measure matched long-run cost, retention and transfer."""
from __future__ import annotations

from hashlib import sha256
import json

import numpy as np

from analysis.dune_check import span
from analysis.dune_all_check import paired
from experiments import tidal_cost as trial


def replay(record: list, truth: int) -> None:
    """Check each charged bit after recording a prediction, independently of the policy."""
    mask, final, hits, trace, tickets, digest, step = record
    assert 0 <= hits <= 32 and len(digest) == 64 and len(trace) == len(tickets)+1
    assert step >= 0 and np.isfinite(step) and mask & (1 << trace[0]) and mask & (1 << truth)
    previous = 0
    for (turn, one, choice, ok), a, b in zip(tickets, trace[:-1], trace[1:], strict=True):
        assert previous < turn <= 32 and 0 < one < mask and mask & one == one
        assert choice == (one >> a) & 1 and ok == (((one >> truth) & 1) == choice)
        mask = one if choice == ok else mask ^ one
        assert mask & (1 << b) and mask & (1 << truth)
        previous = turn
    assert mask == final


def stats(arm: str, result: dict, courses: list, other: list, grid: np.ndarray) -> tuple:
    first = 10 if arm.startswith('late') else 0
    records, snap = result['ledger'], result['snapshots']
    assert len(records) == 273-first
    all_new, by_stage, early, returns, fees = [], [[], [], []], 0, 0, [0]*3
    seen, known = {}, set()
    for i, (r, (c, surprise, separate)) in enumerate(zip(records, courses[first:], strict=True), first):
        replay(r, c.code)
        charge = len(r[4])
        fees[i//91] += charge
        if arm != 'fresh':
            if arm == 'reset' and i % 91 == 0:
                known.clear()
            if c.text in known:
                assert (r[0] & (255 << (c.code//8*8))) == r[0]
            if (c.u, c.v, c.text) in seen:
                assert r[0] == 1 << c.code and charge == 0 and r[2] == 32
            if r[1].bit_count() == 1:
                known.add(c.text)
                seen[c.u, c.v, c.text] = True
        if i < 10:
            early += charge
        elif c.repeat >= 0:
            returns += charge
        else:
            a, b = span(r[3], c.code, grid)
            item = (a, b, r[2]/32, int(r[1].bit_count() == 1), charge, int(surprise), int(separate))
            all_new.append(item)
            by_stage[i//91].append(item)
    assert list(map(len, by_stage)) == [71, 81, 81]
    a, b, act, locked, cost, flips, islands = np.array(all_new).T
    assert early+returns+cost.sum() == sum(fees)
    m = dict(total=sum(fees), early=early, revisit=returns, new=cost.sum(), first=a.mean(),
             sustain=b.mean(), miss=sum(a == 33), end=(b < 33).mean(), wrong=sum(b == 33),
             full=locked.mean(), open=sum(locked == 0), action=act.mean(),
             exception=act[flips > 0].mean(), separate=act[islands > 0].mean(),
             seconds=result['clock'][0], play_s=result['clock'][1], train_s=result['clock'][2],
             updates=sum(r[-1] > 0 for r in records), distance=sum(r[-1] for r in records))
    for n in [0, 1, 2, 4, 8, 16, 32]:
        m[f'by{n}'] = (a <= n).mean()
    for j, block in enumerate(by_stage, 1):
        x, y, hit, one, paid, _, _ = np.array(block).T
        m.update({k+str(j): v for k, v in dict(
            action=hit.mean(), end=(y < 33).mean(), full=one.mean(), first=x.mean(),
            paid=fees[j-1], cumulative=sum(fees[:j]), per=paid.mean()).items()})
    if arm != 'fresh':
        assert len(result['held']) == 256 and [r['i'] for r in snap] == [17, 90, 181, 272]
        assert snap[-1]['count']['paid'] == m['total'] and snap[-1]['count']['choices'] == 32*len(records)
        archive = result.get('archive', [[snap[-1]['known'], snap[-1]['path'], snap[-1]['drift']]])
        assert max(r[2] for r in archive) < 1e-8 and abs(sum(r[1] for r in archive) - m['distance']) < 1e-10
        target = np.array([t.code for t, _, _ in courses[10:18]])
        pred = np.array(result['held'])
        rates = grid[target, pred].mean(1)
        passed = (pred == target).mean(1)
        probes = (np.array([r['probes'] for r in snap]) == trial.TARGET).mean(1)
        m.update(old0=passed[0], oldend=passed[-1], oldloss=passed[0]-passed.min(),
                 rawloss=rates[0]-rates.min(), exam0=probes[0], examend=probes[-1],
                 examloss=probes[0]-probes.min(), size=snap[-1]['payload'], words=sum(r[0] for r in archive),
                 checks=sum(r['checks'] for r in snap), slots=snap[-1]['count']['slots']/(len(records)*2))
        for j, shot in enumerate(snap[1:], 1):
            for k, row in enumerate(shot['cross'], 1):
                assert len(row) == 81
                m[f'cross{k}at{j}'] = np.mean([c.code == t for c, t in zip(other[k-1], row, strict=True)])
    if 'asked' in result:
        extra = [0]*3
        total = right = offered = 0
        assert len(result['asked']) == len(records)
        for i, (items, r) in enumerate(zip(result['asked'], records, strict=True), first):
            mask = r[0]
            for (p, q, u, v, tag), (_, one, choice, ok), top in zip(items, r[4], r[3][:-1], strict=True):
                alt = {p, q} != {u, v}
                assert tag or not alt
                extra[i//91] += int(alt)
                if tag:
                    assert mask.bit_count() >= 3
                    assert (one if choice else mask ^ one) == 1 << top
                    total += 1
                    right += ok
                mask = one if choice == ok else mask ^ one
            assert mask == r[1]
            offered += len(items)
        assert sum(extra) == snap[-1]['count'].get('extra', 0)
        assert total == snap[-1]['count'].get('isolate', 0) and offered == m['total']
        m.update(extra=sum(extra), price=m['total']+.20*sum(extra), isolated=total, correct=right,
                 inspects=snap[-1]['count'].get('inspect', 0), waits=snap[-1]['count'].get('wait', 0))
        for j in (1, 2, 3):
            m[f'cost{j}'] = m[f'paid{j}']+.2*extra[j-1]
            m[f'alternative{j}'] = extra[j-1]
    return m, a


def paired_gap(left: list, right: list) -> dict:
    gap = paired([{k: x[k]-y[k] for k in x if k in y} for x, y in zip(left, right, strict=True)])
    m = {k: gap[k][1] >= -.02 for k in ('action', 'action1', 'action2', 'action3', 'end', 'full')}
    m.update({k: gap[k][1] >= -.03 for k in ('exception', 'separate')})
    m['cost'] = gap['total'][2] < 0
    if 'price' in gap:
        m['priced'] = gap['price'][2] < 0
    if 'oldloss' in gap:
        m['old'] = gap['oldloss'][2] <= .02
    win = sum(x['total'] < y['total'] for x, y in zip(left, right, strict=True))
    return dict(metrics=gap, gates={k: bool(v) for k, v in m.items()}, cheaper=win)


def speed(src: list, dst: list) -> dict:
    rows, count = [], 0
    for a, b in zip(src, dst, strict=True):
        valid = (a < 33) & (b < 33) & (b > 0)
        count += int(valid.sum())
        if valid.any():
            rows.append(dict(gain=(1-a[valid]/b[valid]).mean()))
    return dict(valid=count, students=len(rows), gain=paired(rows)['gain'] if rows else None)


def verify(path, arms, seeds, paper, verify_inputs, pairs, output) -> dict:
    raw = json.loads(path.read_bytes())
    assert raw['inputs'] == verify_inputs()
    grid = np.array(raw['scores'])
    assert np.array_equal(grid, trial.prior.study.base.paper(paper))
    assert np.array_equal(grid >= .8, np.eye(32, dtype=bool))
    summaries, scores = {k: [] for k in arms}, {k: [] for k in arms}
    games = 0
    for seed in seeds:
        tasks, other = trial.schedule(seed)
        rows = raw['rows'][str(seed)]
        assert rows[arms[0]]['ledger'] == rows['queue']['ledger']
        for arm, r in rows.items():
            summary, times = stats(arm, r, tasks, other, grid)
            summaries[arm].append(summary)
            scores[arm].append(times)
            games += 2*len(r['ledger'])
    m = dict(source=sha256(path.read_bytes()).hexdigest(), games=games, choices=16*games,
             max_wrong=grid[~np.eye(32, dtype=bool)].max(), totals={k: paired(v) for k, v in summaries.items()})
    m['comparisons'] = {}
    for left, right in pairs:
        item = paired_gap(summaries[left], summaries[right])
        item['speed'] = speed(scores[left], scores[right])
        m['comparisons'][left+'-'+right] = item
        print(left, right, item['metrics']['total'], item['gates'])
    for k, pool in summaries.items():
        row = paired([{key: t[key+'3']-t[key+'2'] for key in ('per', 'action', 'end', 'full')} for t in pool])
        if 'price' in pool[0]:
            row['priced'] = paired([dict(price=(t['cost3']-t['cost2'])/81) for t in pool])['price']
        m.setdefault('later', {})[k] = dict(metrics=row, passed=row['per'][2] < 0 and
                                             all(row[key][1] >= -.02 for key in ('action', 'end', 'full')))
    if output.exists():
        assert json.loads(output.read_bytes()) == m
    else:
        output.write_text(json.dumps(m, allow_nan=False, separators=(',', ':'))+'\n')
    return m


if __name__ == '__main__':
    verify(trial.FILE, trial.ARMS, trial.SEEDS, trial.PAPER, trial.inputs,
           [('depth', 'passive'), ('depth', 'late_depth'), ('passive', 'late_passive'),
            ('depth', 'fresh'), ('depth', 'frozen'), ('risk', 'depth')],
           trial.OUT/'tidal_cost_check.json')
