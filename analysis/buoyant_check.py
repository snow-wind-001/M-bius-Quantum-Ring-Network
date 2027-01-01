"""Blind board panels, per-course learning curves, protected behavior and full prices."""
from __future__ import annotations

from hashlib import sha256
import json

import numpy as np

from analysis.sail_summary import paired
from experiments import buoyant_followup, buoyant_study
from mqr.studies.buoyant_words import FIELDS, OUT


def grades(row: dict, targets: list, scores: np.ndarray, common: bool = False) -> dict:
    """Evaluate complete performance at each charged bit, keeping all failures."""
    ledger = row['ledger']
    total = sum(r['paid'] for r in ledger)
    assert total == row['count'].get('paid', 0)
    assert row['count']['actions'] == len(ledger)*32 and row['count']['games'] == len(ledger)*2
    assert row['drift'] < 1.e-8
    data = dict(total=total, prereq=sum(r['paid'] for r in ledger if r['stage'] == 0),
                rest=sum(r['paid'] for r in ledger if r['stage'] > 0),
                slots=row['count']['slots'] / row['count']['games'], time=row['elapsed'],
                protected=sum(e['locked_checks'] for e in row['exams']), path=row['path'],
                locked=ledger[-1]['locked'], payload=row['exams'][-1]['payload'])
    fresh = [r for r in ledger if r['kind'] != 'return' and (not common or r['stage'] > 0)]
    for r in ledger:
        assert len(r['path']) == r['paid'] + 1 and 0 <= r['paid'] <= 32
        assert len(r['widths']) == len(r['margin']) == 2
        assert min(r['widths']) in (8, 16, 32)
        assert 1 <= r['remaining'] <= r['initial'] <= 48
        if r['remaining'] == 1:
            assert r['path'][-1] == r['code']
    for label, sub in [('all', fresh), ('novel', [r for r in fresh if r['kind'] == 'novel']),
                       ('recombine', [r for r in fresh if r['kind'] == 'recombine']),
                       ('return', [r for r in ledger if r['kind'] == 'return' and (not common or r['stage'] > 0)])]:
        q = '' if label == 'all' else label + '_'
        paths = [scores[r['code'], r['path']].min(1) >= .8 for r in sub]
        first = [int(v.argmax()) if v.any() else 33 for v in paths]
        stay = [len(v)-int((~v)[::-1].argmax()) if v[-1] and not v.all() else
                0 if v.all() else 33 for v in paths]
        data[q+'online'] = np.mean([r['hits']/32 for r in sub])
        data[q+'paid'] = np.mean([r['paid'] for r in sub])
        data[q+'start'] = np.mean([v[0] for v in paths])
        data[q+'end'] = np.mean([v[-1] for v in paths])
        data[q+'n'] = len(sub)
        data[q+'first'] = np.mean(first)
        data[q+'stay'] = np.mean(stay)
        data[q+'miss'] = first.count(33)
        data[q+'failed'] = stay.count(33)
        if label == 'all':
            for k in (0, 1, 2, 4, 8, 16, 32):
                data[f'first{k}'] = np.mean(np.array(first) <= k)
                data[f'stay{k}'] = np.mean(np.array(stay) <= k)
    data['exact'] = np.mean([r['path'][-1] == r['code'] for r in fresh])
    data['certified'] = np.mean([r['remaining'] == 1 for r in fresh])
    data['zero'] = np.mean([r['paid'] == 0 for r in fresh])
    data['tie_online'] = sum(r['tie_hits'] for r in fresh)/sum(r['tie'] for r in fresh)
    data['plain_online'] = sum(r['hits']-r['tie_hits'] for r in fresh)/sum(32-r['tie'] for r in fresh)
    for k in range(4):
        stage = [r for r in ledger if r['stage'] == k and r['kind'] != 'return']
        if stage:
            data[f's{k}_paid'] = np.mean([r['paid'] for r in stage])
            data[f's{k}_correct'] = np.mean([r['hits']/32 for r in stage])
            data[f's{k}_initial'] = np.mean([scores[r['code'], r['path'][0]].min() >= .8 for r in stage])
    panels = [scores[targets, e['cases']] for e in row['exams']]
    eligible = np.stack([p.min(1) >= .8 for p in panels])
    old = eligible[-3:, 24:48] if common or len(panels) == 3 else eligible[:, :24]
    data['forget'] = old[0].mean()-old.mean(1).min()
    data['lost'] = int(np.count_nonzero(old[0] & ~old.all(0)))
    data['blind'] = eligible[-1].mean()
    data['blind_exact'] = np.mean(np.asarray(row['exams'][-1]['cases']) == targets)
    data['blind_plain'], data['blind_tie'] = panels[-1].mean(0)
    return data


def pair(one: list, two: list) -> dict:
    delta = {k: paired([a[k]-b[k] for a, b in zip(one, two, strict=True)]) for k in one[0] if k in two[0]}
    success = bool(delta['total'][2] < 0 and delta['forget'][2] <= .03 and
                   all(delta[v][1] >= -.02 for v in ['end', 'online', 'blind']))
    return dict(success=success, delta=delta,
                saved=sum(a['total'] < b['total'] for a, b in zip(one, two)),
                joint=sum(int(a['total'] < b['total'] and a['online'] >= b['online']
                              and a['end'] >= b['end']) for a, b in zip(one, two)))


def verify(which: str) -> dict:
    first = which == 'study'
    module = buoyant_study if first else buoyant_followup
    path = OUT/f'buoyant_{which}.json'
    raw = json.loads(path.read_text())
    assert module.inputs() == raw['inputs']
    assert list(map(int, raw['rows'])) == list(module.SEEDS)
    scores, ties = buoyant_study.paper(seed=2740001 if first else 2745001)
    assert np.array_equal(scores, raw['scores']) and np.array_equal(ties, raw['ties'])
    assert np.min(ties) > 0 and np.max(ties) < 2048
    data = {arm: [] for arm in module.ARMS}
    common = []
    games = replayed = 0
    for seed, row in raw['rows'].items():
        courses, held = buoyant_study.schedule(int(seed))
        targets = [r.code for r in held]
        assert not {t for c in courses for t in c.text}.intersection(w for c in held for w in c.text)
        for arm in data:
            log = row[arm]
            events = [c for c in courses if arm != 'late' or c.stage]
            for x, t in zip(log['ledger'], events, strict=True):
                assert (x['code'], x['kind'], x['stage']) == (t.code, t.kind, t.stage)
            if int(seed) == module.SEEDS[0]:
                check = module.run((int(seed), arm))[-1]
                assert all(check[k] == log[k] for k in log if k != 'elapsed')
                replayed += len(events)*2
            if arm == 'active':
                common.append(grades(log, targets, scores, True))
            data[arm].append(grades(log, targets, scores))
            games += len(events)*2
    parser = {}
    for name, keys in [('native', buoyant_study.bank()), ('rotate', buoyant_followup.rotated()),
                       ('uncentered', buoyant_followup.rotated(1))]:
        parser[name] = [sum(int(keys[t].options.argmax() == i) for i, g in enumerate(field) for t in g)
                        for field in FIELDS]
    return dict(games=games, replayed=replayed, checksum=sha256(path.read_bytes()).hexdigest(),
                parser=parser, ties=[int(ties[i*8]) for i in range(6)],
                good_pairs=int((scores.min(2) >= .8).sum()), equivalent={
                    arm: sum(d[arm]['digest'] == d['active']['digest'] for d in raw['rows'].values())
                    for arm in ('fifo', 'table')},
                stats={m: {k: paired([v[k] for v in values]) for k in values[0]} for m, values in data.items()},
                contrasts={m: pair(common if m == 'late' else data['active'], values)
                           for m, values in data.items() if m != 'active'})


if __name__ == '__main__':
    for group in ('study', 'followup'):
        result = verify(group)
        print(group, result['games'], result['replayed'], result['equivalent'], flush=True)
        (OUT/f'buoyant_{group}_check.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
