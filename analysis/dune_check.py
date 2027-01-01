"""Paired accounting for E28, including calibration, returns, and undelivered labels."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json

import numpy as np

from analysis.sail_summary import paired
from experiments.dune_study import ARMS, FILE, OUT, SEEDS, inputs, paper, run, schedule
from mqr.studies.dune_agent import rotate


def span(path: list, code: int, grid: np.ndarray) -> tuple:
    hit = grid[code, path] >= .8
    first = hit.argmax() if hit.any() else 33
    stable = (0 if hit.all() else np.flatnonzero(~hit)[-1]+1) if hit[-1] else 33
    return int(first), int(stable)


def stats(seed: int, name: str, data: dict, score: np.ndarray) -> dict:
    log, tests = data['ledger'], data['exams']
    if 'exception' in log[0]:
        from experiments.dune_exception import schedule as exceptional
        courses, changed = exceptional(seed)
        assert all(x['exception'] == (x['i'] in changed) for x in log)
    else:
        courses = schedule(seed, name == 'shuffle')
    assert [r['i'] for r in log] == list(range(10 if name == 'late' else 0, 60))
    for r in log:
        t = courses[r['i']]
        assert t.code == r['code'] and len(r['trace']) == r['paid']+1 and r['paid'] <= 32
        assert len(r['margin']) == 2 and (r['left'] != 1 or r['hold'])
        assert ('exception' in r or r['i'] >= 10 or r['paid'] == 6 or name in ('adaptive', 'reset'))
    new = [r for r in log if r['i'] >= 10 and courses[r['i']].repeat == -1]
    old = [r for r in log if courses[r['i']].repeat != -1]
    assert len(new) == 40 and len(old) == 10
    charge = sum(r['paid'] for r in log)
    assert charge == data['count']['paid'] and data['count']['choices'] == 32*len(log)
    stats = dict(total=charge, step=data['step'], seconds=data['elapsed'], payload=tests[-1]['payload'],
                 checks=sum(t['checks'] for t in tests), slots=data['count']['slots']/(2*len(log)),
                 edges=data['count'].get('edge',0), trials=data['count'].get('trials',0),
                 wins=sum(m>0 for r in log for m in r['margin']))
    segments = {'': new, 'return_': old, 'known_': [r for r in new if r['i']//10 != 2]}
    if 'exception' in new[0]:
        segments['exception_'] = [r for r in new if r['exception']]
        assert len(segments['exception_']) == 4
    for i in range(1,6):
        segments[f's{i}_'] = [r for r in new if r['i']//10 == i]
    for k, group in segments.items():
        first, stay = np.array([span(r['trace'], r['code'], score) for r in group]).T
        stats.update({k+'first':first.mean(), k+'stable':stay.mean(), k+'failed':(stay==33).sum(),
            k+'miss':(first==33).sum(), k+'end':(stay<33).mean(), k+'start':(first==0).mean(),
            k+'full':np.mean([r['left']==1 for r in group]), k+'paid':sum(r['paid'] for r in group),
            k+'post':np.mean([score[r['code'],r['after']]>=.8 for r in group]),
            k+'actions':np.mean([r['hits']/32 for r in group]),
            k+'correct':np.mean([r['trace'][-1]==r['code'] for r in group]),
            k+'path':np.mean([len(r['path'])>1 for r in group]),
            k+'predict':np.mean([bool(r['path']) and rotate(r['path'])==r['code']%8 for r in group]),
            k+'early':sum(r['left']>1 and not r['hold'] for r in group)})
        if not k:
            stats.update({f'{metric}{b}':(v<=b).mean() for b in (0,1,2,4,8,16,32)
                          for metric,v in (('first',first),('stable',stay))})
    for what in ('old','altered'):
        true = np.array([r.code for r in courses[:10]])
        rates = np.array([score[true,t[what]] for t in tests])
        ok = rates >= .8
        stats[what] = ok[-1].mean()
        stats[what+'_f'] = ok[0].mean()-ok.mean(1).min()
        stats[what+'_drop'] = rates[0].mean()-rates.mean(1).min()
        stats[what+'_lost'] = (ok[0] & ~ok.all(0)).sum()
    return stats


def evaluate(raw: dict, arms: tuple, main: str) -> dict:
    grid = np.array(raw['scores'])
    stats_by, diff = {}, {}
    for arm in arms:
        v = [stats(int(s), arm, row[arm], grid) for s, row in raw['rows'].items()]
        stats_by[arm] = {k: np.array([r[k] for r in v]) for k in v[0]}
    report = {a:{k:paired(v) for k,v in values.items()} for a,values in stats_by.items()}
    base = stats_by[main]
    for arm in arms:
        if arm == main:
            continue
        compared = stats_by[arm]
        d = {k:paired(base[k]-compared[k]) for k in base}
        if arm == 'late':
            for label in (report[arm],d):
                for k in list(label):
                    if k.startswith(('old','altered')):
                        del label[k]
        ok = (d['total'][2]<0 and d['actions'][1]>=-.02 and d['end'][1]>=-.02
              and d['s2_actions'][1]>=-.03 and (arm=='late' or d['altered_f'][2]<=.03))
        saved = base['total'] < compared['total']
        gt, pairs = [], 0
        for s,row in raw['rows'].items():
            def latency(a):
                return np.array([span(r['trace'],r['code'],grid)[0] for r in row[a]['ledger']
                                 if r['i']>=10 and r['i']%10 < 8])
            v, ref = latency(main), latency(arm)
            m = (ref>0)&(ref<33)&(v<33)
            if m.any():
                gt.append(np.mean(1-v[m]/ref[m]))
                pairs += int(m.sum())
        diff[arm] = dict(delta=d, criteria=bool(ok), saved=int(saved.sum()), pairs=pairs, users=len(gt),
            speed=paired(gt) if gt else None,
            joint=int((saved & (base['actions']>=compared['actions']) & (base['end']>=compared['end'])).sum()))
    return dict(stats=report,diff=diff)


def main() -> None:
    raw = json.loads(FILE.read_text())
    assert raw['inputs'] == inputs() and list(map(int, raw['rows']))==list(SEEDS)
    grid = paper()
    assert np.array_equal(grid, raw['scores'])
    games = 0
    for s,row in raw['rows'].items():
        a, b = schedule(int(s)), schedule(int(s), True)
        assert sorted(t.code%8 for t in a[:10])==sorted(t.code%8 for t in b[:10])
        assert [(t.u,t.v,t.text,t.held) for t in a]==[(t.u,t.v,t.text,t.held) for t in b]
        assert all(u.code==v.code for u,v in zip(a[10:],b[10:]) if u.repeat<0)
        assert row['transfer']['digest']==row['table']['digest']==row['queue']['digest']
        assert max(x['drift'] for x in row.values()) < 1.e-8
        games += sum(x['count']['boards'] for x in row.values())
    with ProcessPoolExecutor(max_workers=3) as pool:
        for s,arm,item in pool.map(run, [(s,arm) for s in SEEDS for arm in ARMS]):
            old = raw['rows'][str(s)][arm]
            assert all(old[k]==item[k] for k in old if k!='elapsed')
    val = evaluate(raw, ARMS, 'transfer')
    val.update(games=games,digest=sha256(FILE.read_bytes()).hexdigest(),
               passing=int((grid>=.8).sum()),streams=len(SEEDS))
    (OUT/'dune_check.json').write_text(json.dumps(val,allow_nan=False,indent=2)+'\n')
    print('verified', games, val['passing'], flush=True)


if __name__ == '__main__':
    main()
