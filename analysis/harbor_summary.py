"""E13. Verify per-action spending and compare policies on matched parent students."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import numpy as np

from experiments import harbor_online as m
from experiments.harbor_rank import PLAN as RANK

BOOT = np.random.default_rng(15529).integers(32,size=(10000,32))
FIELDS = ('paid','teach','monitor','qualified','cost','released','wrong','identified',
          'signed_wrong','correct_table','step','score','online','after2','after4','native_ok','capped','reached')


def interval(x: np.ndarray) -> list:
    if x.shape != (32,) or not np.isfinite(x).all():
        raise ValueError('Need all independent students')
    return [float(x.mean()),*np.quantile(x[BOOT].mean(1),[.025,.975]).tolist()]


def matched(left: list[dict], right: list[dict]) -> dict:
    result = {f:interval(np.array([a[f]-b[f] for a,b in zip(left,right,strict=True)],float))
              for f in FIELDS}
    result['pass'] = (result['paid'][2]<0 and result['cost'][2]<0
                      and result['qualified'][1]>-.03 and result['wrong'][2]<.01)
    return result


def reduce(rows: list[dict]) -> dict:
    return {k:float(np.mean([r[k] for r in rows])) for k in FIELDS}


def summarize(groups: list[list]) -> dict:
    rows = [r for batch in groups for r in batch]
    students = [reduce(batch) for batch in groups]
    result = dict(mean=reduce(students),n=len(rows),
            totals={k:sum(r[k] for r in rows) for k in
                    ('paid','monitor','teach','qualified','identified','released','wrong','native_ok','signed_wrong','reached')},
            reasons=dict(Counter(v for r in rows for v in r['reasons'])),
            monitoring=dict(Counter(r['monitor'] for r in rows)), all_pass=sum(all(r['qualified'] for r in b) for b in groups),
            max_drift=max(r['drift'] for r in rows), max_step=max(r['step'] for r in rows),
            wrong_law_at_80=sum(r['reached'] and not r['correct_table'] for r in rows))
    if 'failed' in rows[0]:
        result.update(failed=sum(len(r['failed']) for r in rows), incompatible=sum(r.get('incompatible',False) for r in rows),
            rotations=sum(bool(r['chart']) for r in rows), chart_counts=dict(Counter(str(r['chart']) for r in rows)),
            raw_exact=sum(r.get('unbound_exact',False) for r in rows),
            raw_at_90=sum(r.get('unbound',0.)>=.9 for r in rows),
            raw_score=float(np.mean([r['unbound'] for r in rows if r['released']])),
            lookup=sum(r.get('lookup',False) for r in rows))
    return result


def validate(row: dict) -> None:
    log = row['trace']
    if (len(log)!=12 or row['paid']!=row['teach']+row['monitor']
            or row['paid'] != sum(len(r['ids']) for r in log)
            or any(len(r['ids'])!=len(r['verdict']) or len(r['ids']) not in (0,2)
                   or len(r['issued'])!=8 or len(r['second'])!=8 for r in log)
            or any(w['code']!=log[7]['code'] for w in log[8:])
            or row['qualified']!=bool(row['released'] and min(row['forced'][:2])>=.9)
            or row['wrong']!=bool(row['released'] and not row['qualified'])
            or row['cost']!=(row['paid'] if row['qualified'] else 24)
            or row['drift']>1.e-8 or row['capped']!=(row['n80'] or 16)):
        raise ArithmeticError('Corrupt ledger')
    d = log[-1]['decision']
    if row['monitor']<8 and not (row['monitor'] in (4,6) and d['monitor']==row['monitor']
                                 and d['monitor']>d['base'] and d['gap']>=2):
        raise ArithmeticError('Cut corners on early monitoring')


def check(streams: dict) -> None:
    for left,right in [('early','probe'),('early','inspect')]:
        for a,b in zip(streams[left]['rows'],streams[right]['rows'],strict=True):
            if a['trace'][:8]!=b['trace'][:8] or a['proposal']!=b['proposal']:
                raise ArithmeticError('Monitoring leaked back into teaching')


def build() -> dict:
    series, hashes, people, probe_differences, timings = {}, [], [], {}, {}
    gain = {}
    for i in m.SEEDS:
        b = (m.DATA/f'harbor_{i}.json').read_bytes()
        d = json.loads(b)
        rb = (m.DATA/f'harbor_rank_{i}.json').read_bytes()
        rank = json.loads(rb)
        if (d['parent']!=m.digest((m.DATA/f'tide_{i-2000}_64.e12').read_bytes())
                or d['plan']!=m.digest(m.PLAN.read_bytes()) or rank['plan']!=m.digest(RANK.read_bytes())
                or rank['log']!=m.digest(b) or d['seed']!=i or rank['seed']!=i):
            raise ArithmeticError('Source changed')
        hashes.append(dict(seed=i,source=m.digest(b), rank=m.digest(rb),parent=d['parent']))
        switch = np.cumsum(d['lens'])[:-1].tolist()
        sets = {'total':list(range(64)), 'switch':switch,
                'steady':[t for t in range(64) if t not in switch],
                'law_change':[switch[3]], 'both_change':[switch[5]]}
        check(d['streams'])
        summary = dict(seed=i, parent_keys=rank['parent_keys'], rank=rank['rank'], lens=d['lens'], groups={})
        def add(name: str, rows: list) -> None:
            series.setdefault(name,[]).append(rows)
            summary['groups'][name] = reduce(rows)
        for name,x in (d['streams']|rank['runs']).items():
            rows = x['rows']
            if len(rows) not in (64,80) or sum(r['paid'] for r in rows)!=x['paid']:
                raise ArithmeticError('Length or budget mismatch')
            for t,r in enumerate(rows):
                if name in m.MODES:
                    validate(r)
                if r['key']!=d['ids'][t] or r['t']!=t:
                    raise ValueError('Unknown topic')
            for k,idx in sets.items():
                add(name+'/'+k,[rows[t] for t in idx])
            if len(rows)==80:
                add(name+'/tail',rows[64:])
                add(name+'/all',rows)
            timings.setdefault(name,[]).append({k:v for k,v in x.items() if k!='rows'})
        for name,rows in d['probes'].items():
            for r in rows:
                validate(r)
            add(name,rows)
        for g in ('major','exact'):
            for other in ['pre_full','post_reset','post_no_law','post_no_place']:
                pair = g+'_post_full-'+other
                y,z = d['probes'][g+'_'+other],d['probes'][g+'_post_full']
                if [e['key'] for e in y]!=[e['key'] for e in z]:
                    raise ArithmeticError('Unpaired probes')
                gain.setdefault(pair,[]).extend((a['n80']-b['n80'])/a['n80'] for a,b in zip(y,z)
                                             if a['n80'] and b['n80'])
        people.append(summary)
    def diff(a: str, b: str) -> dict:
        return matched([x['groups'][a] for x in people],[x['groups'][b] for x in people])
    compares = {}
    for x,y in [('early','early_reset'),('early','probe'),('early','inspect'),('inspect','probe'),
                ('probe','joint'),('joint','reset'),('joint','place'),('joint','law'),
                ('early_quarter','early_reset_quarter'),('early_quarter','probe_quarter'),
                ('early_quarter','inspect_quarter'),('early_quarter','early_plain')]:
        compares[x+'-'+y] = {k:diff(x+'/'+k,y+'/'+k) for k in sets}
    for key in gain:
        x,y = key.split('-')
        probe_differences[key] = diff(x,x.split('_')[0]+'_'+y)
    return dict(hashes=hashes, plan=m.digest(m.PLAN.read_bytes()), rank_plan=m.digest(RANK.read_bytes()),
                summary={k:summarize(v) for k,v in series.items()}, comparisons=compares,
                probe_differences=probe_differences, conditional={k:[len(v),float(np.mean(v))] for k,v in gain.items()},
                students=people, timings=timings)


if __name__ == '__main__':
    result = build()
    (m.ROOT/'analysis/results/harbor_summary.json').write_text(json.dumps(result,allow_nan=False,separators=(',',':')))
    for name,value in result['summary'].items():
        if '/' not in name or name.endswith(('/total','/all')):
            print(name,value['totals'],value['reasons'])
    for name,value in result['comparisons'].items():
        print(name,value['total']['pass'],*[np.round(value['total'][k],4).tolist() for k in
              ['paid','cost','qualified','wrong']])
