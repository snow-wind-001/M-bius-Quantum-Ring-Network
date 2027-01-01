"""Aggregate E16 paid transactions at the user level, retaining all failures."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'analysis/results'
BOOT = np.random.default_rng(161640).integers(32,size=(10000,32))


def ci(v: np.ndarray) -> list[float]:
    if v.shape!=(32,):
        raise ValueError('Use independent user streams')
    return [float(v.mean()), *np.percentile(v[BOOT].mean(1),[2.5,97.5]).tolist()]


def metrics(rows: list) -> dict:
    stages = [r['stages'] for r in rows]
    def cells(k):
        return np.asarray([[[item[k] for item in stage] for stage in r] for r in stages])
    def take(k):
        return np.array([r[k] for r in rows])
    goals = cells('n80')
    n80 = np.where(goals==None,9,goals).astype(int)
    paid,correct,entries,exit_score = (cells(k) for k in ('asked','correct','entry','end'))
    assert paid.shape==correct.shape==(32,8,8) and take('games').shape==(32,16,2)
    for idx in np.ndindex(*paid.shape):
        i,j,k = idx
        r = stages[i][j][k]
        assert sum(map(int,r['moves']))==r['correct'] and sum(map(int,r['paid']))==r['asked']
        assert 0<=paid[idx]<=8 and 0<=correct[idx]<=8 and (n80[idx]==9 or 0<=n80[idx]<=paid[idx])
        assert (n80[idx]==0)==(entries[idx]>=.8)
        if exit_score[idx]>=.8:
            assert n80[idx]!=9
    assert np.array_equal(paid.sum((1,2)),take('ledger'))
    return dict(accuracy=correct.mean((1,2))/8,paid=take('ledger'),
                n80=n80.mean((1,2)),passed=(exit_score>=.8).mean((1,2)),
                old_drop=np.maximum(0,take('old')[:,1]-take('old')[:,2:].min(1)).mean(1),
                prior_unseen=take('hold')[:,3,0].mean(1),firstchange=correct[:,5].mean(1)/8,
                restored=correct[:,7].mean(1)/8,steps=take('steps'),turns=take('switches'),
                width=take('width')/512,trained=take('language_rows'),movement=take('language_step'),
                registered=take('protected'),reset=take('resets'),ms=take('ms'),
                captures=take('games')[:,:,1].mean(1),win=(take('games')[:,:,0]>0).mean(1),
                margin=take('games')[:,:,0].mean(1), by_stage=dict(
                    trained=take('control').mean(0).tolist(),
                    accuracy=(correct.mean((0,2))/8).tolist(),paid=paid.sum(2).mean(0).tolist(),
                    start=entries.mean((0,2)).tolist(),end=exit_score.mean((0,2)).tolist(),
                    n80=n80.mean((0,2)).tolist(),failed=(n80==9).sum((0,2)).tolist(),
                    old=take('old').mean((0,2)).tolist(),held=take('hold').mean((0,3)).tolist()))


def main() -> None:
    data = (DATA/'keel_play.json').read_bytes()
    raw = json.loads(data)
    assert raw['plan']==sha256((ROOT/'analysis/keel_plan.md').read_bytes()).hexdigest()
    assert raw['language']==json.loads((DATA/'keel_qwen.json').read_bytes())['cache']
    obj = dict(source=sha256(data).hexdigest(),games=0)
    for domain,rows in raw['results'].items():
        assert len(rows)==32
        cases = list(rows.values())
        assert all(s['fixed']['trace']==s['fifo']['trace'] for s in cases)
        groups = {k:metrics([s[k] for s in cases]) for k in cases[0]}
        assert groups['spaced']['paid'].sum()==groups['active']['paid'].sum()
        obj['games'] += len(cases)*len(groups)*16
        summary = {}
        for mode,x in groups.items():
            row = {k:float(v.mean()) for k,v in x.items() if k!='by_stage'}
            row['by_stage'] = x['by_stage']
            row['active_minus'] = {k:ci(groups['active'][k]-x[k]) for k in
                                   ('accuracy','paid','n80','passed','firstchange','prior_unseen','restored')}
            summary[mode] = row
        obj[domain] = summary
        print(domain)
        for k in ['active','fixed','alone','table','prior','spaced','quiet','all']:
            x = summary[k]
            print(k,*[round(x[v],4) for v in ('accuracy','paid','n80','passed','prior_unseen')])
    (DATA/'keel_summary.json').write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
