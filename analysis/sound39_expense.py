"""Account for every purchase. Use blind labels only for retrospective diagnosis."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from analysis.sound39_audit import reconstruct, DEFAULT
from analysis.estuary38_stats import _cells, _interval

OUT = DEFAULT.with_name('sound39_expense.json')


def parts(time: np.ndarray, paid: np.ndarray) -> np.ndarray:
    """Split purchases into through attainment, after attainment, and failed courses."""
    passed = time<17
    split = np.stack([np.where(passed,time,0),np.where(passed,paid-time,0),
                      np.where(passed,0,paid)],axis=-1)
    assert np.min(split)>=0 and np.array_equal(split.sum(-1),paid)
    return split


def compute(path: Path) -> dict:
    with np.load(path,allow_pickle=False) as z:
        data = {m:{k:z[f'{m}_{k}'].astype(np.int64) for k in ('paid','hits','old')}
                for m in ('bank','solo')}
    cells = {m:reconstruct(arm) for m,arm in data.items()}
    rng = np.random.default_rng(390019)
    def weights(n):
        return np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1./n),2500)])
    users,boards = weights(18),weights(120)
    result,draws = {},{}
    for m,arm in data.items():
        time = cells[m]['stable']
        paid = arm['paid']
        sums = parts(time,paid)
        old = arm['old'].sum(-1)
        drop = (np.diagonal(old,axis1=1,axis2=2)[:,None,:]-old)*np.tri(9)
        checkpoints = (arm['hits'].sum(-1)/43200)
        result[m] = dict(total=sums.sum((0,1)).tolist(),late=sums[:,6:].sum((0,1)).tolist(),
                         passed=int((time<17).sum()),worst=float(drop.max()/43200),
                         by_student=sums.sum(1).tolist(),
                         prefix=[dict(mean=float(x.mean()),held=int((x>=.8).sum()))
                                 for x in checkpoints.transpose(2,0,1)])
        values = []
        items = tuple(arm[k].astype(float) for k in ('paid','hits','old'))
        for start in range(0,len(users),64):
            sub = slice(start,start+64)
            row = _cells(items,boards[sub])
            values.append(((users[sub,:,None,None]*parts(row['stable'],row['cost'])).sum((1,2)))/18.)
        draws[m] = np.concatenate(values)
        np.testing.assert_allclose(draws[m][0]*18,sums.sum((0,1)))
    diff = draws['bank']-draws['solo']
    result['difference_per_student'] = [_interval(x) for x in diff.T]
    costs = data['bank']['paid'].sum(1)-data['solo']['paid'].sum(1)
    result['student_wins_ties_losses'] = [int((costs<0).sum()),int((costs==0).sum()),int((costs>0).sum())]
    np.testing.assert_allclose(diff.sum(1),users@costs/18.,atol=1.e-12)
    return result


if __name__=='__main__':
    report = dict(A=compute(DEFAULT),D=compute(DEFAULT.with_name('sound39_confirm_score.npz')))
    if OUT.exists():
        assert json.loads(OUT.read_bytes())==report
    else:
        with OUT.open('x') as f:
            json.dump(report,f,allow_nan=False,indent=1)
    for k,v in report.items():
        print(k,v['difference_per_student'],v['student_wins_ties_losses'])
        for m in ('bank','solo'):
            r = v[m]
            print(m,r['total'],r['late'],r['worst'],r['prefix'][4])
