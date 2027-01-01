"""Independent post-acquisition checks on E25 pressure, bootstrap and budget streams."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from analysis.sail_summary import paired
from experiments import shoal_reserve, shoal_pilot, shoal_budget
from experiments.shoal_study import ROOT, OUT


def read(name: str, first: int) -> dict:
    d = json.loads((OUT/f'shoal_{name}.json').read_text())
    for path, digest in d['inputs'].items():
        assert sha256((ROOT/path).read_bytes()).hexdigest()==digest, path
    assert list(map(int,d['rows'])) == list(range(first, first+32))
    return d


def check_pressure() -> dict:
    d = read('reserve',25301)
    checks = 0
    for sid,record in d['rows'].items():
        for g,pair in record.items():
            for arm,row in pair.items():
                if sid=='25301':
                    assert shoal_reserve.run((int(sid),int(g),arm))[-1]==row
                ls = row['ledger']
                assert len(ls)==116
                assert sum(r['paid'] for r in ls)==row['summary']['paid']
                for pos,k in enumerate(('raw','protected')):
                    lost = set()
                    for i,v in enumerate(ls):
                        assert v['active'][-1]==i and len(v['active'])==len(v[k])
                        assert int(v[k][-1])==v['ok'][pos]
                        for j,val in zip(v['active'],v[k]):
                            if int(val)<ls[j]['ok'][pos]:
                                lost.add(j)
                    assert len(lost)==row['summary'][k+'_loss']
                    checks += 1
    return dict(records=checks,replayed=2*(1+3)*116)


def check_pilot() -> dict:
    d = read('pilot',25401)
    out = {}
    for m in shoal_pilot.MODES:
        x = []
        for sid,student in d['rows'].items():
            row = student[m]
            if sid=='25401':
                assert shoal_pilot.run((int(sid),m))[-1]==row
            ls = row['ledger']
            assert all(r['paid']<=16 and
                       (not r['accepted'] or r['prior']*1.88**r['paid']>=256*.995-1e-9)
                       for r in ls)
            assert sum(r['paid'] for r in ls)==row['summary']['fee']
            assert sum(r['accepted'] for r in ls)==row['summary']['accepted']
            x.append(sum(r['accepted'] for r in ls))
        out[m]=dict(accepted=sum(x),started=sum(t>0 for t in x))
    return out


def check_budget() -> dict:
    d = read('budget',25601)
    arm_stats = {}
    for mode in shoal_budget.ARMS:
        rates, fees, increases = [], [], []
        for sid,r in d['rows'].items():
            v = r[mode]
            if sid=='25601':
                assert shoal_budget.run((int(sid),mode))[-1]==v
            ls = v['ledger']
            assert len(ls)==116 and all(len(k['margin'])==3 and k['paid']<=int(mode[-2:]) for k in ls)
            fees.append(sum(k['paid'] for k in ls))
            tasks = [k for k in ls if k['kind'] in ('regular','exception')]
            assert len(tasks)==96
            rates.append(sum(k['formal'] for k in tasks)/96)
            increases.append(sum(k['paid'] for k in tasks[:32])/32-sum(k['paid'] for k in tasks[-32:])/32)
        np.testing.assert_allclose(paired(rates),d['stats'][mode]['formal'],rtol=0,atol=1.e-12)
        np.testing.assert_allclose(paired(fees),d['stats'][mode]['total'],rtol=0,atol=1.e-12)
        arm_stats[mode]=dict(improved=sum(t>0 for t in increases),early_minus_late=paired(increases),
                             above=sum(t>=.8 for t in rates))
    return arm_stats


def main() -> None:
    result = dict(reserve=check_pressure(), pilot=check_pilot(), budget=check_budget())
    (OUT/'shoal_audit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result)


if __name__=='__main__':
    main()
