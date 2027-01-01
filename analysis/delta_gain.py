"""Exploratory, student-clustered feedback contrasts including censored students."""
import json
import numpy as np

from analysis.sail_summary import paired
from experiments.delta_confirm import OUT as SEARCH
from experiments.delta_trust import DATA, OUT as TRUST, KINDS, digest


def block(rows: list) -> dict:
    stats = {}
    for name in ('reuse','fresh'):
        diff = []
        for row in rows:
            groups = row['live'][name]
            fees = {a:np.asarray([t['paid'] for t in groups[a]['rows']]) for a in ('search','novel')}
            savings = fees['novel']-fees['search']
            diff.append(savings[-8:].mean()-savings[:8].mean())
        stats[name] = paired(diff)
    return stats


def curriculum(rows: list, env: str) -> dict:
    courses = [row[env] for row in rows]
    fees,counts = {},{}
    for arm in ('adaptive','cold_adaptive'):
        fees[arm] = np.array([[s['paid'] for s in p[arm]['lessons'][-16:]] for p in courses])
        counts[arm] = np.array([[s['n80'] for s in p[arm]['lessons'][-16:]] for p in courses])
    upfront = np.array([p['adaptive']['total']-p['adaptive']['paid'] for p in courses])
    saved = fees['cold_adaptive']-fees['adaptive']
    running = saved.cumsum(1)-upfront[:,None]
    cold,warm = counts['cold_adaptive'],counts['adaptive']
    valid = (cold>0)&(cold<=32)&(warm<=32)
    rates = {}
    for limit in (0,4,8,12,16,24,32):
        rates[limit] = dict(cold=int((cold<=limit).sum()),warm=int((warm<=limit).sum()),
                            difference=paired(((warm<=limit)*1.-(cold<=limit)*1.).mean(1)))
    return dict(rates=rates,eligible=int(valid.sum()),total=int(valid.size),
                conditional_gain=float(np.mean((cold[valid]-warm[valid])/cold[valid])),
                n80_difference=paired((warm-cold).mean(1)),
                later_minus_early=paired(saved[:,8:].mean(1)-saved[:,:8].mean(1)),
                net=[paired(v) for v in running.T],positive=int((running[:,-1]>0).sum()))


def main() -> None:
    rows = list(json.loads(TRUST.read_text())['rows'].values())
    report = {env:curriculum(rows,env) for env in KINDS}
    results = dict(trust=digest(TRUST),search=digest(SEARCH),curriculum=report,
                   block=block(list(json.loads(SEARCH.read_text())['rows'].values())))
    (DATA/'delta_gain.json').write_text(json.dumps(results,indent=1,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
