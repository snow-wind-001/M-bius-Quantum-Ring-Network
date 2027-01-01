"""Diagnostic paired rerun with old outputs checked after every lesson."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json

from analysis.sail_summary import paired
from experiments.lagoon_study import OUT,ROOT,SEEDS,courses,evaluate_arm
from mqr.studies.lagoon_guard import StudentWithGuard

PLAN = ROOT/'analysis/lagoon_backcheck_plan.md'


def run(seed: int) -> tuple:
    tasks,held = courses(seed)
    result = {}
    for m in ('legacy','semantic'):
        data = evaluate_arm(seed,m,tasks,held,False,factory=StudentWithGuard)
        ls = data['ledger']
        result[m] = dict(total=data['summary']['total'],blind=data['summary']['transfer'],
                         final=sum(r['final'] for r in ls),old=sum(r['old'] for r in ls),
                         improved=sum(r['old'] and not r['final'] for r in ls),
                         declined=sum(r['loss'] for r in ls),
                         failures=[r['index'] for r in ls if r['loss']],
                         worse_after_success=sum(r['loss']*r['accepted'] for r in ls))
    return seed,result


def main() -> None:
    old = json.loads((OUT/'lagoon_study.json').read_text())['rows']
    with ProcessPoolExecutor(max_workers=3) as pool:
        data = dict(pool.map(run,SEEDS))
    for seed,row in data.items():
        assert old[str(seed)]['semantic']['summary']['total']==row['legacy']['total']
        assert old[str(seed)]['semantic']['summary']['transfer']==row['legacy']['blind']
    keys = ('total','blind','final','old','improved','declined','worse_after_success')
    sums = {m:{k:sum(row[m][k] for row in data.values()) for k in keys}
            for m in ('legacy','semantic')}
    diff = {k:paired([row['semantic'][k]-row['legacy'][k] for row in data.values()]) for k in keys}
    from collections import Counter
    hits = Counter(sum(parts) for row in old.values() for parts in row['semantic']['blind'][-1]['trial_hits'])
    result = dict(rows=data,sums=sums,delta=diff,held_parts=dict(hits),
                  plan=sha256(PLAN.read_bytes()).hexdigest())
    (OUT/'lagoon_backcheck.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    print(sums,diff,hits)


if __name__=='__main__':
    main()
