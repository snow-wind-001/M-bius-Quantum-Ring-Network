"""Independent students with rotated test items and concealed local exceptions."""
from concurrent.futures import ProcessPoolExecutor
import json

from experiments.lagoon_study import OUT,ROOT,courses,evaluate_arm,summarize
from mqr.studies.lagoon_guard import StudentWithGuard

PLAN = ROOT/'analysis/lagoon_guard_plan.md'
SEEDS = range(24701,24733)
MODES = ('semantic','legacy','ridge','free','cold','lexical')


def evaluate(seed: int) -> tuple:
    result = {}
    for kind in ('ordinary','conflict'):
        tasks,test = courses(seed,kind=='conflict',True)
        result[kind] = {arm:evaluate_arm(seed,arm,tasks,test,False,factory=StudentWithGuard)
                        for arm in MODES}
    return seed,result


def main() -> None:
    rows = dict(ordinary={},conflict={})
    with ProcessPoolExecutor(max_workers=3) as pool:
        for seed,data in pool.map(evaluate,SEEDS):
            for k,entry in data.items():
                rows[k][seed] = entry
            print(seed,data['ordinary']['semantic']['summary']['total'],flush=True)
    results = {name:summarize(r,PLAN) for name,r in rows.items()}
    (OUT/'lagoon_guard.json').write_text(json.dumps(results,allow_nan=False,separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
