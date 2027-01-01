"""Independent replication after observing certification errors in the first cohort."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json

from experiments.inlet_study import OUT, ROOT, run, summarize
from mqr.studies.inlet_agent import Student

PLAN = ROOT/'analysis/inlet_confirm_plan.md'
METHODS = ('joint','cold','legacy','selective','blind','newcomer')
SEEDS = range(23801,23865)


def student(arm: str) -> Student:
    return Student(arm if arm in ('cold','blind') else 'joint',
                   threshold=.96 if arm=='legacy' else .995, selective=arm=='selective')


def evaluate(seed: int) -> tuple:
    return seed,run(seed,modes=METHODS,factory=student)


def main() -> None:
    rows = {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for seed,data in pool.map(evaluate,SEEDS):
            rows[seed] = data
            print(seed,data['arms']['joint']['summary']['total'],flush=True)
    obj = summarize(rows)
    obj['inputs'][PLAN.name] = sha256(PLAN.read_bytes()).hexdigest()
    (OUT/'inlet_confirm.json').write_text(json.dumps(obj,allow_nan=False,separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
