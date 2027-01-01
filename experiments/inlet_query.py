"""New students. Compare query gates while holding the verification threshold fixed."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json

from experiments.inlet_study import OUT, ROOT, run, summarize
from mqr.studies.inlet_agent import Student, prior
from mqr.studies.inlet_scale_gate import gated

PLAN = ROOT/'analysis/inlet_query_plan.md'
METHODS = ('joint','cold','fixed','dense','gate')
SEEDS = range(23911,23943)


def student(arm: str) -> Student:
    return Student(arm if arm=='cold' else 'joint',
                   threshold=.995, selective=arm=='fixed', distribution=gated if arm=='gate' else prior,
                   relative=arm in ('joint','cold','gate'))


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
    (OUT/'inlet_query.json').write_text(json.dumps(obj,allow_nan=False,separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
