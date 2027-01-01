"""E23 supplementary fixed queue with the same selector on the same bridge streams."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json

import numpy as np

from analysis.sail_summary import paired
from experiments.fjord_scale import run
from experiments.inlet_scale import ROOT, course, trace_stages
from experiments.inlet_scale_gate import OUT as DYNAMIC, SEEDS
from mqr.studies.fjord_scale import Learner
from mqr.studies.inlet_scale_gate import GateRace

PLAN = ROOT/'analysis/inlet_scale_fixed_plan.md'
OUT = ROOT/'analysis/results/inlet_scale_fixed.json'


class Fixed(Learner):
    def __init__(self, _: str):
        super().__init__('fifo32')
        self.contest = GateRace


def evaluate(seed: int) -> tuple:
    _, row = run(seed, modes=('fixed',), factory=Fixed, curriculum=course, sizes={'X': 66})
    trace_stages(row['methods']['fixed'])
    return seed, row


def main() -> None:
    dynamic = json.loads(DYNAMIC.read_bytes())['rows']
    rows, a, b = {}, [], []
    with ProcessPoolExecutor(max_workers=2) as pool:
        for seed, row in pool.map(evaluate, SEEDS):
            original = dynamic[str(seed)]['bridge']
            if row['panels'] != original['panels']:
                raise AssertionError('Mismatched held-out exams')
            a.append(original['methods']['gate']['summary'])
            b.append(row['methods']['fixed']['summary'])
            rows[seed] = row
            print(seed, b[-1]['paid'], flush=True)
    means = {k: np.mean([x[k] for x in b]) for k in b[0]}
    contrasts = {k: paired([x[k]-y[k] for x, y in zip(a, b)]) for k in b[0]}
    report = dict(plan=sha256(PLAN.read_bytes()).hexdigest(), dynamic=sha256(DYNAMIC.read_bytes()).hexdigest(),
                  means=means, gate_minus_fixed=contrasts, rows=rows)
    OUT.write_text(json.dumps(report, allow_nan=False, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    main()

