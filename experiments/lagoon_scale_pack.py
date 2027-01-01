"""E24 matched-budget rerun, with exact trace and intervention checks."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json

import numpy as np

from analysis.sail_summary import paired
from experiments.lagoon_scale import OUT as ORIGINAL, ROOT, SEEDS, run
from mqr.studies.lagoon_scale_pack import PackedStudent, packed_bank

PLAN = ROOT/'analysis/lagoon_scale_pack_plan.md'
OUT = ROOT/'analysis/results/lagoon_scale_pack.json'


def simulate(seed: int) -> tuple:
    return run(seed, modes=('phase5',), factory=PackedStudent, bank_factory=packed_bank)


def main() -> None:
    source = json.loads(ORIGINAL.read_bytes())
    rows = {}
    students = []
    four = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        for seed, row in pool.map(simulate, SEEDS):
            old = source['rows'][str(seed)]
            trial = row['methods']['phase5']
            direct = old['methods']['packed5']
            if old['stream'] != row['stream'] or trial['trace'] != direct['trace']:
                raise AssertionError('Mismatched query, action or payment')
            if trial['ledger'] != direct['ledger'] or trial['summary']['peak'] > 10:
                raise AssertionError('Mismatched interventions or quota')
            students.append(trial['summary'])
            four.append(old['methods']['ring4']['summary'])
            rows[seed] = row
            print(seed, trial['summary']['X_joint'], flush=True)
    means = {k: np.mean([s[k] for s in students]) for k in students[0]}
    compare = {k: paired([x[k]-y[k] for x, y in zip(students, four)]) for k in means}
    report = dict(plan=sha256(PLAN.read_bytes()).hexdigest(),
                  source=sha256(ORIGINAL.read_bytes()).hexdigest(), rows=rows,
                  means=means, phase5_minus_ring4=compare)
    OUT.write_text(json.dumps(report, allow_nan=False, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    main()

