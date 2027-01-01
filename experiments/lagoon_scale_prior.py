"""Independent E24 students, prior by evidence competition and matched phase control."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import numpy as np

from analysis.sail_summary import paired
from experiments.lagoon_scale import ROOT, run
from mqr.studies.lagoon_scale_prior import ARMS, Candidate, memory

SEEDS = range(24641, 24673)
PLAN = ROOT/'analysis/lagoon_scale_prior_plan.md'
OUT = ROOT/'analysis/results/lagoon_scale_prior.json'


def evaluate(seed: int) -> tuple:
    _, row = run(seed, modes=ARMS, factory=Candidate, bank_factory=memory)
    arms = row['methods']
    if any(arms['both'][k] != arms['phase'][k] for k in ('trace', 'ledger')):
        raise AssertionError('Mismatched phase encoding')
    for method in arms.values():
        trials = [r for r in method['ledger'] if r['group'] in ('X', 'Z')]
        summary = method['summary']
        for k in ('joint', 'n80', 'paid', 'single', 'exact'):
            summary['all_'+k] = sum(r[k] for r in trials)/len(trials)
        summary['premature'] = sum(r['code'] is not None and r['code'] < 32 for r in trials)
        summary['miss'] = sum(r['n80'] > 64 for r in trials)
    return seed, row


def main() -> None:
    rows = {}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for seed, row in pool.map(evaluate, SEEDS):
            rows[seed] = row
            print(seed, row['methods']['phase']['summary']['all_joint'], flush=True)
    data = {m: [r['methods'][m]['summary'] for r in rows.values()] for m in ARMS}
    means = {m: {k: np.mean([x[k] for x in group]) for k in group[0]} for m, group in data.items()}
    def diff(a, b):
        return {k: paired([x[k]-y[k] for x, y in zip(data[a], data[b])]) for k in means[a]}
    report = dict(plan=sha256(PLAN.read_bytes()).hexdigest(), means=means, rows=rows,
                  both_minus={m: diff('both', m) for m in ('base', 'strict', 'known')},
                  known_minus_base=diff('known', 'base'))
    OUT.write_text(json.dumps(report, allow_nan=False, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    main()

