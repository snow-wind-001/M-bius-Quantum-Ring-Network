"""Exploratory fixed transformation after finding sign collisions. No new teacher calls."""

from __future__ import annotations

import json

import numpy as np

from experiments.dune_engine_score import DATA, TEXTFILE, Exam, Pairing, first, second, digest
from mqr.studies.dune_engine import require, signs
from mqr.studies.dune_engine_pretrain import Head


def paid(row: dict, driver: str):
    """Only original paid decisions can reveal a ternary outcome."""
    for g in row['games'][driver]:
        for e in g['events']:
            pick, buy, _ = e['proposals'][0]
            if not buy:
                continue
            code = e['code']
            y = e['correct'][0] * (2 * pick - 1) * (1 - 2 * (code % 2))
            yield code // 2, np.array(e['x']), y


def main() -> None:
    source = json.loads(first.OUT.read_text())
    trial = json.loads(second.OUT.read_text())
    exam = Exam(trial['panels'], json.loads(TEXTFILE.read_text())['keys'])
    raw = np.stack([b['x'] for b in trial['panels'].values()])
    cuts = Pairing(len(trial['streams']), exam)
    estimates = {}
    for label, phi in [('sign', signs), ('continuous', np.tanh)]:
        pool = [[], []]
        billed = 0
        for seed in sorted(source['streams']):
            for q, x, y in paid(source['streams'][seed], 'shared'):
                billed += 1
                if y:
                    pool[q].append((phi(x), y))
        require(billed == trial['prior_paid'], 'pretraining receipts')
        matrix = np.stack([phi(x) for x in raw])

        def outcomes(r):
            y = exam.truth[::2]
            return np.where(y < 0, 0.5, (r > 0) == y)

        estimates['fixed'] = np.repeat(
            outcomes(np.stack([raw[:, 0]] * 2))[None], len(trial['streams']), 0
        )
        results, frozen = [], []
        for seed in second.SEEDS:
            s = [Head(data, True) for data in pool]
            frozen.append(outcomes(np.stack([matrix @ h.w for h in s])))
            row = trial['streams'][str(seed)]
            for q, x, y in paid(row, 'warm'):
                s[q].train(phi(x), y)
            require(sum(h.buys for h in s) == row['fees']['warm'], 'second receipts')
            results.append(outcomes(np.stack([matrix @ h.w for h in s])))
        estimates[label] = np.stack(results)
        estimates[label + '_frozen'] = np.stack(frozen)
    ref = json.loads((DATA / 'dune_engine_pretrain.json').read_text())
    require(cuts.measure(estimates['sign']) == ref['estimates']['warm']['late'], 'sign replay')
    result = dict(
        plan=digest(first.ROOT / 'analysis/dune_engine_continuous_plan.md'),
        source=digest(first.OUT),
        archive=digest(second.OUT),
    )
    for k, z in estimates.items():
        result[k] = dict(
            strict=cuts.measure(z),
            half=cuts.measure(z, True),
            families=exam.strict_components(z).mean(0).tolist(),
            delta=cuts.measure(z - estimates['fixed']),
        )
    result['continuous_minus_sign'] = cuts.measure(estimates['continuous'] - estimates['sign'])
    result['continuous_minus_frozen'] = cuts.measure(
        estimates['continuous'] - estimates['continuous_frozen']
    )
    file = DATA / 'dune_engine_continuous.json'
    data = json.dumps(result, indent=2, allow_nan=False) + '\n'
    if file.exists():
        require(file.read_text() == data, 'changed score')
    else:
        file.write_text(data)
    print(data)


if __name__ == '__main__':
    main()
