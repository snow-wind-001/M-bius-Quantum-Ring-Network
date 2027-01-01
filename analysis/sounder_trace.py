"""Contrast two rules on each fixed purchase tape with the same expert predictions."""
from __future__ import annotations

import json
import numpy as np

from analysis.sail_summary import paired
from experiments.sounder_study import OUT, lock
from mqr.studies.sounder_agent import SHARE


def replay(ledger: list[dict], owner: str) -> dict:
    """Unrolled forward probability on a fixed sequence of contexts and observations."""
    if owner not in ('learn', 'equal'):
        raise ValueError(owner)
    state = np.full((2, 4), .25)
    gain = np.zeros(2)
    evidence = np.zeros((2, 4))
    for r in ledger:
        c = r['context']
        v = np.exp(r['ratio'])
        a = state[c] * v
        z, b = a.sum(), v.mean()
        assert abs((z if owner == 'learn' else b) - 1) < 1.e-9
        gain[c] += np.log(z) - np.log(b)
        state[c] = (1. - SHARE) * a / z + SHARE / 4
        evidence[c] += np.log(z) - np.log(v)
    return dict(novel=gain[0], familiar=gain[1], total=gain.sum(),
                novel_best=evidence[0].min(), familiar_best=evidence[1].min())


def summarize(rows: list[dict], method: str) -> dict:
    tape = [replay(v[method]['ledger'], method.rstrip('0123456789')) for v in rows]
    return dict(**{k: paired([v[k] for v in tape]) for k in tape[0]},
                positive=sum(int(v['total'] > 0) for v in tape))


def main() -> None:
    stats = {}
    for stream in ('study', 'stress'):
        data = json.loads((OUT/f'sounder_{stream}.json').read_text())
        assert data['inputs'] == lock()
        rows = list(data['rows'].values())
        for method in rows[0]:
            if method.startswith(('learn', 'equal')):
                stats[method] = summarize(rows, method)
    (OUT/'sounder_trace.json').write_text(json.dumps(stats, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
