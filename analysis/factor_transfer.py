"""Post hoc E8 accounting by pre-lesson success. Never condition the primary estimate."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from .factor_summary import hit
else:
    from factor_summary import hit


def breakdown(data: list, draws: int = 10000) -> dict:
    """Reweight paired tasks by student multiplicities in each bootstrap sample."""
    entries = []
    for student in data:
        runs = {x['mode']: x['lessons'] for x in student['results']}
        log = []
        for a, b in zip(runs['factor'], runs['reset'], strict=True):
            if a['task'] != b['task'] or b['curve'][0]['pass90']:
                raise ValueError('Expected matched lessons and no reset pre-passes')
            log.append([a['curve'][0]['pass90'], a['decision']['n'], b['decision']['n'],
                        hit(a)[0], hit(b)[0], hit(a)[1] < 5, hit(b)[1] < 5])
        entries.append(log)
    rows = np.array(entries)
    ids = np.random.default_rng(8581).integers(len(data), size=(draws, len(data)))
    output = {}
    for key, success in [('pass', True), ('miss', False)]:
        mask = rows[:, :, 0] == success
        n = mask.sum(1)
        sums = (rows[:, :, 1:]*mask[:, :, None]).sum(1)
        if np.min(n[ids].sum(1)) == 0:
            raise ValueError('Empty stratum')
        means = sums.sum(0)/n.sum()
        stats = dict(lessons=int(n.sum()), paid=means[:2].tolist(), wait=means[2:4].tolist(),
                     reached=means[4:].tolist())
        for metric, i in [('paid', 0), ('wait', 2)]:
            delta = sums[:, i]-sums[:, i+1]
            bs = delta[ids].sum(1)/n[ids].sum(1)
            stats[metric+'_diff'] = [float(delta.sum()/n.sum()), *np.quantile(bs, [.025,.975]).tolist()]
            stats[metric+'_saved_sum'] = int(-delta.sum())
        output[key] = stats
    return output


if __name__ == '__main__':
    root = Path(__file__).resolve().parent/'results'
    archive = (root/'factor_main.json.gz').read_bytes()
    sha = hashlib.sha256(archive).hexdigest()
    if sha != json.loads((root/'factor_summary.json').read_text())['sha256']:
        raise ValueError('Unexpected main archive')
    results = breakdown(json.loads(gzip.decompress(archive)))
    results.update(sha256=sha, order=['factor', 'reset'], seed=8581, draws=10000,
                   caveat='Exploratory. The experienced policy defines the subgroup. No causal interpretation.')
    (root/'factor_transfer.json').write_text(json.dumps(results, indent=2, allow_nan=False)+'\n')
    print(results)
