"""Audit single- and double-threshold E29 receipts against the raw query."""

from hashlib import sha256
import json

import numpy as np

from analysis.reef_memory_active_check import (FILE as PRIOR, comparison, direct, inspect,
                                                summarize)
from experiments.reef_memory_threshold import ARMS, FILE, SEEDS, base, inputs

DEST = FILE.with_name('reef_memory_threshold_check.json')


def main() -> None:
    raw = json.loads(FILE.read_bytes())
    assert raw['inputs'] == inputs()
    for path in (base.RAW, PRIOR):
        assert not set(raw['records']).intersection(json.loads(path.read_bytes())['records'])
    _, pairs, lags, truth, labels = base.unpack(raw['records'])
    probs = direct(truth, pairs, lags, 'ring', 32)
    choices = (probs > .5) | ((probs == .5) & (pairs[:, 1:] < pairs[:, :1]))
    n = base.PANEL
    grid = (labels[:n, :, None] == choices[:n, None, :]).sum(0)
    assert np.array_equal(grid, raw['grid'])
    rows = {role: [] for role in ARMS}
    for j, seed in enumerate(SEEDS):
        sl = slice(n + j * base.PER_STUDENT, n + (j + 1) * base.PER_STUDENT)
        stream = raw['streams'][str(seed)]
        assert stream['single'] == stream['queue']
        for role in ARMS:
            name = role if role != 'queue' else 'single_queue'
            result, _ = inspect(seed, name, stream[role], grid, probs[sl],
                                labels[sl], choices[sl])
            rows[role].append(result)
    differences = {a + '-' + b: comparison(rows[a], rows[b]) for a in ('split', 'single')
                   for b in ('low', 'independent', 'lower')}
    gates = {}
    for k, d in differences.items():
        gates[k] = dict(cost=bool(d['paid'][2] < 0), exception=bool(d['exception_online'][1] >= -.03),
                        **{name: bool(d[name][1] >= -.02) for name in
                           ('new_online', 'new_passed', 'old_online', 'old_passed')})
    out = dict(digest=sha256(FILE.read_bytes()).hexdigest(),
               means={k: summarize(v) for k, v in rows.items()}, delta=differences,
               gates=gates)
    DEST.write_text(json.dumps(out, allow_nan=False, separators=(',', ':')) + '\n')
    print(gates, out['means']['single']['paid'], differences['single-low']['paid'])


if __name__ == '__main__':
    main()

