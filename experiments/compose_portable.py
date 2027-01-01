"""Fresh-seed tests after the linear-only access bottleneck surfaced."""
from __future__ import annotations

import argparse
import json

from experiments.compose_online import ROOT, Student, inputs, run, sample
from mqr.studies.compose_portable import Compact, Portable


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', required=True, type=int)
    args = parser.parse_args()
    seed = args.seed
    event, forms = inputs()
    data = sample(seed, 'cross', event)
    rows = []
    for key in ('portable', 'reference', 'compact', 'matched', 'dense_matched', 'full', 'local',
                'cheap', 'free', 'reset'):
        mode = 'active' if key in ('portable', 'reference', 'compact', 'reset') else key
        cls = {'reference': Student, 'compact': Compact}.get(key, Portable)
        rec = run(seed, mode, event, forms, data, factory=cls, reset=key == 'reset',
                  reference=rows[0] if mode.endswith('matched') else None,
                  export=key == 'portable' and seed in (7501, 7502, 7503, 7504))
        rec['mode'] = key
        rows.append(rec)
        if key != 'reset':
            print(seed, key, {k:round(v, 4) for k, v in rec['metrics'].items()}, flush=True)
    target = ROOT/'.external'/f'compose_main_portable_{seed}.json'
    target.write_text(json.dumps(rows, separators=(',', ':'), allow_nan=False))


if __name__ == '__main__':
    main()
