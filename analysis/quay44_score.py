"""E44. Compare the fixed E43 spatial predictors on two new and isolated panels."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from analysis import quay44_panel_audit as audit, tide43_score as prior
from experiments import quay44_panel as panel

OUT = panel.env.DATA / 'quay44_score.json'
ARCHIVE = OUT.with_suffix('.npz')
base = prior.base
digest = base.fit.old.digest
MODELS = prior.MODELS
evaluate = prior.evaluate


def check_inputs() -> dict:
    """Reject stale split evidence before either panel contributes to a score."""
    obj = json.loads(audit.OUT.read_bytes())
    panel.env.require(obj['disjoint_pairs'] == len(obj['intersections']) == 66
                      and not any(obj['intersections'].values()), 'invalid split audit')
    panel.env.require(digest(audit.prior.OUT) == obj['prior'], 'changed earlier audit')
    keys = {k: digest(p) for k, p in panel.PATHS.items()}
    panel.env.require(keys == {k: row['file_sha256'] for k, row in obj['data'].items()},
                      'unaudited panel files')
    return keys


def main() -> None:
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    keys = check_inputs()
    data, result, timing = {}, {}, {}
    for key in ('exam', 'online'):
        result[key], arrays, timing[key] = evaluate(panel.load(key))
        data.update({f'{key}_{k}': arr for k, arr in arrays.items()})
        print(key, result[key]['scores']['change']['more'], flush=True)
    panel.env.require(keys == check_inputs(), 'inputs changed during scoring')
    result['passed_both'] = [m for m in MODELS if all(result[k]['gates'][m] for k in keys)]
    if ARCHIVE.exists():
        with np.load(ARCHIVE, allow_pickle=False) as saved:
            panel.env.require(set(saved) == set(data), 'different models')
            for k, v in data.items():
                np.testing.assert_array_equal(v, saved[k])
    else:
        with ARCHIVE.open('xb') as f:
            np.savez_compressed(f, **data)
    files = [Path(__file__), Path(prior.__file__), Path(base.__file__), Path(base.ref.__file__),
             Path(base.audit.__file__), Path(audit.__file__), audit.OUT, Path(panel.__file__),
             Path('analysis/quay44_panel.md'), *panel.PATHS.values(), ARCHIVE, base.fit.old.OUT,
             *[panel.env.DATA/f'crossing42_fit_{m}.json' for m in MODELS[:3]]]
    result['sources'] = {p.name: digest(p) for p in files}
    if OUT.exists():
        prev = json.loads(OUT.read_bytes())
        prev.pop('seconds')
        panel.env.require(prev == result, 'changed spatial scores')
    else:
        with OUT.open('x') as f:
            json.dump(dict(result, seconds=timing), f, indent=1, allow_nan=False)
    print(result['passed_both'])


if __name__ == '__main__':
    main()
