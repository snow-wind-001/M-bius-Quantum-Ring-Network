"""E43. Recheck locked spatial predictors on two new panels, independently of actions."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from analysis import crossing42_score as base
from experiments import tide43_panel as panel

OUT = panel.env.DATA/'tide43_score.json'
ARCHIVE = OUT.with_suffix('.npz')
MODELS = ('rank','repeat','more','full','static')


def evaluate(rows: list) -> tuple:
    """Regenerate original views and two same-weight controls per time-aware network."""
    x = base.encoded(rows)
    pred = {'prior':np.stack([base.ref.prior(r['history']) for r in rows])}
    timing = {}
    for name in MODELS:
        estimates,seconds = base.predict(name,x,'cuda')
        pred.update(estimates)
        timing.update(seconds)
    stats,arrays = base.ref.evaluate(rows,pred)
    stats['detail'] = base.verify(rows,pred,arrays)
    changes = stats['scores']['change']
    stats['gates'] = {name:changes[name]['passed']==6 and changes[name]['accuracy'][1]>=.80
                      for name in MODELS}
    rng = np.random.default_rng(410928)
    draws = np.vstack([np.ones(120),rng.multinomial(120,np.full(120,1./120),2500)])
    counts = {name:arrays[name+'_correct'][3:].mean(0)/360. for name in pred}
    stats['differences'] = {f'more-{name}':base.ref._interval(draws@(counts['more']-counts[name])/120.)
                            for name in ('rank','repeat','more_now','more_cut','more_4101_single')}
    return stats,arrays,timing


def main() -> None:
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    data,result,timing = {},{},{}
    for key in ('exam','online'):
        result[key],arrays,timing[key] = evaluate(panel.load(key))
        data.update({f'{key}_{k}':arr for k,arr in arrays.items()})
        print(key,result[key]['scores']['change']['more'],flush=True)
    result['passed_both'] = [m for m in MODELS if all(result[k]['gates'][m] for k in ('exam','online'))]
    if ARCHIVE.exists():
        with np.load(ARCHIVE,allow_pickle=False) as saved:
            assert set(saved)==set(data)
            for k,v in data.items():
                np.testing.assert_array_equal(v,saved[k])
    else:
        with ARCHIVE.open('xb') as f:
            np.savez_compressed(f,**data)
    files = [Path(__file__),Path(base.__file__),Path(base.ref.__file__),Path(base.audit.__file__),
             Path('analysis/tide43_plan.md'),*panel.PATHS.values(),ARCHIVE,base.fit.old.OUT,
             *[panel.env.DATA/f'crossing42_fit_{m}.json' for m in MODELS[:3]]]
    result['sources'] = {p.name:base.fit.old.digest(p) for p in files}
    if OUT.exists():
        prev = json.loads(OUT.read_bytes())
        prev.pop('seconds')
        assert prev==result
    else:
        with OUT.open('x') as f:
            json.dump(dict(result,seconds=timing),f,indent=1,allow_nan=False)
    print(result['passed_both'])


if __name__=='__main__':
    main()
