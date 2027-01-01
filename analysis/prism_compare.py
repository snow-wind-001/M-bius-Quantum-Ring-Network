"""Post-hoc comparisons against the same actively querying cold learner, within each cohort."""
from __future__ import annotations

from hashlib import sha256
import json

import numpy as np

from analysis.prism_score import NAMES, average, interval, measures, paired, slices
from experiments import prism_query, prism_floor, prism_prefix


def compare(module, world: str) -> dict:
    """Keep [student,36] paired outcomes together when resampling a change in the gap."""
    path = module.FILE
    scores = json.loads(path.with_name(path.stem+'_score.json').read_text())
    assert sha256(path.read_bytes()).hexdigest()==scores['digest']
    masks = slices(module.SEEDS,world)
    results = {}
    with np.load(path,allow_pickle=False) as z:
        assert json.loads(str(z['inputs']))==module.lock()
        cold = measures(z,world+'_coldpick_')
        modes = z['modes'].tolist()
        assert modes==scores['modes'] and z['seeds'].tolist()==list(module.SEEDS)
        for mode in modes:
            if mode=='coldpick':
                continue
            m = measures(z,world+'_'+mode+'_')
            r = paired(m,cold,masks)
            if mode==modes[0]:
                assert scores[world]['coldpick']['vs']==r
            for key,start,end in [('change','early','late'),('recovery','shock','return')]:
                if start in masks:
                    r[key] = {}
                    for name in NAMES:
                        diff = m[name]-cold[name]
                        r[key][name] = interval(average(diff,masks[end])-average(diff,masks[start]))
            results[mode] = r
    return results


def main() -> None:
    path = prism_query.FILE.with_name('prism_compare.json')
    out = {batch:compare(module,world) for batch,module,world in (
        ('C_stable',prism_query,'stable'),('C_break',prism_query,'break'),
        ('D_break',prism_floor,'break'),('E_break',prism_prefix,'break'))}
    if path.exists():
        assert json.loads(path.read_text())==out
    else:
        with path.open('x') as f:
            f.write(json.dumps(out,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
