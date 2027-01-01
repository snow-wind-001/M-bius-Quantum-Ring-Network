"""Certify finite-key retrieval capacity with explicit witnesses and exclusions."""
from __future__ import annotations

from collections import Counter
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from analysis import strait46_limits as base

data = base.audit
OUT = data.DATA/'strait46_certificate.json'


def majority(bits: np.ndarray, pivot: int) -> np.ndarray:
    """Break ties using a fixed task's response. All decisions are binary."""
    mass = bits.astype(np.int64).sum(0)
    return (2*mass>len(bits)) | ((2*mass==len(bits)) & bits[pivot])


def verify(group: tuple, cert: dict, answers: np.ndarray, budget: int) -> dict:
    """Check exclusions and construct a full exam decision vector for every witness."""
    targets = answers[list(group)]
    if cert['status']=='no':
        w = np.array(cert['weights'],np.int64)
        assert w.min()>=0 and len(w)==len(group)
        required = np.minimum(w@targets,w@(~targets)).sum()
        assert required==cert['minimum'] and required>budget*sum(w)
        return cert
    if cert['status']=='yes':
        labels = (1<<np.arange(len(targets)))@targets
        choices = np.zeros(labels.size,bool)
        for key,n in cert['right_per_pattern'].items():
            indices = np.flatnonzero(labels==int(key))
            assert 0<=n<=len(indices)
            choices[indices[:n]] = True
        err = (targets!=choices).sum(1)
        assert err.tolist()==cert['errors'] and np.all(err<=budget)
        return cert
    assert cert['status']=='unknown'
    for pivot in range(len(targets)):
        v = majority(targets,pivot)
        err = (targets!=v).sum(1)
        if err.max()<=budget:
            return dict(status='yes',tie_task=group[pivot],errors=err.tolist())
    raise ValueError('unresolved finite bound')


def main() -> None:
    prev = json.loads(base.OUT.read_bytes())
    assert all(data.digest(Path(k))==v for k,v in prev['sources'].items())
    rows = json.loads((data.DATA/'strait46_panel.json').read_bytes())['panels']
    grid = np.asarray([r['ownership'] for r in rows])
    points = np.asarray([r['points'] for r in rows])
    answers = np.concatenate([data.decisions(y*grid,points,True)[0].reshape(9,-1)
                              for y in (1,-1)])
    proof,extra,summary = {},{},{}
    for k,v in prev['certificates'].items():
        group = tuple(map(int,k.split(',')))
        proof[group] = verify(group,v,answers,base.BUDGET)
        if v['status']=='unknown':
            extra[k] = proof[group]
    for mode,stats in prev['summary'].items():
        total,passed,correct = 0,[],0
        for sample in stats['by_student']:
            n = 0
            for entry in sample:
                labels = entry['targets']
                target = answers[labels]
                choice = majority(target,0)
                correct += int((choice==target).sum())
                values = Counter(labels)
                sets = [ids for k in range(1,len(values)+1)
                        for ids in combinations(sorted(values),k)]
                def count(g):
                    return sum(values[k] for k in g)
                best = max(count(g) for g in sets if proof.get(g,{}).get('status')=='yes')
                for g in sets:
                    if count(g)>best:
                        assert proof[g]['status']=='no'
                assert entry['lower']<=best<=entry['upper']
                n += best
                total += len(labels)
            passed.append(n)
        assert total==486 and correct==stats['correct']
        summary[mode] = dict(passed=sum(passed),by_student=passed,correct=correct,
                             max_accuracy=correct/(total*43200))
        print(mode,summary[mode]['passed'],correct,flush=True)
    payload = dict(exact=summary,new_witnesses=extra,verified=len(proof),
                   sources={str(p.resolve().relative_to(data.DATA.parents[1])):data.digest(p)
                            for p in (base.OUT,Path(__file__))})
    if OUT.exists():
        assert payload==json.loads(OUT.read_bytes())
    else:
        with OUT.open('x') as out:
            json.dump(payload,out,indent=1,allow_nan=False)


if __name__=='__main__':
    main()
