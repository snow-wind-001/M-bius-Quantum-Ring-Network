"""Exact and bracketed finite-panel limits for retrieval without a lesson number."""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

from analysis import strait46_audit as audit

OUT = audit.DATA/'strait46_limits.json'
BUDGET = 8640


def cover(bits: np.ndarray, budget: int) -> dict:
    """Find or exclude one output within budget of each row. No heuristic exclusions."""
    n,m = bits.shape
    if n==0:
        raise ValueError('empty target list')
    # Group coordinates by their binary pattern. A left choice errs for each right label.
    labels = bits.T.astype(np.int64)@(2**np.arange(n))
    counts = np.bincount(labels,minlength=2**n)
    active = np.nonzero(counts)[0]
    size = counts[active]
    data = (active[:,None]>>np.arange(n))&1
    slopes = 1-2*data
    left = size@data
    def proof(take):
        errors = left+take@slopes
        assert np.all(take>=0) and np.all(take<=size) and np.all(errors<=budget)
        return dict(status='yes',errors=errors.tolist(),right_per_pattern={
            str(k):int(v) for k,v in zip(active,take,strict=True) if v})
    def exclude(weights):
        votes = data@weights
        required = int(size@np.minimum(votes,weights.sum()-votes))
        if required>budget*int(weights.sum()):
            return dict(status='no',weights=weights.tolist(),minimum=required)
    for indices in [tuple(range(n)),*combinations(range(n),2)]:
        cert = exclude(np.isin(np.arange(n),indices).astype(np.int64))
        if cert:
            return cert
    # Majority center, then flip the best coordinates to reduce excess at outlying rows.
    votes = data.sum(1)
    take = np.where(2*votes>n,size,np.where(2*votes==n,size//2,0))
    for _ in range(256):
        err = left+take@slopes
        if err.max()<=budget:
            return proof(take)
        excess = np.maximum(err-budget,0)
        direction = np.sign(-slopes@excess).astype(np.int64)
        amount = np.where(direction>0,size-take,take)
        direction[amount==0] = 0
        choices = slopes*direction[:,None]
        # Never accept an approximate witness. Search an integer segment explicitly.
        j = int(np.argmin(choices@excess))
        if choices[j]@excess>=0:
            break
        low,high = 0,int(amount[j])
        def cost(k):
            excess = np.maximum(err+choices[j]*k-budget,0)
            return int(excess@excess)
        while low<high:
            mid = (low+high)//2
            if cost(mid+1)<cost(mid):
                low = mid+1
            else:
                high = mid
        if not low:
            break
        take[j] += direction[j]*low
    if n<=6:
        for row in product(range(4),repeat=n):
            cert = exclude(np.asarray(row))
            if cert:
                return cert
    return dict(status='unknown')


def bound(targets: tuple, certificate) -> dict:
    """Count multiplicities of identical lessons; all nonempty subsets are eligible."""
    freq = Counter(targets)
    order = sorted((tuple(g) for n in range(1,len(freq)+1)
                    for g in combinations(sorted(freq),n)),key=lambda g:-sum(freq[t] for t in g))
    lower,upper,witness = 0,0,None
    for group in order:
        cost = sum(freq[t] for t in group)
        status = certificate(group)['status']
        if status!='no':
            upper = max(upper,cost)
        if status=='yes':
            lower,witness = cost,group
            break
    assert 0<lower<=upper<=len(targets)
    return dict(targets=list(targets),lower=lower,upper=upper,witness=list(witness))


def main() -> None:
    panel = audit.DATA/'strait46_panel.json'
    rows = json.loads(panel.read_bytes())['panels']
    grid = np.asarray([r['ownership'] for r in rows])
    points = np.asarray([r['points'] for r in rows])
    answers = np.concatenate([audit.decisions(y*grid,points,True)[0].reshape(9,-1)
                              for y in (1,-1)])
    assert not np.any(answers[:9]==answers[9:])
    assert answers.shape==(18,43200)
    certificates = {}
    @lru_cache(maxsize=None)
    def certify(group):
        result = cover(answers[list(group)],BUDGET)
        certificates[','.join(map(str,group))] = result
        return result
    results = {}
    for mode in ('public','literal','with_sign','lesson'):
        subsets = []
        correct = 0
        for seed in audit.SEEDS:
            groups = {}
            for i,(j,y,name,word,q) in enumerate(audit.schedule(seed)):
                key = {'public':(name,int(q.argmax())), 'literal':(name,word),
                       'with_sign':(name,word,y),'lesson':(i,)}[mode]
                groups.setdefault(key,[]).append(j+9*(y<0))
            sample = []
            for values in groups.values():
                stats = bound(tuple(values),certify)
                n = len(values)
                votes = answers[values].sum(0)
                correct += int(np.maximum(votes,n-votes).sum())
                sample.append(stats)
            subsets.append(sample)
        results[mode] = dict(by_student=subsets,correct=correct,
            lower=sum(r['lower'] for s in subsets for r in s),
            upper=sum(r['upper'] for s in subsets for r in s))
        print(mode,results[mode]['lower'],results[mode]['upper'],correct/(486*43200),flush=True)
    paths = [panel,audit.PHRASES,audit.DATA/'strait46_words.json',Path(__file__),
             Path(audit.__file__),Path(audit.old.__file__),audit.DATA/'berth_text.json']
    payload = dict(sources={str(p.relative_to(audit.DATA.parents[1])):audit.digest(p) for p in paths},
                   summary=results,certificates=certificates)
    if OUT.exists():
        assert payload==json.loads(OUT.read_bytes())
    else:
        with OUT.open('x') as f:
            json.dump(payload,f,indent=1,ensure_ascii=False,allow_nan=False)


if __name__=='__main__':
    main()
