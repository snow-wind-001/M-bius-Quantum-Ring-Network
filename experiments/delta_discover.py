"""Can name usage be inferred without disclosing the teacher's candidate list?"""
from concurrent.futures import ProcessPoolExecutor
import json
import random
import sys
from time import perf_counter

import numpy as np

from experiments.delta_scale_recall import RESTORED, PEOPLE, school
from experiments.delta_scale_transfer import Reader
from experiments.shore_study import Check, ROOT, TEXT, DATA, digest, teach
from mqr.studies.delta_discover import Retrieval

PLAN = ROOT/'analysis/delta_discover_plan.md'
WORDS = DATA/'delta_discover_text.json'
OUT = DATA/'delta_discover.json'
ARMS = ('search','random','novel','given')


def encode() -> None:
    import torch
    from experiments.shore_text import Language
    torch.set_num_threads(2)
    names = ['dawn '+s for s in ('garden breeze ocean forest moon tree flower valley morning road '
                                 'pearl light gem river apple grape rice jar lake tower night coral sun wood').split()]
    z = Language('cpu').keys(names)
    WORDS.write_text(json.dumps(dict(plan=digest(PLAN),keys=dict(zip(names,z))),indent=1)+'\n')


def run(seed: int, source: dict | None = None, learner=Retrieval) -> tuple:
    if source is None:
        source = json.loads(RESTORED.read_text())['rows'][str(seed)]['extracted']
    _,targets = school(seed)
    pool = list(targets)
    rng = random.Random(seed+22008753)
    users = rng.sample(pool[:64],4)+rng.sample(pool[64:],4)
    pairs = rng.sample([(a,b) for a in users for b in users if (a in users[:4])!=(b in users[:4])],24)
    prompts = json.loads(WORDS.read_text())['keys']
    words = rng.sample(list(prompts),24)
    if set(source)&set(words):
        raise ValueError('Name collision')
    base = json.loads(TEXT.read_text())
    base['keys'].update(prompts)
    check = Check(seed+7000,base)
    fixed = {w:source[w] for w in rng.sample(list(source),12)}
    given = {w:source[w] for w in users if w in source}
    answer = [targets[b][targets[a]] for a,b in pairs]
    alternatives = [np.array(rng.sample(range(8),8)) for _ in words]
    results = {}
    for d,ys in [('reuse',answer),('fresh',alternatives)]:
        results[d] = {}
        variants = dict(search=learner(source),random=Reader('guard',fixed),
                        novel=Reader('novel',{}),given=Reader('guard',given))
        for arm,p in variants.items():
            records = []
            for j,(w,t) in enumerate(zip(words,ys,strict=True)):
                selected = {k for k,_ in p.archive()}
                r = teach(p,check,seed+7000,j,w,t)
                start = perf_counter()
                if arm=='search':
                    p.remember(w)
                delay = 1000*(perf_counter()-start)
                # Teacher-only scoring happens after the retrieval state has been committed.
                records.append(dict(paid=r['paid'],online=r['correct']/128,ms=r['ms'],extra_ms=delay,
                                    gate=int(w in p.admitted),end=float(check.panel(p,[w],[t]).mean()),
                                    hit=int(set(pairs[j])<=selected) if d=='reuse' else None,
                                    recall=len(set(users)&selected)/8 if d=='reuse' else None,
                                    chosen=sorted(selected),trace=r['trace'],score=r['games']))
            results[d][arm] = dict(paid=p.paid,size=sum(p.payload().values()),rows=records)
            if hasattr(p,'temporary'):
                results[d][arm]['temporary'] = p.temporary
    return seed,results


def main() -> None:
    with ProcessPoolExecutor(max_workers=4) as pool:
        people = dict(pool.map(run,PEOPLE))
    summary = {}
    for d in ('reuse','fresh'):
        summary[d] = {}
        for arm in ARMS:
            rows = [v[d][arm] for v in people.values()]
            groups = []
            fields = ['online','gate','paid','ms','extra_ms','end']+(['hit','recall'] if d=='reuse' else [])
            for sl in (slice(8),slice(8,16),slice(16,24),slice(None)):
                groups.append({f:np.mean([q[f] for t in rows for q in t['rows'][sl]]) for f in fields})
            summary[d][arm] = dict(groups=groups,total=np.mean([r['paid'] for r in rows]),
                                    size=np.mean([r['size'] for r in rows]))
    OUT.write_text(json.dumps(dict(plan=digest(PLAN),library=digest(RESTORED),text=digest(WORDS),
                                   summary=summary,rows=people),separators=(',',':'),allow_nan=False)+'\n')
    print(summary)


if __name__=='__main__':
    encode() if sys.argv[1:]==['encode'] else main()
