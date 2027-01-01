"""New counterbalanced courses for the four-bucket teaching intervention."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from time import perf_counter

import numpy as np

from analysis.harbor_summary import matched, reduce, summarize, validate
from experiments import harbor_online as m
from mqr.studies.harbor_cover import Coverage

PLAN = m.ROOT/'analysis/harbor_cover_plan.md'
MODES = ('base','reset','wait','cover')


def course(seed: int) -> tuple:
    rng = np.random.default_rng([seed,17201])
    names = m.curriculum(seed-6000)[0]
    ids = rng.permutation([i for i,key in enumerate(m.TRIPLES) if len({names[k]//2 for k in key})==3])
    lens = rng.permutation([5,6,7,8,8,9,10,11])
    rule_first = int(rng.integers(2))
    location = np.arange(5)
    rules, switches = [], dict(law=[],place=[])
    exact = False
    for j,n in enumerate(lens):
        if j:
            if j%2==rule_first:
                exact = not exact
                switches['law'].append(len(rules))
            else:
                u,v = rng.choice(5,2,replace=False)
                location[u],location[v] = location[v],location[u]
                switches['place'].append(len(rules))
        for _ in range(n):
            key = m.TRIPLES[ids[len(rules)]]
            xyz = [int(2*location[names[k]//2]+names[k]%2) for k in key]
            rules.append((*xyz,exact,int(rng.choice([-1,1]))))
    return ids[:64].tolist(),rules,switches


def study(seed: int) -> dict:
    event, forms = m.inputs()
    p, root = m.ancestor(seed-2000,event)
    ids, rules, switches = course(seed)
    training, proc, exam, old, proof, layouts = m.material(seed,p,forms,event,rules)
    prompts, vocab = m.harbor_prompt.bank()
    base = p.parent.parent.source.book.base
    cols = [base.atoms.index(base.retrieve(forms[0][j])[0]) for j in (0,2)]
    programs = []
    for a,b,c,exact,pol in rules:
        triple = sorted(4*(v//2)+cols[v%2] for v in (a,b,c))
        col, = np.flatnonzero((m.TRI==triple).all(1))
        programs.append(int((7*col+(4 if exact else 5))*(-pol if exact else pol)))
    ctx = training,proc,exam,ids,programs,prompts,vocab
    bank = m.legacy(p)
    reference = m.old_scores(p,old,bank)
    data = dict(seed=seed,parent=root,layouts=layouts,ids=ids,rules=rules,programs=programs,
                switches=switches,arms={})
    for mode in MODES:
        s = Coverage(p,mode)
        begin = perf_counter()
        rows = []
        for t in range(64):
            row = m.run(s,t,ctx)
            validate(row)
            rows.append(row)
            if t%8==7:
                m.verify(s)
        if s.paid!=sum(r['paid'] for r in rows) or not np.array_equal(m.old_scores(s.previous(),old,bank),reference):
            raise ArithmeticError('Charges or old scores')
        data['arms'][mode] = dict(rows=rows,seconds=perf_counter()-begin,
                          extra=s.blocked,changes=s.interventions,paid=s.paid)
    path = m.DATA/f'harbor_cover_{seed}.json'
    payload = json.dumps(data,allow_nan=False,separators=(',',':')).encode()
    path.write_bytes(payload)
    for arm in data['arms'].values():
        for row in arm['rows']:
            del row['trace']
    print(seed,flush=True)
    return dict(data,log=m.digest(payload))


if __name__ == '__main__':
    with ProcessPoolExecutor(max_workers=6) as pool:
        users = list(pool.map(study,range(17301,17333)))
    output = dict(plan=m.digest(PLAN.read_bytes()),students=users,groups={},diffs={})
    for group in ('total','law','place'):
        g = {k:[[d['arms'][k]['rows'][j] for j in (range(64) if group=='total' else d['switches'][group])]
                for d in users] for k in MODES}
        output['groups'][group] = {k:summarize(rows) for k,rows in g.items()}
        output['diffs'][group] = {k:matched(list(map(reduce,g['cover'])),list(map(reduce,g[k]))) for k in MODES[:-1]}
    (m.ROOT/'analysis/results/harbor_cover.json').write_text(json.dumps(output,allow_nan=False,separators=(',',':')))
