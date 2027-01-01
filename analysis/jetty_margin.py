"""Post-hoc E15 local counterfactuals and order sensitivity. Uses only E14 logs and features."""
from __future__ import annotations

from copy import copy
from hashlib import sha256
import json

import numpy as np

from analysis.jetty_guard import OUT, SOURCE, ROOT, FEES, TASKS, base, check, interval, paid
from experiments.buoy_text import design, registered
from mqr.studies.harbor_prompt import bodies
from mqr.studies.jetty_guard import SkillGuard
from mqr.studies.tide_exclude import probability

DEST = ROOT/'analysis/results/jetty_margin.json'


def branch(source: SkillGuard, verdict: bool, metric: str) -> np.ndarray:
    """Apply one alternate update from the same committed state. No shared list mutation."""
    alt = copy(source)
    alt.metric = metric
    alt.anchors = source.anchors.copy()
    alt.values = source.values.copy()
    alt.memory = source.memory.copy() if metric!='none' else []
    alt.settle(verdict)
    return alt.w-source.w


def direction_effect(reader: SkillGuard, verdict: bool, future: list) -> list:
    """Matched norm over two feasible one-step alternatives. No updates on the future."""
    d = branch(reader,verdict,'conflict')
    p = branch(reader,verdict,'none')
    if not future:
        raise ValueError('Require subsequent examples')
    n, m = np.linalg.norm(d),np.linalg.norm(p)
    length = min(n,m)
    delta = np.stack([d*(length/max(n,1.e-15)),p*(length/max(m,1.e-15))])
    w = reader.w+delta
    ll, acc = [], []
    for q,r in future:
        matches = np.array([paid(r,int(i)) for i in q.indices])
        scores = w @ q.features.T
        mass = np.array([probability(z) @ matches for z in scores])
        likelihood = np.log((1.+18.*mass)/20.)
        ll.append(float(likelihood[0]-likelihood[1]))
        hit = matches[scores.argmax(axis=1)].astype(int)
        acc.append(int(hit[0]-hit[1]))
    return [float(np.mean(ll)),float(np.mean(acc)),float(length),
            float(np.linalg.norm(delta[0]-delta[1])>1.e-9)]


def evaluate(corpus: dict, exam: dict, order: str, method: str, policy: str, local: bool) -> dict:
    model = SkillGuard('none' if method=='plain' else 'conflict',policy)
    track, snapshots, picks = [], [], []
    for t in order:
        if method=='reset':
            model.memory.clear()
        rows = corpus[t]
        for j,(q,r) in enumerate(rows):
            if j in FEES:
                snapshots.append(model.w.copy())
            actions = np.tile(np.array(r['seen'])[:,None],(1,32))
            pick,_,_ = model.offer(q,actions,r['row'])
            picks.append(pick)
            correct = paid(r,pick)
            if local and t!=order[0] and j<23:
                track.append(direction_effect(model,correct,rows[j+1:j+5]))
            model.settle(correct)
        snapshots.append(model.w.copy())
    w = np.stack(snapshots)
    fees, passed, final = [],[],[]
    for j,t in enumerate(order):
        f, gold = exam[t]
        acc = ((w @ f.T).reshape(len(w),32,4).argmax(axis=2)==gold).mean(1)
        scores = acc[j*len(FEES):(j+1)*len(FEES)]
        fees.append(next((k for k,x in zip(FEES,scores) if x>=.8),25))
        passed.append(int(scores[-1]>=.8))
        final.append(float(acc[-1]))
    out = dict(fee=float(np.mean(fees[1:])),passed=float(np.mean(passed[1:])),fees=fees,
               joint=int(min(final)>=.8),final=final,choices=picks)
    if local:
        out['local'] = np.mean(track,axis=0).tolist()
    return out


def study(seed: int, cache: dict, meta: dict, reference: dict) -> dict:
    raw = (base.DATA/f'buoy_{seed}.json').read_bytes()
    check(meta['log']==sha256(raw).hexdigest() and seed==meta['seed']==reference['seed'],'Changed evidence')
    old = json.loads(raw)
    names = registered(seed)
    titles = [bodies(k)[0] for k in names]
    library = base.Library(titles,[cache[t] for t in titles])
    exam, corpus = {}, {}
    questions = design(seed,names)[1]
    for t in TASKS:
        test, gold = [], []
        for pair,_,items in questions:
            for family,_,text,answer in items:
                if family==t:
                    q = library.match(text,cache[text])
                    test.extend(q.features)
                    gold.append(q.indices.tolist().index(names.index(pair[answer])))
        exam[t] = (np.stack(test),np.array(gold))
        corpus[t] = []
        for r in old['stages'][t]['full']['records']:
            q = library.match(r['text'],cache[r['text']])
            check(q.indices.tolist()==r['candidates'],'Inconsistent candidate rows')
            corpus[t].append((q,{k:r[k] for k in ('seen','candidates','choice','correct','row')}))
    result = dict(seed=seed)
    for policy,order in [('margin',TASKS),('equal',TASKS),('equal',TASKS[::-1]),('equal','ANBU')]:
        tag = policy+'_'+order
        group = {}
        for method in ('main','plain','reset'):
            if policy=='margin' and method!='main':
                continue
            info = evaluate(corpus,exam,order,method,policy,order==TASKS and method=='main')
            picks = info.pop('choices')
            if order==TASKS and method!='reset':
                origin = reference[('main' if policy=='margin' else 'equal') if method=='main' else 'plain_equal']
                check(picks==origin['picks'] and info['fee']==origin['fee'] and info['joint']==origin['joint'],
                      'Reference differed')
            group[method] = info
        result[tag] = group
    return result


def main() -> None:
    cache = base.cached()
    raw = OUT.read_bytes()
    meta, original = json.loads(SOURCE.read_bytes()), json.loads(raw)
    people = []
    for seed, record, comparison in zip(base.SEEDS,meta['students'],original['students'],strict=True):
        people.append(study(seed,cache,record,comparison))
        print('checked',seed,flush=True)
    result = {}
    for tag in people[0].keys()-{'seed'}:
        keys = ('fee','passed','joint')
        group = {m:{k:float(np.mean([p[tag][m][k] for p in people])) for k in keys}
                 for m in people[0][tag]}
        for m in ('plain','reset'):
            if m in group:
                group['main-'+m] = {k:interval([p[tag]['main'][k]-p[tag][m][k] for p in people])
                                     for k in keys}
        if 'local' in people[0][tag]['main']:
            group['one_step'] = {k:interval([p[tag]['main']['local'][j] for p in people])
                                 for j,k in enumerate(('log_likelihood','paid_hit','common_step','different'))}
        result[tag] = group
    DEST.write_text(json.dumps(dict(source=sha256(raw).hexdigest(),groups=result,students=people),
                                allow_nan=False,sort_keys=True,separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
