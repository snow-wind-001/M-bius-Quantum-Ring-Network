"""E14 exploratory local role control. Teacher answers only through paid interaction."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
import multiprocessing

import numpy as np

from analysis.buoy_summary import interval
from experiments.buoy_cycle import FAMILIES, EXAMS, schedule
from experiments.buoy_extend import CACHE, additional
from experiments.buoy_life import load, SEEDS, ROOT, DATA, digest, registered, bodies, packed
from experiments.buoy_online import prepare
from mqr.studies.buoy_query import tokenize
from mqr.studies.buoy_role import RoleReader, analyze, MODES

PLAN = ROOT/'analysis/buoy_role_plan.md'
FEATURES = {}


def setup(seed: int) -> tuple:
    order,records = schedule(seed)
    records = records[:-8]+additional(seed)+records[-8:]
    train,test,meta = prepare(seed,FEATURES,records=records,families=EXAMS,origin=789000000)
    titles = [set(tokenize(bodies(k)[0])) for k in registered(seed)]
    vocab = tuple(sorted(set.union(*titles)-set.intersection(*titles)))
    items = {}
    for row in train + [r for batch in test.values() for r in batch]:
        text = row[-1] if len(row)==8 else row[-2]
        items[text] = analyze(text,FEATURES[text],vocab,titles,row[0].indices)
    return order+'EF',train,test,items,meta


def evaluate(reader: RoleReader, batch: list, items: dict) -> tuple:
    hits,actions = [],[]
    for query,target,candidates,y,_,text,_ in batch:
        item = items[text]
        j = int(reader.scores(item)[item.row].argmax())
        hits.append(query.indices[j]==target)
        actions.append((candidates[j]==y).mean())
    return float(np.mean(hits)),float(np.mean(actions))


def trial(seed: int, mode: str, pack: tuple, reference: dict | None = None) -> tuple:
    order,train,test,items,_ = pack
    rng = np.random.default_rng([seed,19635])
    reader = RoleReader(mode)
    steps, costs, first = [],[],{}
    for t,(query,candidates,_,ep,follow,y,target,text) in enumerate(train):
        k = order[t//8]
        if t==96 and mode=='warm':
            clear = deepcopy(reader)
            clear.signs.clear()
            clear.prototypes.clear()
            clear.mode = 'cold'
        if t%8==0:
            opening = reader.paid
            marks = [evaluate(reader,test[k],items)[0]]
        item = items[text]
        perm = rng.permutation(32)
        j,row,phase = reader.offer(item,candidates,perm)
        action = candidates[j]
        game = ep.fork()
        game.play(action)
        b,_ = game.reply()
        second = follow[np.arange(32),b]
        game.finish(second)
        v = game.feedback(y,np.arange(32)==(-1 if row is None else row))
        if game.complete!=32 or game.paid!=int(row is not None):
            raise ArithmeticError('Broken interaction')
        effect = reader.settle(v[0]) if v else phase
        if t>=96 and mode=='warm':
            # Compare to a reset transfer model on identical E/F inputs, in a separate fork.
            a = clear.offer(item,candidates,perm)
            if reference is None:
                raise ValueError('Cold receipts required')
            ref = reference['steps'][t]
            if (ref['row']!=a[1] or ref['action']!=packed(candidates[a[0]]) or
                    ref['choice']!=query.indices[a[0]]):
                raise ArithmeticError('Clearing the prior does not reproduce the cold branch')
            if a[1] is not None:
                clear.settle(ref['correct'])
        steps.append(dict(row=row,phase=phase,event=effect,paid=reader.paid,action=packed(action),
                   choice=int(query.indices[j]),target=target,correct=v[0] if v else None,
                   hits=int((action==y).sum()),second=packed(second)))
        marks.append(evaluate(reader,test[k],items)[0])
        if t%8==7:
            paid = reader.paid-opening
            curve = [0]+[x['paid']-opening for x in steps[-8:]]
            fee = next((n for n,acc in zip(curve,marks) if acc>=.8),9)
            costs.append(dict(k=k,paid=paid,fee=fee,route=marks,curve=curve))
            if k not in first:
                first[k] = costs[-1]
        if t in (95,111):
            cur = {f:evaluate(reader,test[f],items) for f in EXAMS}
            if t==95:
                prior = cur
    if mode=='warm':
        for k in 'EF':
            if evaluate(clear,test[k],items)!=reference['final'][k]:
                raise ValueError('Reset transfer error')
    if any(prior[f]!=cur[f] for f in FAMILIES):
        raise ArithmeticError('Old address changed')
    result = {}
    for name,classes,seq in [('main',FAMILIES,steps[:96]),('future','EF',steps[96:])]:
        z = [first[k] for k in classes]
        result.update({name+'_'+k:v for k,v in dict(
                paid=sum(x['row'] is not None for x in seq),
                first_paid=float(np.mean([r['paid'] for r in z])),
                n80=float(np.mean([r['fee'] for r in z])),miss=sum(r['fee']>8 for r in z),
                online=sum(x['hits'] for x in seq)/(32*len(seq)),
                route=float(np.mean([cur[f][0] for f in classes])),
                action=float(np.mean([cur[f][1] for f in classes])),
                published=sum(r['event']=='publish' for r in seq),
                monitors=sum(r['phase']=='monitor' for r in seq),
                fallback=sum(r['phase']=='unavailable' for r in seq),
                qualified=int(all(cur[f][0]>=.8 for f in classes))).items()})
    result.update(zero=float(np.mean([prior[k][0] for k in 'EF'])))
    return dict(stats=result,steps=steps,prior=prior,final=cur,costs=costs),reader


def study(seed: int) -> None:
    pack = setup(seed)
    runs = {}
    for k in MODES:
        runs[k] = trial(seed,k,pack,runs.get('cold'))[0]
    record = dict(**pack[-1],plan=digest(PLAN.read_bytes()),runs=runs,order=pack[0])
    path = DATA/f'buoy_role_{seed}.json'
    path.write_text(json.dumps(record,separators=(',',':'),allow_nan=False))
    print(seed,flush=True)


def summarize() -> None:
    scores,meta = [],[]
    for seed in SEEDS:
        raw = (DATA/f'buoy_role_{seed}.json').read_bytes()
        d = json.loads(raw)
        if d['seed']!=seed or d['plan']!=digest(PLAN.read_bytes()):
            raise ValueError('Foreign study')
        meta.append(dict(seed=seed,log=digest(raw),source=d['source']))
        scores.append({k:r['stats'] for k,r in d['runs'].items()})
    totals,compares = {},{}
    for k in MODES:
        totals[k] = {f:float(np.mean([r[k][f] for r in scores])) for f in scores[0][k]}
        compares[k] = {f:interval([r['warm'][f]-r[k][f] for r in scores]) for f in scores[0][k]}
        print(k,*(round(totals[k][f],4) for f in ['main_paid','main_route','main_qualified','zero',
                     'future_paid','future_n80','future_route','future_action','future_qualified','future_online']))
    out = dict(plan=digest(PLAN.read_bytes()),totals=totals,comparisons=compares,records=scores,archives=meta)
    (ROOT/'analysis/results/buoy_role.json').write_text(json.dumps(out,separators=(',',':'),allow_nan=False))


def load_all() -> dict:
    features = load()
    if digest(CACHE.read_bytes())!=json.loads((ROOT/'analysis/results/buoy_extra.json').read_text())['sha256']:
        raise ValueError('Invalid E/F input')
    with np.load(CACHE,allow_pickle=False) as z:
        for text,x in zip(z['texts'].tolist(),np.split(z['states'],np.cumsum(z['lengths'])[:-1]),strict=True):
            features.setdefault(text,x)
    return features


def main() -> None:
    global FEATURES
    FEATURES = load_all()
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('fork')) as pool:
        list(pool.map(study,SEEDS))
    summarize()


if __name__=='__main__':
    main()

