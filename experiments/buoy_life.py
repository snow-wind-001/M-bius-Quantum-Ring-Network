"""E14 matched interventions on readout expansion and a two-step Qwen3 feedback path."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from time import perf_counter

import numpy as np

from experiments.buoy_cycle import schedule, EXAMS, FAMILIES
from experiments.buoy_online import prepare, cached, DATA, SEEDS, ROOT, digest, packed
from experiments.buoy_text import registered, bodies
from mqr.studies.buoy_life import Pool, PATHS, POLICIES, address, paths, select
from mqr.studies.buoy_query import tokenize

PLAN = ROOT/'analysis/buoy_cycle_plan.md'
FEATURES = {}


def load() -> dict:
    first = cached()
    result = {bodies(k)[0]:first[bodies(k)[0]].copy() for seed in SEEDS for k in registered(seed)}
    del first
    meta = json.loads((ROOT/'analysis/results/buoy_pulse.json').read_text())
    path = DATA/'buoy_pulse.npz'
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):
            h.update(block)
    if h.hexdigest()!=meta['cache']:
        raise ValueError('Invalid feedback cache')
    with np.load(path,allow_pickle=False) as z:
        result.update(zip(z['texts'].tolist(),np.split(z['states'],np.cumsum(z['lengths'])[:-1]),strict=True))
    return result


def setup(seed: int) -> tuple:
    order,records = schedule(seed)
    train,exam,meta = prepare(seed,FEATURES,records=records,families=EXAMS,origin=754000000)
    titles = [set(tokenize(bodies(k)[0])) for k in registered(seed)]
    vocab = tuple(sorted(set.union(*titles)-set.intersection(*titles)))
    ps,keys = {},{}
    for row in train+[r for batch in exam.values() for r in batch]:
        q,text = row[0],row[-1] if len(row)==8 else row[-2]
        if text in ps:
            raise ValueError('Shared exam question')
        ps[text] = paths(q,text,FEATURES[text],titles)
        keys[text] = address(text,vocab)
    return train,exam,meta,ps,keys,order


def uniform(actions: np.ndarray, rng) -> int:
    balance = abs(actions.sum(0))
    indices = rng.permutation(32)
    return int(indices[balance[indices].argmin()])


def run(seed: int, pack: tuple, policy: str, path: str) -> tuple:
    train,exam,meta,ps,keys,order = pack
    pool = Pool(policy)
    log,stages = [],[]
    rng = np.random.default_rng([seed,19353])
    begin = perf_counter()
    for i,(query,actions,_,ep,follow,y,target,text) in enumerate(train):
        q = select(query,ps[text],path)
        key = keys[text]
        ticket = uniform(actions,rng)
        pred,a,row = pool.offer(key,q,actions,ticket)
        game = ep.fork()
        game.play(a)
        b,_ = game.reply()
        second = follow[np.arange(32),b]
        game.finish(second)
        paid = row is not None
        verdicts = game.feedback(y,(np.arange(32)==ticket) & paid)
        if game.complete!=32 or game.paid!=int(paid):
            raise ArithmeticError('Not settled')
        mode,step = pool.settle(verdicts[0]) if paid else ('wake',0.)
        log.append(dict(pred=int(q.indices[pred]),target=target,paid=paid,ticket=ticket,step=step,
                  correct=verdicts[0] if paid else None,event=mode,actions=packed(a),second=packed(second),
                  committed=int((a==y).sum()),last=pool.last,links=len(pool.links),size=len(pool.vectors)-1))
        if i%8==7:
            stages.append((pool.last,pool.links.copy()))
    seconds = perf_counter()-begin
    if pool.paid!=sum(r['paid'] for r in log):
        raise ArithmeticError('Bill changed')
    def evaluate(variant: str) -> dict:
        out = {}
        for family in EXAMS:
            hits,acts,choices = [],[],[]
            for q,target,scores,y,_,text,oracle in exam[family]:
                f = select(q,ps[text],variant)
                j = int((f.features @ pool.weights(keys[text])).argmax())
                hits.append(int(f.indices[j])==target)
                choices.append(j)
                acts.append(float((scores[j]==y).mean()))
            out[family] = dict(route=float(np.mean(hits)),action=float(np.mean(acts)),
                               four=float(np.array(hits).reshape(-1,4).all(1).mean()),p=choices)
        return out
    test = evaluate(path)
    cut = evaluate('direct') if path=='write' else None
    # Frozen registered routes resolve to unchanged vector indices at every subsequent step.
    if any(any(pool.links[k]!=v for k,v in links.items()) for _,links in stages):
        raise ArithmeticError('Unprotected activation')
    stats = dict(paid=pool.paid,online=sum(x['committed'] for x in log)/3072,
               address=len(pool.links),expand=len(pool.vectors)-1,seconds=seconds,
               wake=sum(x['event']=='wake' for x in log),reuse=sum(x['event']=='reuse' for x in log),
               reject=sum(x['event']=='reject' for x in log),freeze=sum(x['event']=='freeze' for x in log),
               steps=sum(x['step']>1.e-9 for x in log),length=sum(x['step'] for x in log),
               active=pool.products,peak=pool.peak,resident=pool.resident())
    for label,blocks in [('first',[0,1,2,3,8,9]),('return',[4,5,6,7,10,11])]:
        subset = [x for i,x in enumerate(log) if i//8 in blocks]
        stats[label] = sum(x['committed'] for x in subset)/1536
        stats[label+'_paid'] = sum(x['paid'] for x in subset)
    for label,items in [('',test),('cut_',cut)]:
        if not items:
            continue
        stats[label+'pass'] = int(all(items[k]['route']>=.80 for k in FAMILIES))
        for m in ('route','action','four'):
            stats[label+m] = float(np.mean([items[k][m] for k in FAMILIES]))
        stats[label+'novel'] = float(np.mean([items[k]['route'] for k in 'EF']))
    return dict(log=log,stats=stats,test=test,cut=cut),pool


def study(seed: int) -> None:
    start = perf_counter()
    pack = setup(seed)
    out = dict(**pack[2],order=pack[-1],plan=digest(PLAN.read_bytes()),runs={})
    trials = [(p,'write') for p in POLICIES]+[('grow',m) for m in PATHS if m!='write']
    for p,m in trials:
        result,_ = run(seed,pack,p,m)
        out['runs'][p+'_'+m] = result
    rows = [r['log'] for r in out['runs'].values()]
    for t in range(96):
        if len(set(row[t]['ticket'] for row in rows))>1:
            raise ValueError('Different potential purchases')
    (DATA/f'buoy_life_{seed}.json').write_text(json.dumps(out,separators=(',',':'),allow_nan=False))
    print(seed,round(perf_counter()-start,2),flush=True)


def main() -> None:
    global FEATURES
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,choices=range(1,6),default=4)
    args = parser.parse_args()
    FEATURES = load()
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('fork')) as pool:
        list(pool.map(study,SEEDS))


if __name__=='__main__':
    main()

