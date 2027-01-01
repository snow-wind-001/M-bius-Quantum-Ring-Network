"""E40 semantic experiment. Learn only from E39 paid replies, then score snapshots."""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.inlet40_words_data import (
    ROOT, NAMES, ROUTES, CACHE, REPORT, RESULTS, corpus, panel, digest,
)
from experiments.inlet40_words_encode import LOCK, load, check
from mqr.studies.inlet40_words import Reader, ablate, lexical, turns, views

MODES = ('online','reset','direct','unprotected','no_scope','no_qwen','no_lex')
DRAWS = 10000
SEED = 400035


def teaching() -> list:
    """Strip the unpurchased fields. Feedback masks are inherited from E39."""
    rows,_ = corpus()
    history = json.loads((RESULTS/'sound39_text.json').read_bytes())
    asked = history['teaching']['online']['receipts']
    if np.asarray(asked).shape!=(6,9,2) or np.sum(asked,(0,1)).tolist()!=[14,21]:
        raise ValueError('Unexpected paid labels')
    return [[(w,[answer[a] if buy[a] else None for a in range(2)])
             for (w,answer),buy in zip(group,mask,strict=True)]
            for group,mask in zip(rows,asked,strict=True)]


def design(text: str, scores: dict, mode: str) -> tuple:
    x,_,size = views(text,scores,mode=='direct',mode!='no_scope')
    return ablate(x,mode),size


def fit(rows: list, scores: dict, mode: str) -> tuple:
    """Produce [lesson][paid prefix,13] snapshots before viewing any challenge sentence."""
    if mode not in MODES:
        raise ValueError('Invalid mode')
    active = Reader('unprotected' if mode=='unprotected' else 'online')
    peak,records,curves,runtimes = 0,[],[],[]
    for lesson,group in enumerate(rows):
        if mode=='reset':
            active = Reader()
        snapshots = [active.w.copy()]
        for k,(text,y) in enumerate(group):
            start = perf_counter()
            x,mem = design(text,scores,mode)
            pred = np.argmax(x@active.w,axis=-1).tolist()
            for a in range(2):
                if y[a] is None:
                    continue
                _,bought = active.decide(x[a],True)
                if not bought:
                    raise ValueError('Historical receipt missing')
                peak = max(peak,mem+active.payload)
                step = active.pay(y[a])
                peak = max(peak,mem+active.payload)
                snapshots.append(active.w.copy())
                records.append(dict(lesson=lesson,row=k,axis=a,predicted=pred[a],answer=y[a],
                                    anchors=len(active.anchors),**step))
            runtimes.append((perf_counter()-start)*1.e6)
        active.seal()
        curves.append(np.stack(snapshots))
    stats = dict(peak_arrays=peak,anchors=len(active.anchors),paid=len(records),
                 moved=sum(item['step']>1.e-10 for item in records),
                 clipped=sum(item['scale']<1.-1.e-10 for item in records),
                 min_slack=min(item['slack'] for item in records),
                 mean_step=float(np.mean([item['step'] for item in records])),
                 pre_correct=sum(item['predicted']==item['answer'] for item in records),
                 by_round=[len(v)-1 for v in curves],receipts=records,
                 weights=[v[-1].tolist() for v in curves])
    return curves,stats,np.percentile(runtimes,[50,95]).tolist()


def threshold(values: list[int],count: int) -> tuple[int,int]:
    if not values or min(values)<0 or max(values)>count:
        raise ValueError('Invalid score')
    where = [i for i,v in enumerate(values) if 5*v>=4*count]
    stable = max((i+1 for i,v in enumerate(values) if 5*v<4*count),default=0)
    return (min(where) if where else len(values)),stable


def snapshot_report(x: np.ndarray, curves: list, target: np.ndarray) -> tuple:
    """Scores for 12 wording families after each historical payment, without training."""
    routes,stages,held = [],[],[]
    for j,weights in enumerate(curves):
        predictions = (x@weights.T).argmax(-2)
        ok = (predictions==target[...,None]).all(2)
        counts = ok[:,2*j:2*j+2].sum((0,1)).tolist()
        first,stable = threshold(counts,18)
        stages.append(dict(counts=counts,first=first,stable=stable,held=stable<len(counts),
                           initial=counts[0],end=counts[-1],paid=len(counts)-1))
        # Each saved stage is rescored separately at every subsequent payment.
        held.append(ok.reshape(9,6,2,len(weights)).sum((0,2)).T)
        routes.append(predictions[...,-1])
    old_drop = [int(max(0,held[i][-1,i]-min(a[:,i].min() for a in held[i+1:]))) for i in range(5)]
    return routes[-1],dict(stages=stages,old_drop=old_drop,old_mean=float(np.mean(old_drop))/18.,
                          final_matrix=[a[-1].tolist() for a in held],
                          stage_correct=sum(s['end'] for s in stages),
                          reached=sum(s['first']<=s['paid'] for s in stages),
                          held=sum(s['held'] for s in stages))


def interval(delta: np.ndarray, indices: np.ndarray, denom: int) -> list:
    values = 100.*delta/denom
    return [float(values.mean()),*np.quantile(values[indices].mean(1),[.025,.975]).tolist()]


def evaluate(routes: dict,target: np.ndarray,stats: dict) -> dict:
    rng = np.random.default_rng(SEED)
    words = rng.integers(len(NAMES),size=(DRAWS,len(NAMES)))
    rounds = rng.integers(6,size=(DRAWS,6))
    scores = {}
    correct = {k:(v==target).all(-1) for k,v in routes.items()}
    main = correct['online']
    for name,hit in correct.items():
        diff = main.sum(0)-hit.sum(0)
        scores[name] = dict(joint=int(hit.sum()),by_form=hit.sum(0).tolist(),
                            axes=(routes[name]==target).sum((0,1)).tolist(),
                            repaired=int((main&~hit).sum()),harmed=int((~main&hit).sum()),
                            online_minus_pp=interval(diff,words,9))
    a,b = [stats[name]['stages'] for name in ('online','reset')]
    pairs = list(zip(a,b,strict=True))
    transfer = [(1.-x['stable']/y['stable'] if x['held'] and y['held'] and y['stable'] else None)
                for x,y in pairs]
    delta = np.asarray([x['end']-y['end'] for x,y in pairs])
    benefit = interval(delta,rounds,18)
    return dict(routes=scores,staged_minus_reset_pp=benefit,transfer=transfer,
                pass_stage=bool(benefit[1]>0),
                pass_old=stats['online']['old_mean']<=.05,
                pass_semantic=all(scores[k]['online_minus_pp'][1]>0 for k in
                                  ('qwen','lexical','selected_qwen','selected_lexical')))


def experiment() -> tuple:
    inputs = {**check(),**{str(p.relative_to(ROOT)):digest(p)
                         for p in (CACHE,Path(__file__).resolve(),ROOT/'experiments/inlet40_words_encode.py')}}
    scores = load()
    rows = teaching()
    used = {s for g in rows for w,_ in g for s in [w,*turns(w)]}
    # No unseen text scores are exposed during online training.
    stored = {w:scores[w] for w in used}
    learned = {mode:fit(rows,stored,mode) for mode in MODES}
    challenge = panel()
    words = [w for g in challenge for w in g]
    new = {s for w in words for s in [w,*turns(w)]}
    if new&used:
        raise ValueError('Training and evaluation views overlap')
    target = np.asarray(list(product(range(3),repeat=2)))[:,None,:]
    timing,routes,stats = {},{},{}
    for name,(curves,logs,dt) in learned.items():
        x = np.stack([design(w,scores,name)[0] for w in words]).reshape(9,len(NAMES),2,3,13)
        routes[name],stage = snapshot_report(x,curves,target)
        stats[name] = dict(**stage,**logs)
        timing[name] = dt
        if name=='online':
            chosen = [views(w,scores)[1] for w in words]
            selected = [[turns(w)[k] for k in ids] for w,ids in zip(words,chosen,strict=True)]
            routes['qwen'] = x[...,0].argmax(-1)
            routes['selected_qwen'] = x[...,1].argmax(-1)
            routes['lexical'] = np.array([[lexical(w,a) for a in range(2)] for w in words]).reshape(9,-1,2)
            routes['selected_lexical'] = np.array([[lexical(z[a],a) for a in range(2)]
                                                   for z in selected]).reshape(9,-1,2)
            routes['last_qwen'] = x[...,6].argmax(-1)
    if stats['online']!=stats['direct'] or not np.array_equal(routes['direct'],routes['online']):
        raise ValueError('Storage mismatch')
    report = evaluate(routes,target,stats)
    export = dict(schema=1,plan=LOCK,types=NAMES,phrases=challenge,
                  weight=stats['online']['weights'][-1],
                  routes={k:v.tolist() for k,v in routes.items()})
    return json.loads(json.dumps(export)),dict(inputs=inputs,stats=stats,summary=report,
                train_views=len(used),exam_views=len(new),seed=SEED,draws=DRAWS,timing_us=timing)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--verify',action='store_true')
    args = p.parse_args()
    if not args.verify and (ROUTES.exists() or REPORT.exists()):
        raise FileExistsError('Use --verify')
    export,report = experiment()
    if args.verify:
        previous = json.loads(REPORT.read_bytes())
        previous.pop('timing_us')
        report.pop('timing_us')
        if json.loads(ROUTES.read_bytes())!=export or previous!=report:
            raise ValueError('Reports differ')
        print('Verified')
    else:
        for path,d in ((ROUTES,export),(REPORT,report)):
            with path.open('x') as f:
                json.dump(d,f,indent=1,allow_nan=False,ensure_ascii=False)
    print({k:v['joint'] for k,v in report['summary']['routes'].items()})
