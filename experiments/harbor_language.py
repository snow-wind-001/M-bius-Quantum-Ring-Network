"""E13. Matched action-feedback transfer with fresh, continued and projected readouts."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import time

import numpy as np

from experiments.bridge_minicpm import sha256
from experiments.harbor_language_encode import CACHE, PLAN, SEEDS
from experiments.stride_arena import draw
from experiments.tide_online import DATA, ROOT, inputs, label, previous
from mqr.studies.harbor_language import FAMILIES, Guard, design, locate, syntax
from mqr.studies.relay_language import lexemes
from mqr.studies.stride_state import Encoder
from mqr.studies.tide_filter import products, value
from mqr.studies.tide_language import TRIPLES

CHECKS = (0,2,4,8,16,32)
METRICS = ('route','action','all_eight','bind_pair')
RESULT = ROOT/'analysis/results/harbor_language.json'


def cached() -> tuple:
    with np.load(CACHE,allow_pickle=False) as z:
        text, x, logits, top, ids, origin = (z[k] for k in ('texts','vectors','logits','top','ids','origin'))
    if origin.tolist()[:3] != [sha256(p) for p in [ROOT/'experiments/harbor_language_encode.py',
                                                   ROOT/'mqr/studies/harbor_language.py',PLAN]]:
        raise ValueError('Question source or plan changed')
    if len(set(text)) != len(x) or x.shape != (len(text),2,3072) or not np.isfinite(x).all():
        raise ValueError('Invalid language cache')
    lookup = {}
    for i,t in enumerate(text):
        choice = int(logits[i].argmax())
        free = choice if top[i] == ids[choice] else -1
        _,commands,first = locate(t)
        lookup[t] = (x[i].astype(float),dict(fixed=0, rarity=first, verb=syntax(commands,False),
                    grammar=syntax(commands,True), native=choice, full=free))
    return lookup, origin.tolist()


def prepare(seed: int, lookup: dict, event: np.ndarray, forms: list) -> tuple:
    source = DATA/f'tide_{seed}.json'
    log = json.loads(source.read_text())
    student,h = previous(seed,event)
    if h != log['parent'] or seed != log['seed']:
        raise ValueError('E12 origin mismatch')
    encoder = Encoder(student.parent,event)
    bank = {TRIPLES[r['question']]:(r['code'],log['rules'][r['t']])
            for r in log['streams']['active']['rows'] if r['registered']}
    cases = design(seed,list(bank))
    training = {f:[] for f in 'ABN'}
    panels = {f:[] for f in FAMILIES}
    layouts,groups = set(),[]
    for k,(keys,rows,questions) in enumerate(cases):
        ep = draw(480000000+100*(seed-SEEDS[0])+k, 2*(k%13))
        layouts.add(tuple(sorted(ep.moves[0,:20])))
        groups.append(keys)
        frame = encoder.encode(ep.moves)
        x = products(frame.bits)
        actions = np.stack([value(x,bank[key][0]) for key in keys])
        if k < 48:
            fam,cell,text,target = questions[0]
            axis = k%2
            follow = np.stack([np.sign(encoder.old.book.score(frame.base, forms[0][2*axis+j]))
                               for j in (0,1)],axis=1)
            training[fam].append((ep,rows,actions,follow,lookup[text][0],bank[keys[target]][1],cell,target))
        else:
            for f in FAMILIES:
                words = [tuple(sorted(lexemes(q[2]))) for q in questions if q[0] == f]
                if len(words) != 8 or len(set(words)) != 1:
                    raise ValueError('Unmatched intervention')
            for fam,cell,text,target in questions:
                y = label(ep.truth,bank[keys[target]][1])
                features, controls = lookup[text]
                if controls['grammar'] != target:
                    raise ValueError('Explicit grammar mismatch')
                panels[fam].append((features,target,(actions==y).mean(1),controls))
    if len(layouts) != 56 or len({frozenset(sum(pair,())) for pair in groups}) != 56:
        raise ValueError('Repeated layout or question group')
    evaluation = {}
    for fam, records in panels.items():
        feats,truth,values,base = zip(*records)
        evaluation[fam] = (np.stack(feats),np.array(truth),np.stack(values),
                           {m:np.array([b[m] for b in base]) for m in base[0]})
    return training,evaluation,dict(seed=seed,source=sha256(source),parent=h,groups=groups,
                                    old_paid=log['streams']['active']['paid'])


def grade(pred: np.ndarray, key: np.ndarray, values: np.ndarray) -> list:
    """Count abstentions as misses and zero action credit in the free-vocabulary control."""
    hits = (pred == key).reshape(-1,2,4)
    accuracy = np.where(pred < 0,0.,values[np.arange(len(key)),pred])
    return [hits.mean(),accuracy.mean(),hits.all((1,2)).mean(),hits.all(1).mean()]


def teach(router: Guard, training: list, collect: bool = False) -> tuple:
    log, snapshots = [],[router.w.copy()]
    for ep,rows,actions,follow,features,rule,cell,target in training:
        option = router.choose(features)
        a = router.offer(features,actions,rows)
        game = ep.fork()
        game.play(a)
        branch,_ = game.reply()
        game.finish(follow[np.arange(32),branch])
        y = label(ep.truth,rule)
        verdict = game.feedback(y,np.isin(np.arange(32),rows))
        effect = router.settle(verdict,collect)
        if game.complete != 32 or game.paid != 2 or verdict != (a[rows] == y[rows]).tolist():
            raise RuntimeError('Transaction failed')
        log.append(dict(cell=cell,choice=option,target=target,rows=rows.tolist(),
                        action=np.packbits(a>0).tobytes().hex(), correct=int((a == y).sum()),
                        counterfactuals=actions[:,rows].tolist(),verdict=verdict,**effect))
        snapshots.append(router.w.copy())
    if router.paid != 32:
        raise RuntimeError('Unexpected number of purchases')
    return log,np.stack(snapshots)


def score(log: list, weights: np.ndarray, panels: dict, anchors: list) -> dict:
    metrics, n80, options = {}, {}, {}
    for family,(feats,key,values,_) in panels.items():
        pred = (feats @ weights[np.array(CHECKS)//2].T).argmax(1).T
        metrics[family] = [grade(p,key,values) for p in pred]
        options[family] = [np.packbits(p).tobytes().hex() for p in pred]
        n80[family] = next((fee for fee,m in zip(CHECKS,metrics[family]) if m[0]>=.80),None)
    drift = float(np.max(np.abs((weights-weights[0]) @ np.stack(anchors).T))) if anchors else None
    steps = np.array([r['step'] for r in log])
    return dict(log=log,metrics=metrics,options=options,n80=n80,max_drift=drift,
                changed=int((steps>1.e-12).sum()),length=steps.sum(),norm=float(np.linalg.norm(weights[-1])),
                online=sum(r['correct'] for r in log)/512,
                forgetting=metrics['A'][0][0]-min(s[0] for s in metrics['A']))


def trial(seed: int, lookup: dict, event: np.ndarray, forms: list) -> dict:
    training,panels,record = prepare(seed,lookup,event,forms)
    record['controls'] = {f:{m:dict(metrics=grade(p,key,values),missing=int((p<0).sum()),
                                   predictions=''.join('AB?'[i] for i in p))
                             for m,p in methods.items()} for f,(_,key,values,methods) in panels.items()}
    source = Guard()
    log, weights = teach(source,training['A'],True)
    record['source_stage'] = score(log,weights,panels,[])
    record['anchors'] = len(source.anchors)
    for task in 'BN':
        forks = {'fresh':Guard(),'continue':Guard(w=source.w),'project':Guard(w=source.w,anchors=source.anchors)}
        record[task] = {}
        for mode,student in forks.items():
            seq,snapshots = teach(student,training[task])
            record[task][mode] = score(seq,snapshots,panels,[] if mode=='fresh' else source.anchors)
        if (record[task]['project']['max_drift'] or 0) > 1.e-9:
            raise ArithmeticError('Anchor failed')
        for r in zip(*(v['log'] for v in record[task].values())):
            if len({(tuple(x['rows']),x['compatible'],x['target']) for x in r}) != 1:
                raise RuntimeError('Different purchased examples')
    return record


def summarize(records: list) -> dict:
    idx = np.random.default_rng(13558).integers(0,len(records),size=(10000,len(records)))
    def paired(v):
        return [float(v.mean()),*np.quantile(v[idx].mean(1),[.025,.975]).tolist()]
    out = dict(controls={f:{m:np.mean([r['controls'][f][m]['metrics'] for r in records],0).tolist()
                      for m in records[0]['controls'][f]} for f in FAMILIES})
    out['source'] = np.mean([r['source_stage']['metrics']['A'] for r in records],0).tolist()
    for task in 'BN':
        out[task] = {}
        fresh = np.array([r[task]['fresh']['metrics'][task] for r in records])
        for mode in ('fresh','continue','project'):
            rows = [r[task][mode] for r in records]
            scores = {f:np.mean([r['metrics'][f] for r in rows],0).tolist() for f in FAMILIES}
            delta = np.array([r['metrics'][task] for r in rows]) - fresh
            n80 = [r['n80'][task] for r in rows]
            out[task][mode] = dict(scores=scores,paired4=[paired(v) for v in delta[:,2,:].T],
                    reached=[sum(x is not None and x<=n for x in n80) for n in CHECKS],
                    max_drift=max((r['max_drift'] or 0 for r in rows),default=0),
                    **{m:float(np.mean([r[m] for r in rows]))
                       for m in ['changed','length','norm','online','forgetting']})
        out[task]['protected_vs_continued'] = {m:paired(np.array(
            [r[task]['project'][m]-r[task]['continue'][m] for r in records])) for m in ('forgetting','length')}
    return out


def main() -> None:
    start = time.perf_counter()
    lookup, origin = cached()
    event, forms = inputs()
    records = []
    for seed in SEEDS:
        records.append(trial(seed,lookup,event,forms))
        print(seed, round(time.perf_counter()-start,2),flush=True)
    files = [Path(__file__), ROOT/'mqr/studies/tide_exclude.py',ROOT/'experiments/tide_online.py',
             ROOT/'experiments/stride_arena.py',ROOT/'mqr/studies/stride_state.py']
    result = dict(checks=CHECKS,metrics=METRICS,cache=sha256(CACHE),encoder_sources=origin,
                  sources={p.name:sha256(p) for p in files},trials=records,summary=summarize(records))
    RESULT.write_text(json.dumps(result,allow_nan=False,separators=(',',':'))+'\n')


if __name__ == '__main__':
    main()
