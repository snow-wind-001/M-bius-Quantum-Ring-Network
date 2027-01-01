"""Post hoc selector study on the E13 fixed episodes, without switch information."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import numpy as np

from experiments.harbor_language import CACHE, CHECKS, FAMILIES, RESULT, SEEDS, cached, grade, inputs, label, prepare, ROOT, sha256
from mqr.studies.harbor_language_select import Selector

PLAN = ROOT/'analysis/harbor_language_select_plan.md'
OUT = ROOT/'analysis/results/harbor_language_select.json'


def observe(records: list, panels: dict) -> dict:
    learner = Selector()
    trajectory = []
    metrics = {f:[] for f in FAMILIES}
    for i,(ep,rows,actions,follow,features,rule,_,_) in enumerate(records):
        a = learner.offer(features,actions,rows)
        game = ep.fork()
        game.play(a)
        branch,_ = game.reply()
        game.finish(follow[np.arange(32),branch])
        y = label(ep.truth,rule)
        verdict = game.feedback(y,np.isin(np.arange(32),rows))
        step = learner.settle(verdict)
        if game.complete != 32 or game.paid != 2:
            raise RuntimeError('Payment error')
        step.update(correct=int((a==y).sum()),rows=rows.tolist(),verdict=verdict,
                    action=np.packbits(a>0).tobytes().hex())
        trajectory.append(step)
        if (i+1-16)*2 in CHECKS:
            for f,(feats,key,values,_) in panels.items():
                metrics[f].append(grade(learner.predict(feats),key,values))
    if learner.paid != 64:
        raise RuntimeError('Incomplete payments')
    return dict(trajectory=trajectory,metrics=metrics,paid=learner.paid,
                n80={f:next((c for c,g in zip(CHECKS,m) if g[0]>=.8),None) for f,m in metrics.items()},
                forgetting=metrics['A'][0][0]-min(g[0] for g in metrics['A']),
                online=sum(r['correct'] for r in trajectory[16:])/512,
                conflicts=len(learner.new))


def main() -> None:
    lookup, origin = cached()
    event, forms = inputs()
    old = json.loads(RESULT.read_text())
    if old['encoder_sources']!=origin or old['cache']!=sha256(CACHE):
        raise RuntimeError('Frozen questions mismatch')
    rows = []
    for seed,base in zip(SEEDS,old['trials'],strict=True):
        training,panels,meta = prepare(seed,lookup,event,forms)
        if seed!=base['seed'] or meta['source']!=base['source']:
            raise ValueError('Parent misalignment')
        row = dict(seed=seed)
        for t in 'BN':
            stream = observe(training['A']+training[t],panels)
            trace = stream['trajectory']
            compare = base['source_stage']['log']+base[t]['continue']['log']
            for chosen,ref in zip(trace,compare,strict=True):
                def paid(v):
                    a = np.unpackbits(np.frombuffer(bytes.fromhex(v['action']),dtype=np.uint8))
                    return (a[v['rows']].astype(bool)==v['verdict']).tolist()
                if chosen['rows'] != ref['rows'] or paid(chosen)!=paid(ref):
                    raise ValueError('Different purchased evidence')
            row[t] = stream
        if row['B']['trajectory'][:16]!=row['N']['trajectory'][:16]:
            raise RuntimeError('Future stage changed the prefix')
        rows.append(row)
    summary = {}
    idx = np.random.default_rng(13559).integers(0,len(rows),size=(10000,len(rows)))
    for t in 'BN':
        metrics = {f:np.mean([r[t]['metrics'][f] for r in rows],0).tolist() for f in FAMILIES}
        comp = {}
        for mode in ('continue','project'):
            dif = np.array([r[t]['online']-b[t][mode]['online'] for r,b in zip(rows,old['trials'])])
            comp[mode] = [dif.mean(),*np.quantile(dif[idx].mean(1),[.025,.975]).tolist()]
        summary[t] = dict(metrics=metrics,
            online=np.mean([r[t]['online'] for r in rows]),paired_online=comp,
            old_loss=np.mean([r[t]['forgetting'] for r in rows]),
            reached=[sum(r[t]['n80'][t] is not None and r[t]['n80'][t]<=n for r in rows) for n in CHECKS],
            joint=int(sum(min(r[t]['metrics'][f][-1][0] for f in ('A',t))>=.8 for r in rows)),
            selected=Counter(i['before'] for r in rows for i in r[t]['trajectory'][16:]),
            final=Counter(r[t]['trajectory'][-1]['after'] for r in rows))
    files = [Path(__file__),PLAN,ROOT/'mqr/studies/harbor_language_select.py',RESULT]
    out = dict(sources={p.name:sha256(p) for p in files},checks=CHECKS,summary=summary,trials=rows)
    OUT.write_text(json.dumps(out,allow_nan=False,separators=(',',':'))+'\n')
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
