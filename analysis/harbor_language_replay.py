"""Post hoc offline regrading under identical observed purchases, without new requests."""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np

from experiments.harbor_language import CHECKS, ROOT, cached, grade, inputs, prepare, sha256
from experiments.harbor_language_select import OUT
from mqr.studies.harbor_language_select import MODES, Selector


class Restricted(Selector):
    """Keep shadow updates identical, change only the candidate allowed to be served."""

    def __init__(self, allowed: tuple):
        super().__init__()
        self.allowed = allowed

    def _switch(self) -> dict:
        stats = super()._switch()
        modes = [j for j,m in enumerate(MODES) if m in self.allowed and not stats['disagreements'][j]]
        self.active = MODES[min(modes,key=lambda j:stats['loss'][j])]
        return stats


def replay(allowed: tuple, train: list, audit: list, panels: dict, task: str) -> dict:
    learner = Restricted(allowed)
    metrics = {k:[] for k in ('A',task)}
    bought, online = 0,0
    for i,(entry,receipt) in enumerate(zip(train,audit,strict=True)):
        ep,rows,actions,_,f,rule,_,_ = entry
        actual = np.unpackbits(np.frombuffer(bytes.fromhex(receipt['action']),dtype=np.uint8)).astype(int)*2-1
        correct = np.where(receipt['verdict'],actual[rows],-actual[rows])
        served = learner.offer(f,actions,rows)
        if allowed == MODES and not np.array_equal(served,actual):
            raise ValueError('Deployment failed to replay')
        learner.settle((served[rows] == correct).tolist())
        if i>=16:
            from experiments.tide_online import label
            online += int((served == label(ep.truth,rule)).sum())
            bought += int((served[rows] == correct).sum())
        if 2*(i+1-16) in CHECKS:
            for name in metrics:
                feats,key,values,_ = panels[name]
                metrics[name].append(grade(learner.predict(feats),key,values))
    return dict(metrics=metrics,bought=bought/32,online=online/512)


def main() -> None:
    source = json.loads(OUT.read_text())
    variants = dict(freeze=('freeze',),guard=('freeze','project'),
                    without_expansion=MODES[:3],without_projection=('freeze','continue','expand'),all=MODES)
    lookup,_ = cached()
    event,forms = inputs()
    results = []
    for trial in source['trials']:
        train,panels,_ = prepare(trial['seed'],lookup,event,forms)
        row = dict(seed=trial['seed'])
        for t in 'BN':
            row[t] = {k:replay(v,train['A']+train[t],trial[t]['trajectory'],panels,t) for k,v in variants.items()}
            ref = row[t]['all']
            if ref['online'] != trial[t]['online'] or any(
                    ref['metrics'][n] != trial[t]['metrics'][n] for n in ref['metrics']):
                raise ValueError('Metrics differ from the live selector')
        results.append(row)
    idx = np.random.default_rng(13560).integers(0,len(results),size=(10000,len(results)))
    summary = {}
    for t in 'BN':
        summary[t] = {}
        for variant in variants:
            v = [row[t][variant] for row in results]
            diff = np.array([row[t]['all']['online']-row[t][variant]['online'] for row in results])
            summary[t][variant] = dict(online=np.mean([r['online'] for r in v]),
                    paid=np.mean([r['bought'] for r in v]),
                    full_minus_variant=[diff.mean(),*np.quantile(diff[idx].mean(1),[.025,.975]).tolist()],
                    new=np.mean([r['metrics'][t] for r in v],0)[:,0].tolist(),
                    old=np.mean([r['metrics']['A'] for r in v],0)[:,0].tolist())
    data = dict(source=sha256(OUT),script=sha256(Path(__file__)),checks=CHECKS,trials=results,summary=summary)
    (ROOT/'analysis/results/harbor_language_replay.json').write_text(json.dumps(data,allow_nan=False)+'\n')
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
