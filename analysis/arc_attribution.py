"""Post-hoc isolation of the semantic layer under exactly identified private transformations."""
from __future__ import annotations

from collections import Counter
import json
import numpy as np

from experiments.arc_study import EVAL, LABEL, WORDS, OUT, schedule, features
from experiments.arc_certificate import SEEDS
from analysis.arc_score import ci
from mqr.studies.tidal_new import RESERVE
from mqr.studies.tidal_words import BLIND
from mqr.studies.tidal_loop import unit

TARGET = OUT / 'arc_attribution.json'


def posterior(gram: np.ndarray, prior: np.ndarray, learn: list, query: list) -> np.ndarray:
    if not learn:
        return prior[query].argmax(1)
    delta = np.eye(4)[[LABEL[i] for i in learn]]-.25-prior[learn]
    dual = np.linalg.solve(gram[np.ix_(learn,learn)] + .4*np.eye(len(learn)),delta)
    return (prior[query]+gram[np.ix_(query,learn)]@dual).argmax(1)


def main() -> None:
    x, b = features()
    assert x.shape == (272,3087) and b.shape==(272,4)
    groups = {k: BLIND[k]+RESERVE[k] for k in range(4)}
    old = {WORDS.index(s): k for k,g in groups.items() for s in g}
    assert len(old)==80 and not set(old) & set(LABEL)
    query = EVAL + list(old)
    labels = np.array([LABEL[i] for i in EVAL]+list(old.values()))
    kernels = {}
    for name,n in [('inject',3087),('neutral',1039),('cue',15)]:
        part = unit(x[:,:n])
        kernels[name] = part @ part.T
    panels = {}
    for arm in ('inject','neutral','cue','start','prior','table'):
        result = []
        worst = []
        for seed in SEEDS:
            anchors, tasks = schedule(seed,0)
            keys = anchors+[t[3] for t in tasks]
            rows = []
            for k in range(9,54):
                if arm=='table':
                    # No taught exact key overlaps the tests, tie break by the first class.
                    response = np.zeros(len(query),dtype=int)
                else:
                    count = 0 if arm=='prior' else 8 if arm=='start' else k
                    response = posterior(kernels.get(arm,kernels['inject']),b,keys[:count],query)
                rows.append((response==labels).astype(float))
            a = np.stack(rows)
            score = a[:,64:].mean(1)
            worst.append(float(np.max(np.maximum.accumulate(score)-score)))
            result.append([a[:,:64].mean(),score.mean(),score[0],score[-1],
                           np.mean(np.maximum.accumulate(score)-score),float(worst[-1]),
                           *[a[:,16*i:16*i+16].mean() for i in range(4)]])
        panels[arm] = np.array(result)
    with np.load(OUT/'arc_B_metrics.npz',allow_pickle=False) as data:
        np.testing.assert_allclose(panels['inject'][:,0], data['6_cert_final'].mean(1), atol=1e-14)
        counts = {}
        for world in ('0','6','45'):
            taken = (data[f'{world}_cert_zero']+data[f'{world}_local_zero'])==0
            counts[world] = {a:[int((data[f'{world}_{a}_n'][taken]<=i).sum()) for i in range(11)]
                             for a in ('cert','passive','local')}
    fields = ('new','old','first','last','since_peak','max_drop','keep','flip','white','black')
    results = {a:{k:dict(value=ci(p[:,j]),gain=ci(panels['inject'][:,j]-p[:,j]))
                  for j,k in enumerate(fields)} for a,p in panels.items()}
    results.update(curves=counts,cache=x.nbytes+b.nbytes,weights=x.shape[1]*4*8,teaching=53*3091*8)
    for a in panels:
        print(a,results[a]['new'],results[a]['old'],results[a]['max_drop']['value'])
    if TARGET.exists():
        assert json.loads(TARGET.read_bytes())==results
    else:
        TARGET.write_text(json.dumps(results,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
