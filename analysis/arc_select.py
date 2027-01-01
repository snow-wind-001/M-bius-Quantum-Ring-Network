"""What would have happened if public instruction alone had been acquired selectively?"""
from __future__ import annotations

import json
import random

import numpy as np

from analysis.arc_score import ci
from analysis.arc_attribution import posterior
from experiments.arc_certificate import SEEDS
from experiments.arc_study import features, WORDS, EVAL, LABEL, schedule, OUT
from experiments.arc_select_encode import features as extra
from mqr.studies.arc_select_words import EXTRA, PROBES
from mqr.studies.arc_words import OLD
from mqr.studies.tidal_words import BLIND
from mqr.studies.tidal_new import RESERVE

FILE = OUT/'arc_select.json'
ARMS = ('prior','full','sparse','random','fullgate','gate')


def main() -> None:
    x, b = features()
    u, v = extra()
    np.testing.assert_allclose(x[:len(OLD)],u[:len(OLD)],atol=1.e-12,rtol=0)
    x = np.concatenate([x,u[len(OLD):]])
    b = np.concatenate([b,v[len(OLD):]])
    gram = x @ x.T
    raw = b.argmax(1)
    gap = -np.diff(np.sort(b,axis=1)[:,-2:][:,::-1],axis=1).ravel()
    unsure = gap <= .35
    words = WORDS+PROBES
    queries = {words.index(w):op for op,g in enumerate(EXTRA) for w in g}
    queries.update({k:LABEL[k] for k in EVAL})
    queries.update({words.index(w):j for pack in (BLIND,RESERVE) for j,g in enumerate(pack) for w in g})
    test = list(queries)
    assert len(test)==192
    truth = np.array(list(queries.values()))
    with np.load(OUT/'arc_B_metrics.npz',allow_pickle=False) as receipts:
        local = receipts['6_local_private'].sum(1)
        cert = receipts['6_cert_private'].sum(1)
        expected = receipts['6_cert_final']
    matrices = {a:[] for a in ARMS}
    for i,seed in enumerate(SEEDS):
        anchors, tasks = schedule(seed,6)
        offer = [row[3] for row in tasks]
        assert not set(test) & set(anchors+offer)
        picked = {k for k in offer if unsure[k]}
        alt = set(random.Random(seed*331).sample(offer,len(picked)))
        for a in ARMS:
            learn = [] if a=='prior' else anchors.copy()
            scores = []
            for k in offer:
                if a in ('full','fullgate') or (a in ('gate','sparse') and k in picked) or (a=='random' and k in alt):
                    learn.append(k)
                z = posterior(gram,b,learn,test)
                if a in ('fullgate','gate'):
                    z = np.where(unsure[test],z,raw[test])
                scores.append(z==truth)
            y = np.array(scores)
            if a=='full':
                np.testing.assert_array_equal(y[:,48:112].mean(1),expected[i])
            public = max(8,len(learn))*2
            matrices[a].append([public,public+cert[i],public+local[i],y[:,:48].mean(),y[30:,:48].mean(),
                                y[:,48:112].mean(),y[:,112:].mean()])
    fields = ('public','cert','local','third','late','main','earlier')
    arrays = {k:np.array(v) for k,v in matrices.items()}
    result = {k:{f:ci(m[:,j]) for j,f in enumerate(fields)} for k,m in arrays.items()}
    for k,m in arrays.items():
        result['gate_minus_'+k] = {f:ci(arrays['gate'][:,j]-m[:,j]) for j,f in enumerate(fields)}
    result['low_margin'] = int(unsure[test[:48]].sum())
    print(result['low_margin'])
    for arm in ARMS:
        print(arm, *[round(result[arm][k][0],5) for k in fields],result['gate_minus_'+arm]['third'])
    if FILE.exists():
        assert result == json.loads(FILE.read_bytes())
    else:
        FILE.write_text(json.dumps(result,allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
