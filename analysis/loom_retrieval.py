"""Developer-only quality check on the old E32A cards. Never communicate classes to a learner."""
from __future__ import annotations

import json
import numpy as np
from experiments.loom_study import grams, CARDS, BOARD, TIME, OUT, schedule, SEEDS
from experiments.loom_pairs import scores

OUTFILE = OUT/'loom_retrieval.json'


def main() -> None:
    kernels = grams()
    kernels['pair'] = scores()
    out = {}
    for name,mat in kernels.items():
        records = []
        for i,group in enumerate((BOARD,TIME)):
            label = {CARDS.index(s):j for j,g in enumerate(group) for s in g}
            exact, repeated, wrong = 0,[],[]
            for idx,k in label.items():
                others = [q for q in label if q!=idx]
                sim = mat[idx,others]
                exact += int(label[others[int(np.argmax(sim))]]==k)
            for seed in SEEDS:
                history = []
                for (key,w,review,ids) in schedule(seed,'related'):
                    if review:
                        continue
                    if history:
                        k = key[i]
                        sim = mat[k,history]
                        win = np.argmax(sim)
                        match = label[history[win]] == label[k]
                        target = repeated if any(label[q]==label[k] for q in history) else wrong
                        target.append((float(sim[win]),int(match)))
                    history.append(key[i])
            vals = np.array(repeated)
            bad = np.array(wrong)
            record = dict(near=exact,arrivals=len(vals),correct=int(vals[:,1].sum()),rate=vals[:,1].mean(),
                          top_match=np.quantile(vals[vals[:,1]>0,0],[0,.1,.5,.9,1]).tolist() if vals[:,1].any() else None,
                          top_novel=np.quantile(bad[:,0],[0,.1,.5,.9,1]).tolist())
            print(name,i,record)
            if name=='pair' and i==0:
                for k in (0.,.5,1.,2.,3.,4.):
                    ok = vals[:,0]>=k
                    print(k,ok.sum(),vals[ok,1].sum(),(bad[:,0]>=k).sum())
            records.append(record)
        out[name]=records
    if OUTFILE.exists():
        assert json.loads(OUTFILE.read_bytes())==out
    else:
        OUTFILE.write_text(json.dumps(out,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
