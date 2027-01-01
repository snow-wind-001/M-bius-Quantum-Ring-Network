"""Post-hoc E37 cost and negative-transfer accounting on paired students."""
from __future__ import annotations

import json
import numpy as np
from analysis import berth_score as ref

OUT = ref.env.DATA / 'berth_cost.json'


def calculate() -> dict:
    language = ref.env.lang.load()
    wrong = np.array([[tuple(language[k] for k in words)!=target
                      for target,words,_ in ref.env.curriculum(s)] for s in ref.env.SEEDS])
    assert np.all(wrong.sum(1)==1)
    out = dict(arrays=ref.digest(ref.ARRAYS))
    with np.load(ref.ARRAYS,allow_pickle=False) as file:
        values = {}
        for mode in ref.MODES:
            paid = file[mode+'_paid']
            correct = file[mode+'_hits'].sum(-1)
            den = file[mode+'_den'].sum(-1)
            passed = 5*correct >= 4*den[...,None]
            late = np.tile(np.arange(9)>=6,(len(paid),1))
            end = correct[:,:,-1]/den
            stable = np.max((~passed)*np.arange(1,14),-1)
            worst = (end - np.stack([file[mode+'_old'][:,j:,j].sum(-1).min(-1)
                                      for j in range(9)],1)/den)[:,:-1]
            groups = {}
            for name,mask in dict(all=paid>=0,wrong=wrong,correct=~wrong,zero=paid==0,
                                  late_zero=late & (paid==0),late_wrong=late & wrong,
                                  late_correct=late & ~wrong).items():
                groups[name] = dict(n=int(mask.sum()),paid=int(paid[mask].sum()),
                                    zero=int((paid[mask]==0).sum()),fail=int((stable[mask]==13).sum()),
                                    end=float(end[mask].mean()) if mask.any() else None)
            values[mode] = (paid,end,stable,worst)
            out[mode] = dict(groups=groups,all_held=int((stable<13).all(1).sum()),
                             worst_max=float(worst.max()),worse_1pt=int((worst>.01).sum()),
                             receipt_by_student=paid.sum(1).tolist())
        p,e,n,f = values['keep']
        for key,(paid,end,stable,worst) in values.items():
            if key=='keep':
                continue
            savings = paid.sum(1)>p.sum(1)
            kept = (f.mean(1)-worst.mean(1)) < .005
            quality = e.mean(1)>=end.mean(1)
            both = (n<13) & (stable<13)
            out[key]['paired'] = dict(cheaper=int(savings.sum()),quality=int(quality.sum()),
                                      joint=int((savings & quality & kept).sum()),
                                      all_held_cheaper=int((savings & (n<13).all(1)).sum()),
                                      faster=int((n<stable).sum()),slower=int((n>stable).sum()),
                                      only_keep_failed=int(((n==13)&(stable<13)).sum()),
                                      only_control_failed=int(((stable==13)&(n<13)).sum()),
                                      both=int(both.sum()),slower_both=int(((n>stable)&both).sum()),
                                      saved_with_review=1-(p.sum()+432)/(paid.sum()+432),
                                      saved_training=1-p.sum()/paid.sum())
    return out


if __name__=='__main__':
    data = calculate()
    if OUT.exists():
        assert data==json.loads(OUT.read_bytes())
    else:
        with OUT.open('x') as f:
            json.dump(data,f,indent=2,allow_nan=False)
    for m in ref.MODES:
        print(m, data[m].get('paired'),data[m]['all_held'])
    print(data['keep'])
