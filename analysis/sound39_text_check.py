"""Independent offline accounting of both E39 language panels."""
from __future__ import annotations

from itertools import product
import json

import numpy as np

from experiments.sound39_text_data import REPORT, ROUTES, TYPES, corpus, parts
from experiments.sound39_text_transfer import PRED, SUMMARY, extra
from experiments.sound39_text_encode import load


def check(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def flatten(groups: list) -> set:
    return {str(v) for g in groups for w in g for v in parts(w)}


def audit() -> None:
    outputs,added,stats,second = [json.loads(p.read_bytes()) for p in (ROUTES,PRED,REPORT,SUMMARY)]
    train,test = corpus()
    groups = [[w for w,y in group] for group in train]
    word_sets = [flatten(v) for v in (groups,test,extra())]
    check([len(z) for z in word_sets]==[136,175,85],'Word coverage')
    check(len(set.union(*word_sets))==396,'Repeated views')
    check(len(load())==311,'Model coverage')
    check(outputs['phrases']==test and outputs['types']==list(TYPES),'Primary split')
    check(added['phrases']==extra(),'Supplement')
    for data,panel,n in ((outputs,'original',8),(added,'new',4)):
        check(data['routes']['cache']==data['routes']['qwen'],'Illegal cache reuse')
        y = np.array(list(product(range(3),repeat=2)))[:,None,:]
        for k,v in data['routes'].items():
            x = np.asarray(v)
            check(x.shape==(9,n,2) and np.isin(x,[0,1,2]).all(),k+' route indices')
            check(np.issubdtype(x.dtype,np.integer),k+' non-integer route')
            joint = (x==y).all(2)
            if k in second[panel]:
                check(joint.sum(0).tolist()==second[panel][k]['joint'],k+' supplemental agreement')
            if n==4:
                continue
            info = stats['evaluations'][k]
            check(info['joint']==int(joint.sum()) and info['by_word']==joint.sum(0).tolist(),k+' counts')
            check(info['joint']+info['only_time']+info['only_space']+info['both']==72,k+' errors')
            check(info['joint']+info['repaired']-info['harmed']==stats['evaluations']['online']['joint'],
                  k+' repair ledger')
            diffs = np.subtract(stats['evaluations']['online']['by_word'],info['by_word'])
            signs = list(product((-1,1),repeat=8))
            check(sum(np.dot(xi,diffs)>=sum(diffs) for xi in signs)/256==info['paired_p'],k+' randomization')
            draws = np.random.default_rng(39132).integers(8,size=(10000,8))
            q = np.percentile(diffs[draws].sum(1)*100./72,[2.5,97.5])
            check(np.allclose(q,info['online_minus'][1:],atol=1.e-10,rtol=0),k+' interval')
    for k,m in stats['teaching'].items():
        mask = np.asarray(m['receipts'])
        check(mask.shape==(6,9,2) and mask.dtype==np.bool_,k+' receipt shape')
        check(mask.sum()==m['paid']==sum(m['by_round']),k+' receipts')
        check(mask.sum((0,1)).tolist()==second['paid_axes'][k],k+' axis costs')
        check(m['moved']<=m['paid'] and m['min_slack']>=-1.e-9,k+' update')
        check(m['exam_curve'][-1]==stats['evaluations'][k]['joint'],k+' curve')
    m = stats['teaching']['online']
    check(m['receipts']==stats['teaching']['same']['receipts'],'Not same purchases')
    check(m==stats['teaching']['direct'],'Direct two-slot mismatch')
    check(m['weights'][1][9:11]==[0.,0.],'Unidentified spatial holdout coefficients')
    check(second['training']['purchased']==m['paid'],'Transfer budget')
    passed = all(stats['evaluations'][k]['online_minus'][1]>0
                 for k in ('qwen','cache','lexical','rule')) and m['old_worst_drop']<=1
    check(passed==stats['passed'],'Protocol decision')


if __name__=='__main__':
    audit()
    print('E39 language ledgers verified')
